"""Build and load paired slider data (paired sampling + latent cache).

Every sample pair stores the two endpoint latents (`clean`, [-1] negative / [+1]
positive), the trajectory states `x{k}` / conditional predictions `cond{k}` /
unconditional predictions `uncond{k}` of the first nine sampler steps, plus the two
target PNGs. The shared caption is encoded once and kept in `text.safetensors`
(`base{slot}`, `day{slot}`, `night{slot}`, `empty`; day/night are the internal
positive / negative slots).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, PngImagePlugin
from safetensors.torch import load_file, save_file

from kohakumoss.types.seqinfo import build_seqinfo

from . import loader
from .config import SliderConfig, resolve_path
from .scenes import build_scenes, load_scene_file

__all__ = [
    "SCENES_FILE",
    "assess",
    "ensure_dataset",
    "import_pairs_dir",
    "load_work_dataset",
    "pack",
    "schedule_for",
]

SCENES_FILE = "scenes.json"
PAIR_STEPS = 9  # k = 0..8 are the states used by training and export

_STEPS13_TIMES = [1.0, 0.986, 0.97, 0.95, 0.925, 0.897, 0.86, 0.812, 0.75, 0.665, 0.56, 0.42, 0.246, 0.0]
_STEPS13_FRACTIONS = [0.06, 0.1, 0.15, 0.2, 0.3, 0.47, 0.62, 0.78, 0.9, 1, 1, 1, 1]
_STEPS10_TIMES = [1.0, 0.982, 0.959, 0.926, 0.88, 0.812, 0.71, 0.565, 0.36, 0.17, 0.0]
_STEPS10_FRACTIONS = [0.045, 0.12, 0.23, 0.4, 0.61, 0.83, 1.0, 1.0, 1.0, 1.0]


def schedule_for(steps: int) -> tuple[list[float], list[float]]:
    """(signal levels, low-frequency coupling fraction) for `steps` sampler steps."""
    steps = max(1, int(steps))
    if steps == 13:
        return list(_STEPS13_TIMES), list(_STEPS13_FRACTIONS)
    if steps == 10:
        return list(_STEPS10_TIMES), list(_STEPS10_FRACTIONS)
    times = [round(1.0 - k / steps, 6) for k in range(steps + 1)]
    fractions = []
    for k in range(steps):
        frac = 0.06 + 0.94 * (k / max(1, steps - 1)) ** 1.5
        fractions.append(round(min(1.0, frac), 4))
    return times, fractions


def pack(texts: list[torch.Tensor], h: int, w: int, device) -> tuple[torch.Tensor, object]:
    """Pack text embeddings for one sample into (text tensor, SeqInfo) on `device`."""
    seq = build_seqinfo(
        torch.tensor([[h, w]] * len(texts)),
        torch.tensor([len(t) for t in texts]),
    ).to(device)
    return torch.cat([t.to(device) for t in texts]), seq


def _spatial(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return x.T.reshape(1, 128, h, w)


def _low(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.avg_pool2d(
        _spatial(x, h, w), 7, 1, 3, count_include_pad=False
    ).reshape(128, -1).T


def _pair_hw(row: dict, size: tuple[int, int]) -> tuple[int, int]:
    w, h = int(size[0]) // 16, int(size[1]) // 16
    w, h = max(8, w), max(8, h)
    return (w, h) if row.get("landscape") else (h, w)


def _concept_mask(pos_path: Path, neg_path: Path, h: int, w: int) -> torch.Tensor:
    """Give modestly more weight to pixels changed between either endpoint."""
    small = []
    for path in (pos_path, neg_path):
        with Image.open(path) as im:
            arr = np.asarray(
                im.convert("RGB").resize((w, h), Image.Resampling.BOX)
            ).copy()
        small.append(torch.tensor(arr, dtype=torch.float32) / 255)
    delta = (small[0] - small[1]).abs().mean(dim=2)
    mask = F.avg_pool2d(delta[None, None], 3, 1, 1).flatten()
    return (1 + 0.8 * mask)[:, None]


def assess(image: np.ndarray) -> dict:
    """Report endpoint luma, structure alignment, and severe clipping only.

    These are image-quality hints, not a score for whether a concept pair is good;
    they never filter samples.
    """
    pos, neg = image @ np.array([0.2126, 0.7152, 0.0722])

    def contrast(y):
        y = np.log(y + 18)
        b = np.asarray(
            Image.fromarray(y.astype("float32")).resize((22, 22), Image.Resampling.BILINEAR)
        )
        dx, dy = np.gradient(b)
        return np.stack([dx, dy], axis=0).flatten()

    a, b = contrast(pos), contrast(neg)
    cos = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 0.0001))
    mp, mn = float(pos.mean()), float(neg.mean())
    lost = max(float((pos < 5).mean()), float((neg < 5).mean()))
    over = max(float((pos > 250).mean()), float((neg > 250).mean()))
    reject = []
    if lost > 0.73:
        reject.append("endpoint_black_clip")
    if over > 0.46:
        reject.append("endpoint_white_clip")
    return {
        "pos": round(mp, 2),
        "neg": round(mn, 2),
        "align": round(cos, 3),
        "lost": round(lost, 3),
        "white": round(over, 3),
        "excluded": reject,
    }


def _pair_row_keys(rows) -> list[tuple] | None:
    """Generation-relevant fields of scene rows (annotations id/source/image ignored)."""
    if not isinstance(rows, list):
        return None
    out = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            return None
        try:
            slot = int(row.get("slot", index))
        except (TypeError, ValueError):
            return None
        out.append(
            (
                slot,
                str(row.get("base") or ""),
                str(row.get("day") or ""),
                str(row.get("night") or ""),
                bool(row.get("landscape", False)),
            )
        )
    return out


def _rows_from_file(path: Path, limit: int = 0) -> list[dict]:
    rows = load_scene_file(path)
    if limit and limit > 0:
        rows = rows[:limit]
    for slot, row in enumerate(rows):
        row["slot"] = slot
    return rows


def _prompts_dict(rows: list[dict]) -> dict[str, str]:
    out = {"empty": ""}
    for row in rows:
        slot = int(row["slot"])
        out[f"base{slot}"] = row["base"]
        out[f"day{slot}"] = row["day"]
        out[f"night{slot}"] = row["night"]
    return out


def _is_pair_cache_file(path: Path) -> bool:
    stem = path.stem
    return (
        path.suffix.lower() in (".json", ".safetensors") and stem.isdigit()
    ) or (
        path.suffix.lower() == ".png"
        and (stem.endswith("_pos") or stem.endswith("_neg"))
        and stem.rsplit("_", 1)[0].isdigit()
    )


def _clear_pair_cache(pairs_dir: Path) -> None:
    if not pairs_dir.is_dir():
        return
    for path in pairs_dir.iterdir():
        if _is_pair_cache_file(path) and path.is_file():
            try:
                path.unlink()
            except OSError:
                pass


def _weight_file_fingerprint(path: Path, size: int) -> str:
    """Cheap head / middle / tail content fingerprint for a weight file."""
    digest = hashlib.sha256()
    chunk = 65536
    offsets = [0]
    if size > chunk:
        offsets.append(max(0, size // 2 - chunk // 2))
    if size > 2 * chunk:
        offsets.append(max(0, size - chunk))
    seen = set()
    try:
        with path.open("rb") as fh:
            for offset in offsets:
                if offset in seen:
                    continue
                seen.add(offset)
                fh.seek(offset)
                digest.update(fh.read(chunk))
    except OSError:
        return ""
    digest.update(str(size).encode("ascii"))
    return digest.hexdigest()


def _weight_files_signature(weights: str | Path) -> list[list]:
    root = resolve_path(weights)
    signature = []
    for folder_name in ("transformer", "text_encoder", "vae"):
        folder = root / folder_name
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*.safetensors")):
            try:
                stat = path.stat()
                rel = path.relative_to(root).as_posix()
            except (OSError, ValueError):
                continue
            signature.append([rel, stat.st_size, _weight_file_fingerprint(path, stat.st_size)])
    return signature


def _text_keys(rows: list[dict]) -> set[str]:
    keys = {"empty"}
    for row in rows:
        slot = int(row["slot"])
        keys.update((f"base{slot}", f"day{slot}", f"night{slot}"))
    return keys


def _encode_texts(weights: str, device, rows: list[dict], work_dir: Path, log) -> None:
    text_path = work_dir / "text.safetensors"
    prompts = _prompts_dict(rows)
    have: dict[str, torch.Tensor] = {}
    if text_path.is_file():
        try:
            have = load_file(str(text_path))
        except Exception:  # noqa: BLE001 - rebuild a broken cache
            have = {}
    missing = [k for k in prompts if k not in have]
    if not missing:
        return
    log(f"[slider] encoding {len(missing)} captions with the text encoder")
    enc = loader.load_text_encoder(weights, device)
    try:
        for start in range(0, len(missing), 8):
            keys = missing[start : start + 8]
            got = enc([prompts[k] for k in keys])
            for key, emb in zip(keys, got):
                have[key] = emb.detach().to(torch.bfloat16).contiguous().cpu()
            if start % 64 == 0:
                log(f"[slider] encoded {min(start + 8, len(missing))}/{len(missing)} captions")
    finally:
        del enc
        loader.free_cuda(device)
    save_file(have, str(text_path))


@torch.inference_mode()
def _generate_pairs(cfg: SliderConfig, weights: str, device, rows: list[dict], work_dir: Path, log) -> None:
    pairs_dir = work_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    text = load_file(str(work_dir / "text.safetensors"))
    times, fractions = schedule_for(cfg.gen_steps)
    save_steps = min(cfg.gen_steps, PAIR_STEPS)
    model = loader.load_dit(weights, device, cfg.base_precision, log)
    skip = (22,) if getattr(model.cfg, "depth", 42) > 22 else ()
    fw = model.bind_forward(segment_skip_layers=skip)
    vae = loader.load_vae(weights, device)
    start = time.monotonic()
    for row in rows:
        slot = int(row["slot"])
        data_path = pairs_dir / f"{slot:03d}.safetensors"
        day_path = pairs_dir / f"{slot:03d}_pos.png"
        night_path = pairs_dir / f"{slot:03d}_neg.png"
        if data_path.is_file() and day_path.is_file() and night_path.is_file():
            continue
        h, w = _pair_hw(row, cfg.gen_size)
        seed = int(cfg.gen_seed) + 139 * slot
        gen = torch.Generator(device=device).manual_seed(seed)
        z = torch.randn(h * w, 128, generator=gen, device=device)
        day = night = z
        tx, seq = pack(
            [text[f"day{slot}"], text["empty"], text[f"night{slot}"], text["empty"]],
            h, w, device,
        )
        neg = torch.tensor([False, True, False, True], device=device)
        data: dict[str, torch.Tensor] = {
            "hw": torch.tensor([h, w]),
            "seed": torch.tensor([seed]),
            "sigma": torch.tensor(times[:save_steps], dtype=torch.float32),
        }
        for k, (s, s2) in enumerate(zip(times, times[1:])):
            sigma = torch.full((4,), float(s), device=device)
            a, b, c, d = fw(
                torch.cat([day, day, night, night]), tx, sigma, seq, neg
            ).float().chunk(4)
            v = b + float(cfg.gen_cfg) * (a - b)
            u = d + float(cfg.gen_cfg) * (c - d)
            if k < save_steps:
                data[f"x{k}"] = torch.stack([day, night]).to(torch.bfloat16).cpu()
                data[f"cond{k}"] = torch.stack([a, c]).to(torch.bfloat16).cpu()
                data[f"uncond{k}"] = torch.stack([b, d]).to(torch.bfloat16).cpu()
            mid = (v + u) * 0.5
            delta = (v - u) * 0.5
            frac = float(fractions[k])
            if frac < 1.0:
                delta = frac * delta + (1.0 - frac) * _low(delta, h, w)
            day = day + (s2 - s) * (mid + delta)
            night = night + (s2 - s) * (mid - delta)
        data["clean"] = torch.stack([day, night]).to(torch.bfloat16).cpu()
        latents = torch.cat([_spatial(day, h, w), _spatial(night, h, w)]).float()
        rgb = vae.decode(latents)
        arr = (
            ((rgb.float().permute(0, 2, 3, 1) + 1) * 127.5)
            .round()
            .clamp(0, 255)
            .byte()
            .cpu()
            .numpy()
        )
        info = {
            "pair": slot,
            "seed": seed,
            "scene": row.get("source", ""),
            **assess(arr),
        }
        for t, key in enumerate(("day", "night")):
            md = {
                "side": ("pos", "neg")[t],
                "prompt": row[key],
                "neutral": row["base"],
                "pair": slot,
                "seed": seed,
                "base": "MOSS Image Base",
                "sampler": "Euler, paired low frequency difference",
                "cfg": cfg.gen_cfg,
                "steps": cfg.gen_steps,
            }
            pnginfo = PngImagePlugin.PngInfo()
            pnginfo.add_itxt("training", json.dumps(md, ensure_ascii=False))
            Image.fromarray(arr[t]).save(
                day_path if key == "day" else night_path,
                pnginfo=pnginfo,
                compress_level=2,
            )
        tmp = str(data_path) + ".tmp"
        save_file({k: v.contiguous() for k, v in data.items()}, tmp)
        Path(tmp).replace(data_path)
        (pairs_dir / f"{slot:03d}.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log(
            f"[slider] sample pair {slot + 1}/{len(rows)} slot={slot} endpoint luma pos/neg="
            f"{info['pos']}/{info['neg']} quality flags={info['excluded'] or 'none'} "
            f"({time.monotonic() - start:.1f}s)"
        )
        del z, day, night, tx, seq, a, b, c, d, v, u, mid, delta, rgb, arr
        loader.free_cuda(device)
    del model, vae
    loader.free_cuda(device)


def _import_pairs(src: Path, work_dir: Path, log) -> list[dict]:
    """Import a prepared pairs directory into the slider work layout."""
    src = Path(src)
    work_dir = Path(work_dir)
    if src.resolve() == work_dir.resolve():
        scenes_path = work_dir / SCENES_FILE
        if scenes_path.is_file():
            return json.loads(scenes_path.read_text(encoding="utf-8"))
        raise SystemExit(f"work directory has no imported scene list: {work_dir}")
    text_src = src / "text.safetensors"
    if not text_src.is_file():
        raise SystemExit(f"pairs directory has no text.safetensors: {src}")
    files = sorted(
        [p for p in src.glob("*.safetensors") if p.stem.isdigit()],
        key=lambda p: int(p.stem),
    )
    if not files:
        raise SystemExit(f"pairs directory has no numbered .safetensors files: {src}")
    old_text = load_file(str(text_src))
    if "empty" not in old_text:
        raise SystemExit(
            f"pairs directory text.safetensors is missing the 'empty' caption "
            f"embedding: {src}"
        )
    for path in files:
        load_file(str(path))
    work_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir = work_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    _clear_pair_cache(pairs_dir)
    new_text: dict[str, torch.Tensor] = {"empty": old_text["empty"]}
    prompts_path = src / "prompts.json"
    prompts = {}
    if prompts_path.is_file():
        try:
            prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
        except ValueError:
            prompts = {}
    if not isinstance(prompts, dict):
        prompts = {}
    rows = []
    for slot, path in enumerate(files):
        num = int(path.stem)
        data_path = pairs_dir / f"{slot:03d}.safetensors"
        tmp_data = Path(str(data_path) + ".tmp")
        tmp_data.write_bytes(path.read_bytes())
        tmp_data.replace(data_path)
        day_path = pairs_dir / f"{slot:03d}_pos.png"
        night_path = pairs_dir / f"{slot:03d}_neg.png"
        for target, tags in ((day_path, ("pos", "day")), (night_path, ("neg", "night"))):
            done = False
            for tag in tags:
                for pattern in (f"{num:03d}_{tag}.png", f"{num}_{tag}.png"):
                    cand = src / pattern
                    if cand.is_file():
                        tmp_target = Path(str(target) + ".tmp")
                        tmp_target.write_bytes(cand.read_bytes())
                        tmp_target.replace(target)
                        done = True
                        break
                if done:
                    break
        for tag in ("base", "day", "night"):
            key = f"{tag}{slot}"
            src_key = f"{tag}{num}"
            if src_key in old_text:
                new_text[key] = old_text[src_key]
            elif key in old_text:
                new_text[key] = old_text[key]
        base = prompts.get(f"base{num}") or prompts.get(f"base{slot}") or f"scene {slot}"
        day = prompts.get(f"day{num}") or prompts.get(f"day{slot}") or base
        night = prompts.get(f"night{num}") or prompts.get(f"night{slot}") or base
        rows.append(
            {
                "slot": slot,
                "id": num,
                "base": base,
                "day": day,
                "night": night,
                "source": "",
                "landscape": False,
            }
        )
    save_file(new_text, str(work_dir / "text.safetensors"))
    (work_dir / SCENES_FILE).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        (work_dir / "cache_manifest.json").unlink()
    except FileNotFoundError:
        pass
    log(f"[slider] imported {len(rows)} pairs from {src}")
    return rows


def ensure_dataset(
    cfg: SliderConfig, weights: str, device, log=print
) -> tuple[dict[str, torch.Tensor], list[dict], list[dict]]:
    """Make sure the work directory holds captions + pair caches; return them."""
    work_dir = resolve_path(cfg.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    scenes_path = work_dir / SCENES_FILE
    pairs_dir = work_dir / "pairs"
    if cfg.data_mode == "pairs":
        src = resolve_path(cfg.pairs_dir)
        if src.resolve() != work_dir.resolve():
            _import_pairs(src, work_dir, log)
        rows = (
            json.loads(scenes_path.read_text(encoding="utf-8"))
            if scenes_path.is_file()
            else []
        )
    else:
        rows = build_scenes(cfg.data_mode, cfg.scene_file, cfg.scene_limit)
        prompts = _prompts_dict(rows)
        prompt_json = json.dumps(prompts, ensure_ascii=False, sort_keys=True)
        current = {
            "version": 3,
            "weights": str(resolve_path(weights).resolve()),
            "weight_files": _weight_files_signature(weights),
            "prompts_sha256": hashlib.sha256(prompt_json.encode("utf-8")).hexdigest(),
            "gen_size": list(cfg.gen_size),
            "gen_steps": int(cfg.gen_steps),
            "gen_cfg": float(cfg.gen_cfg),
            "gen_seed": int(cfg.gen_seed),
            "base_precision": str(cfg.base_precision),
        }
        manifest_path = work_dir / "cache_manifest.json"
        previous = None
        if manifest_path.is_file():
            try:
                previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                previous = None
        if not isinstance(previous, dict) or previous.get("version") != current["version"]:
            previous = None
        existing = None
        if scenes_path.is_file():
            try:
                existing = json.loads(scenes_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                existing = None
        rows_changed = _pair_row_keys(existing) != _pair_row_keys(rows)
        has_cached_data = (work_dir / "text.safetensors").is_file()
        if pairs_dir.is_dir():
            has_cached_data = has_cached_data or any(
                path.is_file() for path in pairs_dir.iterdir()
            )
        legacy_cache = previous is None and has_cached_data
        text_changed = legacy_cache or (
            previous is not None
            and any(
                previous.get(key) != current[key]
                for key in ("weights", "weight_files", "prompts_sha256")
            )
        )
        pair_changed = legacy_cache or rows_changed or text_changed or (
            previous is not None
            and any(
                previous.get(key) != current[key]
                for key in ("gen_size", "gen_steps", "gen_cfg", "gen_seed", "base_precision")
            )
        )
        if legacy_cache:
            log("[slider] old cache has no settings manifest; rebuilding it once to verify prompts and generation settings")
        elif pair_changed and (previous is not None or has_cached_data or existing is not None):
            reasons = []
            if rows_changed:
                reasons.append("sample descriptions")
            if text_changed:
                reasons.append("base model or encoded prompts")
            if previous is not None and any(
                previous.get(key) != current[key]
                for key in ("gen_size", "gen_steps", "gen_cfg", "gen_seed", "base_precision")
            ):
                reasons.append("target generation settings")
            log("[slider] cache changed (" + ", ".join(reasons) + "); rebuilding affected files")
        if text_changed:
            try:
                (work_dir / "text.safetensors").unlink()
            except FileNotFoundError:
                pass
        if pair_changed and pairs_dir.is_dir():
            _clear_pair_cache(pairs_dir)
        pairs_dir.mkdir(parents=True, exist_ok=True)
        scenes_path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (work_dir / "prompts.json").write_text(
            json.dumps(prompts, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_manifest = Path(str(manifest_path) + ".tmp")
        tmp_manifest.write_text(
            json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp_manifest.replace(manifest_path)
        _encode_texts(weights, device, rows, work_dir, log)
        missing = [
            row
            for row in rows
            if not (
                (pairs_dir / f"{int(row['slot']):03d}.safetensors").is_file()
                and (pairs_dir / f"{int(row['slot']):03d}_pos.png").is_file()
                and (pairs_dir / f"{int(row['slot']):03d}_neg.png").is_file()
            )
        ]
        if missing:
            log(f"[slider] generating {len(missing)}/{len(rows)} paired targets")
            _generate_pairs(cfg, weights, device, missing, work_dir, log)
    return load_work_dataset(work_dir)


def load_work_dataset(work_dir: Path) -> tuple[dict[str, torch.Tensor], list[dict], list[dict]]:
    """Read captions, pair states and scene rows from a prepared work directory."""
    work_dir = Path(work_dir)
    text_path = work_dir / "text.safetensors"
    if not text_path.is_file():
        raise SystemExit(f"slider dataset is missing text.safetensors: {work_dir}")
    xs = load_file(str(text_path))
    if "empty" not in xs:
        raise SystemExit(
            f"slider dataset text cache is missing the 'empty' caption embedding: "
            f"{text_path}"
        )
    pairs_dir = work_dir / "pairs"
    states: list[dict] = []
    numbered = (p for p in pairs_dir.glob("*.safetensors") if p.stem.isdigit())
    for path in sorted(numbered, key=lambda p: int(p.stem)):
        slot = int(path.stem)
        if f"base{slot}" not in xs or f"day{slot}" not in xs or f"night{slot}" not in xs:
            continue
        d = load_file(str(path))
        h, w = [int(v) for v in d["hw"].tolist()]
        day_path = pairs_dir / f"{slot:03d}_pos.png"
        night_path = pairs_dir / f"{slot:03d}_neg.png"
        d["mask"] = (
            _concept_mask(day_path, night_path, h, w)
            if day_path.is_file() and night_path.is_file()
            else torch.ones(h * w, 1, dtype=torch.float32)
        )
        d["slot"] = slot
        states.append(d)
    if not states:
        raise SystemExit(
            f"slider dataset has no pair caches under {pairs_dir}; run SLIDER_STAGE='data' first"
        )
    scenes_path = work_dir / SCENES_FILE
    rows = (
        json.loads(scenes_path.read_text(encoding="utf-8"))
        if scenes_path.is_file()
        else []
    )
    return xs, states, rows


def import_pairs_dir(src: str | Path, work_dir: str | Path, log=print) -> list[dict]:
    """Public wrapper used by tests / the pairs data mode."""
    return _import_pairs(Path(src), Path(work_dir), log)


def rows_from_file(path: str | Path, limit: int = 0) -> list[dict]:
    """Scene rows from a custom scene file (used by data stage logs)."""
    return _rows_from_file(Path(path), limit)

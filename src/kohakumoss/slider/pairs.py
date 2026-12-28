"""Build and load paired slider data (paired sampling + latent cache).

Every sample pair stores the two endpoint latents (`clean`, [-1] negative / [+1]
positive), the trajectory states `x{k}` / conditional predictions `cond{k}` /
unconditional predictions `uncond{k}` of the first nine sampler steps, plus the two
target PNGs. The shared caption is encoded once and kept in `text.safetensors`
(`base{slot}`, `day{slot}`, `night{slot}`, `empty`; day/night are the internal
positive / negative slots).
"""

from __future__ import annotations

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


def _light_masks(day_path: Path, night_path: Path, h: int, w: int) -> torch.Tensor:
    small = []
    for path in (day_path, night_path):
        with Image.open(path) as im:
            arr = np.asarray(
                im.convert("L").resize((w, h), Image.Resampling.BOX)
            ).copy()
        small.append(torch.tensor(arr, dtype=torch.float32) / 255)
    day, night = small
    mask = F.avg_pool2d((night / 0.52).clamp(0, 1)[None, None], 3, 1, 1).flatten()
    return (1 + 0.8 * mask + 0.35 * (day - night).abs().flatten())[:, None]


def assess(image: np.ndarray) -> dict:
    """Luma-based reference check for the two endpoints (positive / negative).

    Written under `pairs/*.json` as a diagnostic report; it never filters pairs.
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
    mn, mp = float(neg.mean()), float(pos.mean())
    lost = float((neg < 5).mean())
    over = float((pos > 250).mean())
    reject = []
    if mn < 8 or lost > 0.73:
        reject.append("neg_clip")
    if mp < 63 or mp - mn < 26:
        reject.append("weak_separation")
    if over > 0.46:
        reject.append("pos_clip")
    if cos < 0.05:
        reject.append("alignment")
    return {
        "pos": round(mp, 2),
        "neg": round(mn, 2),
        "align": round(cos, 3),
        "lost": round(lost, 3),
        "white": round(over, 3),
        "excluded": reject,
    }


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
            f"[slider] sample pair {slot + 1}/{len(rows)} slot={slot} luma neg/pos="
            f"{info['neg']}/{info['pos']} {info['excluded'] or 'ok'} "
            f"({time.monotonic() - start:.1f}s)"
        )
        del z, day, night, tx, seq, a, b, c, d, v, u, mid, delta, rgb, arr
        loader.free_cuda(device)
    del model, vae
    loader.free_cuda(device)


def _import_pairs(src: Path, work_dir: Path, log) -> list[dict]:
    """Import a prepared pairs directory into the slider work layout."""
    src = Path(src)
    text_src = src / "text.safetensors"
    if not text_src.is_file():
        raise SystemExit(f"pairs directory has no text.safetensors: {src}")
    files = sorted(
        [p for p in src.glob("*.safetensors") if p.stem.isdigit()],
        key=lambda p: int(p.stem),
    )
    if not files:
        raise SystemExit(f"pairs directory has no numbered .safetensors files: {src}")
    work_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir = work_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    old_text = load_file(str(text_src))
    new_text: dict[str, torch.Tensor] = {}
    if "empty" in old_text:
        new_text["empty"] = old_text["empty"]
    prompts_path = src / "prompts.json"
    prompts = {}
    if prompts_path.is_file():
        try:
            prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
        except ValueError:
            prompts = {}
    rows = []
    for slot, path in enumerate(files):
        num = int(path.stem)
        d = load_file(str(path))
        data_path = pairs_dir / f"{slot:03d}.safetensors"
        if not data_path.is_file():
            tmp = str(data_path) + ".tmp"
            save_file({k: v.contiguous() for k, v in d.items()}, tmp)
            Path(tmp).replace(data_path)
        day_path = pairs_dir / f"{slot:03d}_pos.png"
        night_path = pairs_dir / f"{slot:03d}_neg.png"
        for target, tags in ((day_path, ("pos", "day")), (night_path, ("neg", "night"))):
            if target.is_file():
                continue
            done = False
            for tag in tags:
                for pattern in (f"{num:03d}_{tag}.png", f"{num}_{tag}.png"):
                    cand = src / pattern
                    if cand.is_file():
                        target.write_bytes(cand.read_bytes())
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
        existing = []
        if scenes_path.is_file():
            try:
                existing = json.loads(scenes_path.read_text(encoding="utf-8"))
            except ValueError:
                existing = []
            if existing != rows:
                # Scene list changed: stale pair files cannot be reused safely.
                pairs_dir.mkdir(parents=True, exist_ok=True)
                for path in pairs_dir.glob("*"):
                    if path.is_file():
                        try:
                            path.unlink()
                        except OSError:
                            pass
        scenes_path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (work_dir / "prompts.json").write_text(
            json.dumps(_prompts_dict(rows), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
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
    pairs_dir = work_dir / "pairs"
    states: list[dict] = []
    for path in sorted(pairs_dir.glob("*.safetensors"), key=lambda p: int(p.stem)):
        if not path.stem.isdigit():
            continue
        slot = int(path.stem)
        if f"base{slot}" not in xs or f"day{slot}" not in xs or f"night{slot}" not in xs:
            continue
        d = load_file(str(path))
        h, w = [int(v) for v in d["hw"].tolist()]
        day_path = pairs_dir / f"{slot:03d}_pos.png"
        night_path = pairs_dir / f"{slot:03d}_neg.png"
        d["mask"] = (
            _light_masks(day_path, night_path, h, w)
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

"""Evaluation callbacks: sample grids and fixed-noise validation loss."""

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torch import Tensor

from kohakumoss.inference import grid
from kohakumoss.logging.log import get_logger
from kohakumoss.training.state import TrainState
from kohakumoss_common.calls import nothing

log = get_logger(__name__)


class FixedSigma:
    """Sampler returning one fixed sigma for every sample."""

    def __init__(self, sigma: float):
        self.sigma = sigma

    def sample(self, batch: int, generator, step: int) -> Tensor:
        return torch.full((batch,), self.sigma, dtype=torch.float32)


def _plain(value) -> bool:
    """A settings value worth recording (no tensors or lists of tensors)."""
    match value:
        case Tensor():
            return False
        case list() | tuple():
            return not any(isinstance(v, Tensor) for v in value)
    return True


class SampleGrid:
    """Every `every` steps: run the inference pipeline on the live training model.

    `pipeline(**settings) -> list[PIL.Image]` is `MossPipeline.from_components(...)` over
    the training backbone (no reload; adapters at the training multiplier). The model is
    put in eval mode and restored to train mode after; images and `settings.json` go to
    `<output>/samples/step_X/` and through the logger, and `<output>/samples/grid.png`
    is recomposed from every sampled step: prompts on the columns, steps on the rows.
    """

    def __init__(
        self,
        every: int,
        pipeline: Callable,
        settings: dict,
        output_dir: str,
        logger,
        model: torch.nn.Module,
        modes: tuple[Callable, Callable],
        at_zero: bool = False,
    ):
        self.every = every
        self.pipeline = pipeline
        self.settings = settings
        self.root = Path(output_dir) / "samples"
        self.logger = logger
        self.model = model
        self.eval_mode, self.train_mode = modes
        # 采样撞过 OOM / 异常就置真，后面的采样全部跳过 —— 一次采样失败不该带走整场训练。
        self.dead = False
        if at_zero:
            # 训练开始前采一次：adapter 处于初始权重，等价于底模出的原始图。
            self.on_step_end(SimpleNamespace(step=0), None)

    @torch.no_grad()
    def on_step_end(self, state: TrainState, out) -> None:
        if self.dead:
            return
        was_training = self.model.training
        self.eval_mode()
        self.model.eval()
        try:
            images = self._sample(state.step)
        except Exception as exc:
            # 原尺寸与小一档都失败：关掉后续采样，训练继续跑，权重还在。
            self.dead = True
            log.warning(
                f"sampling at step {state.step} failed, later samples are off, "
                f"training continues: {exc!r}"
            )
            return
        finally:
            self.model.train(was_training)
            self.train_mode()
        folder = self.root / f"step_{state.step:08d}"
        folder.mkdir(parents=True, exist_ok=True)
        for i, image in enumerate(images):
            image.save(folder / f"{i:03d}.png")
        plain = {k: v for k, v in self.settings.items() if _plain(v)}
        record = {"step": state.step, **plain}
        (folder / "settings.json").write_text(
            json.dumps(record, indent=2, default=str), encoding="utf-8"
        )
        self.logger.log_images("samples", images, state.step)
        self.compose()

    def _sample(self, step: int):
        """Sample once at the panel size; on OOM step down (x0.75, aligned to 64), retry
        once, and keep the smaller size from then on.

        Sampling peaks higher than training (a second full diffusion pass), so on an
        8 GB card it is usually what runs out first. Giving up outright would leave the
        whole run with no image to look at, and one size down still answers "is it
        learning"."""
        try:
            return self.pipeline(**self.settings)
        except Exception as exc:
            small = self._shrink()
            if small is None:
                raise
            log.warning(
                f"sampling at step {step}: {self.settings.get('sizes')} failed ({exc!r}); "
                f"retrying at {small['sizes']}, later samples use that size"
            )
            images = self.pipeline(**small)
            self.settings = small
            return images

    def _shrink(self):
        """`sizes` x 0.75 aligned to 64; None when there is nothing left to shrink."""
        sizes = self.settings.get("sizes")
        if not sizes:
            return None
        out = []
        for pair in sizes:
            try:
                w, h = int(pair[0]), int(pair[1])
            except (TypeError, ValueError):
                return None
            out.append((max(512, int(round(w * 0.75 / 64)) * 64),
                        max(512, int(round(h * 0.75 / 64)) * 64)))
        if out == [tuple(int(x) for x in p) for p in sizes]:
            return None
        return {**self.settings, "sizes": out}

    def compose(self) -> None:
        """`samples/grid.png` over every sampled step folder (rows) and prompt (columns)."""
        folders = sorted(p for p in self.root.glob("step_*") if p.is_dir())
        rows, labels = [], []
        for folder in folders:
            files = sorted(folder.glob("[0-9][0-9][0-9].png"))
            if files:
                rows.append([Image.open(f).convert("RGB") for f in files])
                labels.append(f"step {int(folder.name[5:])}")
        if not rows:
            # 一张都没采到（采样被跳过 / 全失败）：没有网格可拼，直接返回。
            return
        width = min(len(r) for r in rows)
        prompts = list(self.settings.get("prompts") or [])
        seeds = list(self.settings.get("seeds") or [])
        cols = [
            f"{seeds[i]}: {prompts[i]}" if i < len(seeds) and i < len(prompts) else ""
            for i in range(width)
        ]
        sheet = grid.compose([r[:width] for r in rows], labels, cols)
        sheet.save(self.root / "grid.png")


def _local(t: Tensor) -> Tensor:
    return t


class Validation:
    """Mean loss over fixed held-out batches at fixed sigmas and seeded noise.

    Each rank sums its local loss numerators and token counts; `reduce_loss` sums
    those over ranks (the training loss reduction), and the ratio is the global
    per-token mean even when ranks hold unequal or zero validation batches.
    """

    def __init__(
        self,
        every: int,
        make_step: Callable[[object], Callable],
        batches: list,
        sigmas: tuple[float, ...],
        seed: int,
        model: torch.nn.Module,
        modes: tuple[Callable, Callable],
        reduce_loss: Callable[[Tensor], Tensor] = _local,
        end_step: Callable[[], None] = nothing,
    ):
        self.end_step = end_step
        self.every = every
        self.batches = batches
        self.sigmas = tuple(sigmas)
        self.seed = seed
        self.steps = [make_step(FixedSigma(s)) for s in self.sigmas]
        self.model = model
        self.eval_mode, self.train_mode = modes
        self.reduce_loss = reduce_loss

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """Per-sigma and mean validation loss with noise reseeded per sigma (one host
        transfer for all sigmas)."""
        per_sigma = []
        for step in self.steps:
            step.noise_gen.manual_seed(self.seed)
            loss_total = count_total = None
            for b in self.batches:
                loss_sum, count = step.raw_loss(b)
                count = count.to(device=loss_sum.device, dtype=torch.float32).reshape(())
                loss_total = (
                    loss_sum.float().reshape(())
                    if loss_total is None
                    else loss_total + loss_sum.float().reshape(())
                )
                count_total = count if count_total is None else count_total + count
            if loss_total is None:
                device = torch.device(getattr(step, "device", None) or "cpu")
                loss_total = torch.zeros((), device=device, dtype=torch.float32)
                count_total = loss_total.clone()
            terms = self.reduce_loss(torch.stack((loss_total, count_total)))
            per_sigma.append((terms[0] / terms[1].clamp_min(1.0)).float().reshape(1))
        self.end_step()
        values = torch.cat(per_sigma).tolist() if per_sigma else []
        out = {f"val_loss@{s:g}": v for s, v in zip(self.sigmas, values)}
        out["val_loss"] = sum(values) / max(len(values), 1)
        return out

    def on_step_end(self, state: TrainState, out) -> None:
        was_training = self.model.training
        self.eval_mode()
        self.model.eval()
        try:
            state.metrics.update(self.evaluate())
        finally:
            self.model.train(was_training)
            self.train_mode()

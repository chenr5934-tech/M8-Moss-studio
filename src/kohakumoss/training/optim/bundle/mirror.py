"""Schedules for optimisers that are not torch.optim.Optimizer subclasses (the offload
AdamWs): AnySchedule runs on a holder optimiser and its lr is mirrored onto the real
one after each step."""

import torch

from kohakumoss.training.optim.schedule import build_schedule


class LRHolder(torch.optim.Optimizer):
    """Carries one schedule-driven lr per group of `groups`; never steps."""

    def __init__(self, groups: list[dict]):
        holder = [{"params": [torch.zeros(1)], "lr": g["lr"]} for g in groups]
        super().__init__(holder, {"lr": groups[0]["lr"] if groups else 0.0})

    def step(self, closure=None):
        return None


class MirrorSchedule:
    """`step()` advances the schedule and writes its lr into every group of `target`,
    each scaled by the group's initial lr ratio to group 0 (LoRA+ up-side groups keep
    their multiple)."""

    def __init__(self, target, schedule: dict, steps: int):
        self.target = target
        base = float(target.param_groups[0]["lr"])
        self.ratios = [float(g["lr"]) / base for g in target.param_groups]
        self.holder = LRHolder([{"lr": base}])
        self.schedule = build_schedule(self.holder, schedule, steps)
        self._mirror()

    def _mirror(self) -> None:
        lr = self.holder.param_groups[0]["lr"]
        for group, ratio in zip(self.target.param_groups, self.ratios):
            group["lr"] = lr * ratio

    def step(self) -> None:
        # 真实优化器在上游已经 step 过（Bundle.step 里先 optimizer.step 再走这里），
        # 所以 lr 该往前推进了。但 AnySchedule 绑的是从不 step 的 holder（LRHolder），
        # PyTorch 的 LRScheduler.step() 会看 `optimizer._opt_called` 判断调用顺序，
        # holder 那个标志永远为假 → 每一步都刷一条
        # "Detected call of `lr_scheduler.step()` before `optimizer.step()`" 的假警告。
        # 手动置位，既不改变 lr 行为，也不再骗人。
        self.holder._opt_called = True
        self.schedule.step()
        self._mirror()

    def state_dict(self) -> dict:
        return self.schedule.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.schedule.load_state_dict(state)
        self._mirror()


def schedule_for(optimizer, schedule: dict, steps: int):
    """AnySchedule on a torch optimiser, MirrorSchedule on anything else."""
    if isinstance(optimizer, torch.optim.Optimizer):
        return build_schedule(optimizer, schedule, steps)
    return MirrorSchedule(optimizer, schedule, steps)

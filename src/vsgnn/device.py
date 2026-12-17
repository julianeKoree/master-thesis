"""Where a model runs: the CPU or the Metal backend, by a short trial at startup.

    chosen, timed = device.pick(cfg.infra.device, trial)     # trial(device) -> seconds

``infra.device: cpu`` or ``mps`` names the device. ``auto`` runs the same piece of work on every
device the machine has and takes the fastest; what each took goes into the record of the run.
"""

from __future__ import annotations

from collections.abc import Callable

import torch


def available() -> list[str]:
    """The devices of this machine, the CPU first."""
    return ["cpu", *(["mps"] if torch.backends.mps.is_available() else [])]


def pick(wanted: str, trial: Callable[[torch.device], float] | None = None) -> tuple[torch.device, dict[str, float]]:
    """The device for ``wanted`` (``infra.device``), and with `auto` the seconds ``trial`` took
    on every device of the machine: the fastest is chosen, and a tie goes to the CPU."""
    if wanted not in ("auto", "cpu", "mps"):
        raise ValueError(f"infra.device is auto, cpu or mps; got {wanted!r}")
    if wanted != "auto":
        if wanted not in available():
            raise RuntimeError("infra.device names the Metal backend (mps), which this machine does not have")
        return torch.device(wanted), {}
    candidates = available()
    if len(candidates) == 1:
        return torch.device(candidates[0]), {}
    if trial is None:
        raise ValueError("infra.device: auto needs a benchmark: a piece of work to time on every device")
    timed = {name: float(trial(torch.device(name))) for name in candidates}
    return torch.device(min(candidates, key=lambda name: timed[name])), timed

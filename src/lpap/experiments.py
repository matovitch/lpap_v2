"""Versioned experiment arms (EXPERIMENTS.md). Promoting an arm to a later rung = raising its ``stop_at`` here.

Each arm is one fresh AE run (own HF run folder) from stage 1, 3 and 4 teachers. Historical noise-annealing
studies (S1, S2, S2a) are archived in git history and documented in EXPERIMENTS.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Arm:
    run: str
    overrides: dict[str, Any] = field(default_factory=dict)
    model_overrides: dict[str, Any] = field(default_factory=dict)


SEEDS = (2987, 2988, 2989)


def _arm(
    study: str,
    tag: str,
    seed: int,
    stop_at: int,
    *,
    optimizer: str = "schedulefree",
    lr: float | None = None,
    steps: int | None = None,
    model_overrides: dict[str, Any] | None = None,
    **extra: Any,
) -> Arm:
    overrides: dict[str, Any] = {
        "optimizer": optimizer,
        "seed": seed,
        "run.steps": stop_at if steps is None else steps,
        "run.stop_at": stop_at,
        **extra,
    }
    if lr is not None:
        overrides["learning_rate"] = lr
    return Arm(f"{study}-{tag}-s{seed}", overrides, dict(model_overrides or {}))


# S2b (mixed, completed): LR vs Schedule-Free, seed-2987 confirmation, and 30k anytime horizon.
S2B_MIXED = [
    _arm("s2b", "adamw-lr6x", 2988, stop_at=15000, optimizer="adamw", lr=1.68e-4),
    _arm("s2b", "sf-lr6x", 2987, stop_at=15000, lr=1.68e-4),
    _arm("s2a", "sf-lr6x", 2988, stop_at=30000, lr=1.68e-4),
    _arm("s2a", "sf-lr10x", 2988, stop_at=30000, lr=2.8e-4),
]

# S3 (completed): clean-slate Stage-5 AE with RMS-normalized Stage-4 decoders (0f88f8c),
# paired directly against s2a-sf-lr6x-s2988 (6.33e-3 @ 15k) with identical seed and optimizer defaults.
S3_DECRMS = [
    _arm("s3-decrms", "sf-lr6x", 2988, stop_at=15000, lr=1.68e-4),
]

# S4 (completed): CE-only decoders + soft scatter (9617e85), 2×2 paired Decoder RMS on/off × seeds 2988/2987.
S4_SOFT_DECRMS = [
    _arm("s4-soft-decrms", "on", 2988, stop_at=10000, lr=1.68e-4),
    _arm("s4-soft-decrms", "off", 2988, stop_at=10000, lr=1.68e-4, model_overrides={"decoder.rms_eps": None}),
    _arm("s4-soft-decrms", "on", 2987, stop_at=10000, lr=1.68e-4),
    _arm("s4-soft-decrms", "off", 2987, stop_at=10000, lr=1.68e-4, model_overrides={"decoder.rms_eps": None}),
]

# S4b (completed): 10k → 30k anytime resume of both seed-2987 S4 arms to test whether Decoder RMS
# on vs off converge at longer horizon and benchmark soft-scatter + CE-only decoders at S2b's 30k rung.
S4B_LONG_S2987 = [
    _arm("s4-soft-decrms", "on", 2987, stop_at=30000, lr=1.68e-4),
    _arm("s4-soft-decrms", "off", 2987, stop_at=30000, lr=1.68e-4, model_overrides={"decoder.rms_eps": None}),
]

# S4c (pre-registered): push winning RMS=off seed-2987 run to 100k in two ~3.25h molab rungs (30k→65k, 65k→100k).
S4C_OFF_65K = [
    _arm(
        "s4-soft-decrms",
        "off",
        2987,
        stop_at=65000,
        lr=1.68e-4,
        model_overrides={"decoder.rms_eps": None},
        **{"run.budget_minutes": 300},
    ),
]
S4C_OFF_100K = [
    _arm(
        "s4-soft-decrms",
        "off",
        2987,
        stop_at=100000,
        lr=1.68e-4,
        model_overrides={"decoder.rms_eps": None},
        **{"run.budget_minutes": 300},
    ),
]

STUDIES: dict[str, list[Arm]] = {
    "s2b-mixed": S2B_MIXED,
    "s3-decrms": S3_DECRMS,
    "s4-soft-decrms": S4_SOFT_DECRMS,
    "s4b-long-s2987": S4B_LONG_S2987,
    "s4c-off-65k": S4C_OFF_65K,
    "s4c-off-100k": S4C_OFF_100K,
}

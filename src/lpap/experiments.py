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

# S5 (pre-registered): three one-factor-at-a-time ablations at 15k against s4-soft-decrms-off-s2987
# (schedulefree 1.68e-4, decoder.rms_eps=None, decoder.position=True, ce_weight_power=1.0; valA 5.51 @15k):
#   1) classic AdamW with constant LR after 500-step warmup (min_lr_ratio=1.0)
#   2) removing learned decoder.position (with matched Stage-4 decoder-raw-nopos-* teachers)
#   3) magnitude-squared (a^2) CE weighting (with matched Stage-3 surrogate-ce2-* and Stage-4 decoder-raw-ce2-* teachers)
S5_SIMPLIFY_CE2 = [
    _arm(
        "s5",
        "adamw-const",
        2987,
        stop_at=15000,
        optimizer="adamw",
        lr=1.68e-4,
        model_overrides={"decoder.rms_eps": None},
        min_lr_ratio=1.0,
        **{"run.budget_minutes": 300},
    ),
    _arm(
        "s5",
        "nopos",
        2987,
        stop_at=15000,
        lr=1.68e-4,
        model_overrides={"decoder.rms_eps": None, "decoder.position": False},
        **{"run.budget_minutes": 300},
    ),
    _arm(
        "s5",
        "cesq",
        2987,
        stop_at=15000,
        lr=1.68e-4,
        model_overrides={"decoder.rms_eps": None},
        ce_weight_power=2.0,
        **{"run.budget_minutes": 300},
    ),
]

# S5 combo (pre-registered): combined simplification + a^2 CE run at 15k on seed 2987
# (constant-LR AdamW + decoder.rms_eps=None + decoder.position=False + ce_weight_power=2.0).
S5_COMBO = [
    _arm(
        "s5",
        "combo",
        2987,
        stop_at=15000,
        optimizer="adamw",
        lr=1.68e-4,
        model_overrides={"decoder.rms_eps": None, "decoder.position": False},
        min_lr_ratio=1.0,
        ce_weight_power=2.0,
        **{"run.budget_minutes": 300},
    ),
]

# S5 combo 65k continuation: resume s5-combo-s2987 from 15k → 65k (~4.9h on RTX PRO 6000) to compare directly
# against s4-soft-decrms-off-s2987 @ 65k (valA 4.489e-3).
S5_COMBO_65K = [
    _arm(
        "s5",
        "combo",
        2987,
        stop_at=65000,
        optimizer="adamw",
        lr=1.68e-4,
        model_overrides={"decoder.rms_eps": None, "decoder.position": False},
        min_lr_ratio=1.0,
        ce_weight_power=2.0,
        **{"run.budget_minutes": 360},
    ),
]

# S5 combo 100k continuation: resume s5-combo-s2987 from 65k → 100k (~3.3h on RTX PRO 6000).
S5_COMBO_100K = [
    _arm(
        "s5",
        "combo",
        2987,
        stop_at=100000,
        optimizer="adamw",
        lr=1.68e-4,
        model_overrides={"decoder.rms_eps": None, "decoder.position": False},
        min_lr_ratio=1.0,
        ce_weight_power=2.0,
        **{"run.budget_minutes": 300},
    ),
]

# S6: auto train-split signal normalization + N(0, 1) Stage-1 prior + per-pair 2-step FlowField restorers R_c,
# using the S5 combo recipe (constant-LR AdamW 1.68e-4 + decoder.rms_eps=None + decoder.position=False + a^2 CE).
S6_NORM_NORMAL_RC2 = [
    _arm(
        "s6",
        "norm-normal-rc2",
        2987,
        stop_at=15000,
        optimizer="adamw",
        lr=1.68e-4,
        model_overrides={
            "normalize": True,
            "prior.kind": "normal",
            "decoder.rms_eps": None,
            "decoder.position": False,
        },
        min_lr_ratio=1.0,
        ce_weight_power=2.0,
        restorer_steps=2,
        **{"run.budget_minutes": 300},
    ),
]

# S6b: exact same normalized + normal-prior + 2-step per-pair restorer recipe as S6,
# switched from constant-LR AdamW to Schedule-Free AdamW to smooth 10k-15k oscillation.
S6_NORM_NORMAL_RC2_SF = [
    _arm(
        "s6",
        "norm-normal-rc2-sf",
        2987,
        stop_at=15000,
        optimizer="schedulefree",
        lr=1.68e-4,
        model_overrides={
            "normalize": True,
            "prior.kind": "normal",
            "decoder.rms_eps": None,
            "decoder.position": False,
        },
        ce_weight_power=2.0,
        restorer_steps=2,
        **{"run.budget_minutes": 300},
    ),
]

# S6 65k continuation: resume s6-norm-normal-rc2-s2987 from 15k → 65k (~5.3h on RTX PRO 6000) to compare
# directly against s5-combo-s2987 @ 63.5k (4.275e-3) and s4-soft-decrms-off-s2987 @ 65k (4.489e-3).
S6_NORM_NORMAL_RC2_65K = [
    _arm(
        "s6",
        "norm-normal-rc2",
        2987,
        stop_at=65000,
        optimizer="adamw",
        lr=1.68e-4,
        model_overrides={
            "normalize": True,
            "prior.kind": "normal",
            "decoder.rms_eps": None,
            "decoder.position": False,
        },
        min_lr_ratio=1.0,
        ce_weight_power=2.0,
        restorer_steps=2,
        **{"run.budget_minutes": 360},
    ),
]

# S7: Architectural DC-drift control head-to-head at 15k on the S6 recipe (seed 2987, same norm-normal teachers):
#   1) anchor: image-anchored energy mean (e - mean(e) + mean(x)) in _encode — zero-mean flow residual, zero global drift
#   2) center: per-image zero-centering (e - mean(e)) in _encode — zero per-image mean, brightness via skewness/peaks
# (Earlier Arm 0 s7-sm5e4-s2987 with signed_mass_weight=5e-4 ran to 12.5k and regressed +17%; see EXPERIMENTS.md.)
S7_DC_CONTROL = [
    _arm(
        "s7",
        "anchor",
        2987,
        stop_at=15000,
        optimizer="adamw",
        lr=1.68e-4,
        model_overrides={
            "normalize": True,
            "prior.kind": "normal",
            "decoder.rms_eps": None,
            "decoder.position": False,
        },
        min_lr_ratio=1.0,
        ce_weight_power=2.0,
        restorer_steps=2,
        energy_mean="image",
        **{"run.budget_minutes": 240},
    ),
    _arm(
        "s7",
        "center",
        2987,
        stop_at=15000,
        optimizer="adamw",
        lr=1.68e-4,
        model_overrides={
            "normalize": True,
            "prior.kind": "normal",
            "decoder.rms_eps": None,
            "decoder.position": False,
        },
        min_lr_ratio=1.0,
        ce_weight_power=2.0,
        restorer_steps=2,
        energy_mean="zero",
        **{"run.budget_minutes": 240},
    ),
]

# S7 anchor 65k continuation: resume s7-anchor-s2987 from 15k → 65k (+50k steps, ~5.2h on fresh RTX PRO 6000)
# to test whether eliminating global DC drift removes S6's 20k–50k oscillation and beats S6's 50k record (4.174e-3).
S7_ANCHOR_65K = [
    _arm(
        "s7",
        "anchor",
        2987,
        stop_at=65000,
        optimizer="adamw",
        lr=1.68e-4,
        model_overrides={
            "normalize": True,
            "prior.kind": "normal",
            "decoder.rms_eps": None,
            "decoder.position": False,
        },
        min_lr_ratio=1.0,
        ce_weight_power=2.0,
        restorer_steps=2,
        energy_mean="image",
        **{"run.budget_minutes": 340},
    ),
]

# S7 anchor WSD cosine cooldown: resume s7-anchor-s2987 from 65k → 85k (+20k steps, ~2.1h on RTX PRO 6000)
# with smooth cosine decay 1.68e-4 → 1.68e-5 starting continuously at step 65,000.
S7_ANCHOR_COOLDOWN = [
    _arm(
        "s7",
        "anchor",
        2987,
        stop_at=85000,
        optimizer="adamw",
        lr=1.68e-4,
        model_overrides={
            "normalize": True,
            "prior.kind": "normal",
            "decoder.rms_eps": None,
            "decoder.position": False,
        },
        decay_start_step=65000,
        min_lr_ratio=0.1,
        ce_weight_power=2.0,
        restorer_steps=2,
        energy_mean="image",
        **{"run.budget_minutes": 240},
    ),
]

# S8 longer WSD: branch s8-anchor-long-s2987 from the pre-cooldown s7-anchor-s2987 @ 65k (HF commit 848626df),
# extend the constant-LR plateau to 105k, then cosine 105k → 135k down to 1.68e-6 (min_lr_ratio 0.01).
# +70k steps ≈ 7.4h on RTX PRO 6000 (2.5k steps ≈ 15.9 min). The parent run stays untouched.
S8_ANCHOR_LONG = [
    _arm(
        "s8",
        "anchor-long",
        2987,
        stop_at=135000,
        optimizer="adamw",
        lr=1.68e-4,
        model_overrides={
            "normalize": True,
            "prior.kind": "normal",
            "decoder.rms_eps": None,
            "decoder.position": False,
        },
        decay_start_step=105000,
        min_lr_ratio=0.01,
        ce_weight_power=2.0,
        restorer_steps=2,
        energy_mean="image",
        **{"run.budget_minutes": 540, "run.parent": "s7-anchor-s2987@848626df875f168fd1613595b594c3fcb6feabbc"},
    ),
]

STUDIES: dict[str, list[Arm]] = {
    "s2b-mixed": S2B_MIXED,
    "s3-decrms": S3_DECRMS,
    "s4-soft-decrms": S4_SOFT_DECRMS,
    "s4b-long-s2987": S4B_LONG_S2987,
    "s4c-off-65k": S4C_OFF_65K,
    "s4c-off-100k": S4C_OFF_100K,
    "s5-simplify-ce2": S5_SIMPLIFY_CE2,
    "s5-combo": S5_COMBO,
    "s5-combo-65k": S5_COMBO_65K,
    "s5-combo-100k": S5_COMBO_100K,
    "s6-norm-normal-rc2": S6_NORM_NORMAL_RC2,
    "s6-norm-normal-rc2-sf": S6_NORM_NORMAL_RC2_SF,
    "s6-norm-normal-rc2-65k": S6_NORM_NORMAL_RC2_65K,
    "s7-dc-control": S7_DC_CONTROL,
    "s7-anchor-65k": S7_ANCHOR_65K,
    "s7-anchor-cooldown": S7_ANCHOR_COOLDOWN,
    "s8-anchor-long": S8_ANCHOR_LONG,
}

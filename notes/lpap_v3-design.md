# lpap_v3: progressive compression before the abrupt one

Clean write-up of the idea. The raw discussion, kept verbatim, is in
[`lpap_v3-progressive-energy-idea.md`](lpap_v3-progressive-energy-idea.md).
Status: idea, not started. Step 0: settle the [glossary](glossary.md).

## Motivation

In lpap_v2 the image goes to the energy in one abrupt compression step. The
geometry of the learned energy space is then mostly dictated by the loss and
the architecture, not by what a good representation would look like. Hint:
lpap_v2 seems to reconstruct worse than a classic autoencoder of similar size
(**to be checked**). Hypothesis: mappings learned progressively, through
gradually narrower layers, are richer than one big jump.

lpap_v3 learns a better energy space by starting from progressively compressed
autoencoder latents, then hands that space back to lpap_v2.

## Pipeline

### Phase 1: exact PCA (frozen teacher)

Fit exact PCA on the training split (100% permutation-invariant, 2 seconds,
zero dead dimensions) and freeze it. Let `z = U^T (x - μ) ∈ ℝ^N` be the
principal coordinates ordered by descending variance.

Pick bit-matched rung widths `C_eff` accounting for LPAP's ~2.4 bits/slot dib
entropy at 16-bit floats: **`148 / 296 / 584`** (nearest multiples of 4/8 to
`147 / 296 / 585`). Each rung `C` defines:
- A **disjoint orthogonal coordinate slice** (each normalized by its single
  train-split scalar RMS before entering its lifter, preserving variance
  ordering inside each slice while putting all 4 lifters on unit-RMS inputs):
  - `z_128 = z[:148] / rms_128` (148 dims)
  - `z_256 = z[148:296] / rms_256` (148 dims)
  - `z_512 = z[296:584] / rms_512` (288 dims)
  - `z_ll  = z[584:1024] / rms_ll` (440 dims)
- A frozen raw signal-space **teacher target**:
  `x_C* = μ + U[:, :C_eff] z[:C_eff]` (and raw `x` for lossless).

### Phase 2: additive lifter stack + permutation-invariant LPAP (clean slate)

Build a single `N`-dim energy `e_ll` (`N = 1024`) as an **additive stack** of
tapered, permutation-invariant **lifters** over the disjoint PCA slices
(`lift_128` largest → `delta_ll` simplest):

    e_128 = lift_128(z[:148])
    e_256 = e_128 + delta_256(z[148:296])
    e_512 = e_256 + delta_512(z[296:584])
    e_ll  = e_512 + delta_ll(z[584:1024])

Because the PCA slices are orthogonal, `delta_ll` never sees `z[:584]` and
structurally cannot bypass coarser rungs.

All LPAP backend modules are trained from a **clean slate** (no v2 warm-start),
starting **purely joint from step 0** (add a short surrogate/resolver warm-up
only if early diagnostics show noisy straight-through gradients hurting the
lifters).
We drop the ODE/flow formulation: `restorers`, shared `renderer`, and Phase 3's
`energizer` are **direct Pre-Norm ResMLPs** (linear skip + residual MLP blocks),
making the entire method 100% permutation-invariant and signal-agnostic (e.g.
applicable to LLM token embeddings) with 1 pass instead of 4 Euler steps.

**Deterministic upper-triangular sublosses (10 passes, per-tier equal weight):**
For every tier `C` and every prefix `e_{C'}` with `C' ≥ C`, run `e_{C'}`
through tier `C`'s chain (`surrogate_C → LPAP_C → resolver_C → restorer_C →
shared renderer`) and grade against `x_C*`, averaging within each tier so all
four tiers (`128 / 256 / 512 / ll`) carry equal weight (`1/4` each):

- `LPAP_128` on `{e_128, e_256, e_512, e_ll}` → mean of 4 losses vs `x_128*`
- `LPAP_256` on `{e_256, e_512, e_ll}` → mean of 3 losses vs `x_256*`
- `LPAP_512` on `{e_512, e_ll}` → mean of 2 losses vs `x_512*`
- `lossless` on `{e_ll}` → 1 loss vs raw `x`

`surrogate_ce` and `probe_ce` run on the same stacked inputs using `lpap_v2`'s
exact `FOUNDATION §3` gradient routing (exact forward, `surrogate_through` +
`decoder_through` with detached params) and **`a²`-weighted** CE
(`ce_weight_power = 2.0`, `resolver` with `rms_eps = None`, `position = False`
as in S6–S8), **averaged per tier** across prefixes (`÷4`, `÷3`, `÷2`) so every
tier's `surrogate` and `resolver` receive equal CE step scale. Energy `e_C` is
left **free** (no per-sample mean anchoring, keeping it generic for arbitrary
vectors).

**Balanced sizing (RTX 6000 96 GB, `B = 64`, `bf16`):**
All Pre-Norm ResMLPs use `d_model = 1024`, hidden width `d_ff = 2048` (~4.2M
params/block, zero-init residual outputs). `lift_128`, `restorer_C`, `renderer`,
and `energizer` keep a linear/identity skip from input to output; `delta_256`,
`delta_512`, and `delta_ll` terminate with a zero-init output head
(`LayerNorm → Linear₀(1024 → 1024)`) and no raw skip into `e_C`, so every
`delta_C` starts at exact `0` at step 0 while keeping full gradients through
its blocks:
- Tapered lifter stack (47M total): `lift_128` 4 blocks (~17M), `delta_256` 3
  blocks + `Linear₀` (~14M), `delta_512` 2 blocks + `Linear₀` (~10M), `delta_ll`
  1 block + `Linear₀` (~6M).
- Tapered per-pair `restorer_C` (`3 / 2 / 1` blocks = `12.6M / 8.4M / 4.2M`,
  ~25.2M total — heavier for `c128` with 87.5% dropped coords, lighter for
  `c512`), alongside the ~6–9M/pair Transformers (`surrogate`: 12L/256d ~9.5M
  × 3, `resolver`: 8L/256d ~6.3M × 3).
- Shared `renderer`: 4 blocks (~17M).
- Phase 3 `energizer`: 6 blocks (~25M).
Phase 2 totals ~137M params (~15–25 GB VRAM at `B = 64` including the 9
stacked Transformer passes, leaving ample headroom and fast step times).

Why this replaces the earlier `judge` + `spread` design:
- **No `judge` / Hessian:** supervising `x̂_C` directly against `x_C*`
  eliminates the frozen encoder's null-space blind spot and avoids estimating a
  global Gauss-Newton metric `G_C`.
- **No `spread` loss, no `delta_ll` shortcut:** disjoint orthogonal slices +
  deterministic prefix/full-stack supervision force every rung to carry its
  tier's information without higher deltas clobbering coarser LPAP codes.

This phase still cannot beat PCA at reconstruction (it's an autoencoder of a
PCA ladder), and that's fine: **the goal is a good energy space, not
reconstruction quality.**

*(Stashed alternative: skip the lifter stack and train a single `energizer(x) →
e` directly against `x_C*`.)*

### Phase 3: back to single energizer + raw post-training

1. Train a single permutation-invariant `energizer(x) → e` to reproduce Phase
   2's `e_ll`.
2. Fine-tune the full system (`energizer` + LPAP chains + `restorers` +
   `renderer`) on raw signal L2 (`||x̂_C - x||^2`) using the same `FOUNDATION §3`
   routing (exact LPAP forward, `surrogate_C` for backward STE). PCA and lifters
   are discarded; surrogates, resolvers, restorers, and renderer are initialized
   from their Phase 2 weights.

### Phase 4 (optional): exact-LPAP backend polish

Freeze `energizer` and drop `surrogate_C` completely, then run a short polish
of `resolver_C + restorer_C + renderer` on the fixed exact LPAP codes (fast,
zero selection drift, cleans up any residual train/inference mismatch).

## First checks

1. Fair bit-matched baseline table on `valA` (1024-dim, `×1e-3` MSE, `N(0,1)`
   empirical dib entropy `H(dib) ≈ 2.39 / 2.47 / 2.28` bits/slot):
   - S8 LPAP (`c128 / c256 / c512 / ll`): `8.51 / 4.64 / 1.64 / 0.15` (mean `3.733`)
   - PCA at `C`: `7.50 / 4.53 / 1.95`
   - PCA at LPAP `C_eff` (16b: `148 / 296 / 584`): `6.84 / 3.95 / 1.51`
   - Indep-Dec ResMLP Ladder AE (`148 / 296 / 584`, 15.4M): `6.85 / 3.96 / 1.54`
   - Perm-invariant Linear Top-`C` AE (`128 / 256 / 512 / ll`): `4.73 / 2.30 / 0.54 / 0.01`

## Open questions

- Names: final review of [`glossary.md`](glossary.md) alongside the visual
  alignment diagram.

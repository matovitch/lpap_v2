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

### Phase 1: classic ladder autoencoder (frozen teacher)

Train a generic (permutation-invariant) classic autoencoder whose encoder
narrows through intermediate rungs of bit-matched widths `C_eff` (accounting
for LPAP's ~2.4 bits/slot dib entropy — e.g. `147 / 296 / 585` at 16-bit
floats or `166 / 335 / 658` at 8-bit floats), with a decoder head per rung.
Write `h_C(x)` for the rung latent and `x_C* = dec_C(h_C(x))` for its
reconstruction. After training, **both the ladder encoder and ladder decoders
are frozen for the rest of lpap_v3**.

### Phase 2: additive lifter stack → single progressive energy

Build a single `N`-dim energy `e_ll` (`N = 1024`) as an **additive stack** of
per-rung **lifters** over the frozen ladder latents:

    e_128 = lift_128(h_128)
    e_256 = e_128 + delta_256(h_256)
    e_512 = e_256 + delta_512(h_512)
    e_ll  = e_512 + delta_ll(x)

Feed **both** each prefix `e_C` and the full stack `e_ll` through tier `C`'s
lpap chain (`surrogate → resolver → restorer`) and the **shared** renderer
(or randomly choose prefix vs. `e_ll` per step as delta-dropout), and feed
`e_ll` through the lossless path. Supervise with plain image L2 against the
frozen ladder reconstructions (and raw `x` for lossless):

    L_C  = || x̂_C(e_C) - x_C* ||^2 + || x̂_C(e_ll) - x_C* ||^2
    L_ll = || x̂_ll(e_ll) - x ||^2

Why this replaces the earlier `judge` + `spread` design:
- **No `judge` / Hessian:** supervising `x̂_C` directly against `x_C*`
  eliminates the frozen encoder's null-space blind spot and avoids estimating a
  global Gauss-Newton metric `G_C`.
- **No `spread` loss, no `delta_ll` shortcut:** supervising `e_C` forces every
  coarse rung to actually carry its tier's information, while supervising `e_ll`
  on every tier forces higher deltas not to disrupt coarser LPAP codes (so
  Phase 3's single `energizer` gets a valid progressive target).

This phase still cannot beat the ladder at reconstruction (it's an autoencoder
of an autoencoder), and that's fine: **the goal is a good energy space, not
reconstruction quality.**

*(Stashed alternative: skip the lifter stack and train a single `energizer(x) →
e` directly against `x_C*`.)*

### Phase 3: back to lpap_v2

1. Train lpap_v2's single `energizer` to reproduce Phase 2's `e_ll`.
2. Fine-tune full lpap_v2 on raw image L2 (`||x̂_C - x||^2`). The ladder and
   lifters are discarded; surrogates, resolvers, restorers, and renderer can be
   warm-started from their Phase 2 weights.

## First checks

1. Fair bit-matched baseline table on `valA` (1024-dim, `×1e-3` MSE, `N(0,1)`
   empirical dib entropy `H(dib) ≈ 2.39 / 2.47 / 2.28` bits/slot):
   - S8 LPAP (`c128 / c256 / c512 / ll`): `8.51 / 4.64 / 1.64 / 0.15` (mean `3.733`)
   - PCA at `C`: `7.50 / 4.53 / 1.95`
   - PCA at LPAP `C_eff` (16b: `147 / 296 / 585`): `6.88 / 3.95 / 1.51`
   - PCA at LPAP `C_eff` (8b: `166 / 335 / 658`): `6.34 / 3.46 / 1.14`
   - 13.1M perm-invariant ResMLP Ladder AE (`128 / 256 / 512`): `7.53 / 4.59 / 2.02`
   - Perm-invariant Linear Top-`C` AE (`128 / 256 / 512 / ll`): `4.73 / 2.30 / 0.54 / 0.01`

## Open questions

- Phase 1 rung widths: settled on 16-bit float matching (`147 / 296 / 585`, or
  nearest multiples of 4/8 if convenient for kernels).
- Ladder architecture (Phase 1): generic permutation-invariant design.
- Whether to evaluate both `e_C` and `e_ll` every step or use stochastic delta-dropout for half the compute.
- Names: see [`glossary.md`](glossary.md) (step 0).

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

### Stage A: classic autoencoder

Train a plain autoencoder whose encoder narrows through intermediate layers of
widths `C` (the lpap tiers, e.g. 128 / 256 / 512). Write `h_C(x)` for the
activation at width `C`. After training, **the encoder is frozen for the rest
of lpap_v3**.

### Stage B: whitened latent metric (per tier)

The latent loss below should measure differences the way the image cares about
them, not in the encoder's arbitrary basis. For each tier `C`:

1. Estimate the expected Hessian of the image L2 loss w.r.t. `h_C`, in
   Gauss-Newton form: `G_C = E_x[J^T J]`, where `J` is the decoder Jacobian at
   `h_C(x)`. A few VJPs with random image-space vectors per sample are enough.
2. Eigendecompose `G_C = U Λ U^T` and set `W_C = Λ^{1/2} U^T`: a rotation that
   makes the expected Hessian diagonal, then a scaling that makes it `I`.
3. Define the tier metric `d_C(a, b) = ||W_C (a - b)||^2 = (a-b)^T G_C (a-b)`.

This is plain L2 after a fixed linear map, computed once. The eigenvalues also
show how balanced the latent features are and reveal dead directions; clamp or
drop near-zero eigenvalues.

### Stage C: energies from autoencoder latents

For each tier `C`, train a new head (name TBD, to avoid confusion with lpap
decoders) mapping `h_C(x)` to an **energy** `e_C` with the same dimension as
the input signal (32×32 = 1024). Each energy goes through its own lpap chain,
surrogate → decoder → restorer, and then through the **shared** renderer,
giving a reconstruction `x̂_C`.

Loss per tier: instead of image L2, pass `x̂_C` through a second instance of
the same frozen encoder and compare at the same width:

    L_C = d_C( h_C(x̂_C), h_C(x) )

So the model preserves the autoencoder latent, not the pixels. This stage
cannot beat the autoencoder at reconstruction (it's an autoencoder of an
autoencoder), and that's fine: **the goal is a good energy space, not
reconstruction quality.**

Bundle regularizer (spread): the per-tier energies of one image, lossless
included, should stay close together. The penalty is their spread around the
unweighted mean, which equals the average of all pairwise squared differences,
so no order is needed and no tier is singled out:

    ē = (1/K) Σ_i e_{C_i}
    S = (1/K) Σ_i ||e_{C_i} - ē||^2  =  (1/(2K²)) Σ_{i,j} ||e_{C_i} - e_{C_j}||^2

Variants to keep in mind: divide by the mean ||e||² if the energy scale isn't
pinned by the prior (otherwise the energies can shrink together), or pull each
energy toward a stop-gradient ē. A GAN-like alternating schedule was considered
to phase in the tightening, but a regularizer is likely simpler.

Loss budget: low-C tiers carry most of the loss, as in lpap_v2. That's
intended, since they hold the coarse sketch of the image.

### Stage D: back to lpap_v2

1. Retrain lpap_v2 stage 1 to produce the **lossless energy**, using the
   lossless-tier energy from stage C as the target (hoping the spread is small
   enough for it to stand for all tiers).
2. Retrain a full lpap_v2 from there. The autoencoder encoder is no longer
   used; other modules (surrogates, decoders, restorers, renderer) may be
   initialized from their lpap_v3 weights.

## First checks

1. Baseline: a classic autoencoder at matched latent size vs. the lpap_v2
   record (s8, valA 3.733e-3). If the gap isn't real, the motivation weakens.
2. Spectrum of `G_C` on the trained autoencoder: how balanced are the latent
   directions, and are any dead?

## Open questions

- Spread weight vs the per-tier losses; whether a scale-free spread is needed.
- Names: see [`glossary.md`](glossary.md) (step 0).
- Whether the expected (averaged) Hessian metric is enough, or per-sample
  Jacobian orthogonality is ever needed (not planned).

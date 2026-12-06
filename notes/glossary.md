# Glossary (draft, step 0 of lpap_v3)

Goal: one name per concept, unambiguous without context, used in code and
docs. Existing lpap_v2 terms come from [`FOUNDATION.md`](../FOUNDATION.md) §1–2.
**Proposed** names are suggestions to discuss; nothing is renamed in code yet.

## Signals and spaces

| Term | Meaning | Status |
| --- | --- | --- |
| **image** `I` | input, `[0,1]^{B×1×N}`, Hilbert order, `N = 1024` (32×32) | lpap_v2 |
| **energy** `x` | flow latent at `t = 0`, same size as the image (`ℝ^{B×N}`) | lpap_v2 |
| **decoded energy** `ê` | energy rebuilt from one pair's code (scatter) | lpap_v2 |
| **tokens** | `x[..., G] ∈ ℝ^{B×C×P}`, energy folded by the lane table | lpap_v2 |
| **code** | per bucket: signed amplitude `a_b` and dib `d_b` | lpap_v2 |
| **pair** `r` | `(C, k_max, seed)`; one compression level (`c128_k16` … `lossless`) | lpap_v2 |
| **tier** | informal for a pair's width `C`; prefer **pair** in code | proposed |
| **rung latent** `h_C` | ladder AE activation at width `C` | proposed (v3) |

## Modules

| Term | Meaning | Status |
| --- | --- | --- |
| **flow** `v_θ` | bidirectional velocity field, `t ∈ [−1, 1]` | lpap_v2 |
| **energizer** | flow copy integrating image → energy (`v_i2e`, `t: −1 → 0`). Today called `encoder` | proposed rename |
| **renderer** | flow copy integrating decoded energy → image (`v_e2i`, `t: 0 → 1`) | lpap_v2 |
| **LPAP** | exact compression operator per pair, no params | lpap_v2 |
| **surrogate** | per lossy pair: tokens → local-class logits, differentiable stand-in for LPAP | lpap_v2 |
| **frontend** | per lossy pair, no params: LPAP outputs → amplitude, dib | lpap_v2 |
| **resolver** | per lossy pair: code → probe logits (which probe each kept value came from). Today called `decoder` | proposed rename |
| **restorer** | used in the v3 note between decoder and renderer; definition to confirm | **to define** |
| **ladder** | the classic autoencoder of lpap_v3, with progressively narrower widths `C` | proposed (v3) |
| **ladder encoder** / **ladder decoder** | its two halves; the encoder is frozen after training | proposed (v3) |
| **judge** | second frozen copy of the ladder encoder, used only in the latent loss | proposed (v3) |
| **lifter** | per tier: rung latent `h_C` → energy `e_C` (`N`-dim) | proposed (v3) |

With these, bare "encoder", "decoder" and "autoencoder" are avoided; "AE
stage" in lpap_v2 would read "energizer + renderer stage".

## Training constructs

| Term | Meaning | Status |
| --- | --- | --- |
| **pair bundle** | lpap_v2: `{G, surrogate, resolver}` owned by one pair | lpap_v2 |
| **spread** | v3: regularizer on the per-tier energies of one image, mean squared L2 distance to their unweighted mean (= average pairwise squared distance / 2) | proposed (v3) |
| **latent loss** `d_C` | v3: whitened L2 between judge outputs at width `C` | proposed (v3) |
| **whitening map** `W_C` | `Λ^{1/2} U^T` from the expected Gauss-Newton Hessian `G_C = E[JᵀJ]` | proposed (v3) |

Note: "bundle" already means *pair bundle* in lpap_v2, hence **spread** for the
v3 regularizer.

# Glossary (draft, step 0 of lpap_v3)

Goal: one name per concept, unambiguous without context, used in code and
docs. Existing lpap_v2 terms come from [`FOUNDATION.md`](../FOUNDATION.md) §1–2.
**Proposed** names are suggestions to discuss; nothing is renamed in code yet.

## Signals and spaces

| Term | Meaning | Status |
| --- | --- | --- |
| **image** `I` | input, `[0,1]^{B×1×N}`, Hilbert order, `N = 1024` (32×32) | lpap_v2 |
| **energy** `e` | `N`-dim latent fed into LPAP (`ℝ^{B×N}`), left free (unanchored) | lpap_v2 / v3 |
| **decoded energy** `ê` | energy rebuilt from one pair's code (scatter) | lpap_v2 |
| **tokens** | `x[..., G] ∈ ℝ^{B×C×P}`, energy folded by the lane table | lpap_v2 |
| **code** | per bucket: signed amplitude `a_b` and dib `d_b` | lpap_v2 |
| **pair** `r` | `(C, k_max, seed)`; one compression level (`c128_k16` … `lossless`) | lpap_v2 |
| **tier** | informal for a pair's width `C`; prefer **pair** in code | proposed |
| **rung slice** `z_C` | disjoint PCA coordinate slice for rung `C` (`z[:148]`, `z[148:296]`, `z[296:584]`, `z[584:1024]`) | proposed (v3) |
| **teacher target** `x_C*` | frozen PCA reconstruction at bit-matched width `C_eff`, signal-space target for tier `C` | proposed (v3) |

## Modules

| Term | Meaning | Status |
| --- | --- | --- |
| **flow** `v_θ` | bidirectional velocity field, `t ∈ [−1, 1]` | lpap_v2 |
| **energizer** | direct Pre-Norm ResMLP: signal → energy (`N → N`), permutation-invariant (replaces v2 `encoder` / flow) | proposed (v3) |
| **renderer** | shared direct Pre-Norm ResMLP: restored energy → signal (`N → N`), permutation-invariant | proposed (v3) |
| **LPAP** | exact compression operator per pair, no params | lpap_v2 |
| **surrogate** | per lossy pair: tokens → local-class logits, differentiable stand-in for LPAP | lpap_v2 |
| **frontend** | per lossy pair, no params: LPAP outputs → amplitude, dib | lpap_v2 |
| **resolver** | per lossy pair: code → probe logits (which probe each kept value came from). Today called `decoder` | proposed rename |
| **restorer** | per lossy pair: direct Pre-Norm ResMLP mapping decoded energy `ê` → restored energy before the shared `renderer` | proposed (v3) |
| **ladder** | Phase 1 frozen teacher: exact PCA with bit-matched widths `C_eff` (`148 / 296 / 584`) | proposed (v3) |
| **lifter** (`lift_128`, `delta_C`) | per-rung module in the tapered additive stack building `e_ll = lift_128(z[:148]) + Σ delta_C(z_C)` | proposed (v3) |

With these, bare "encoder", "decoder" and "autoencoder" are avoided; "AE
stage" in lpap_v2 would read "energizer + renderer stage".

## Training constructs

| Term | Meaning | Status |
| --- | --- | --- |
| **pair bundle** | lpap_v2: `{G, surrogate, resolver}` owned by one pair | lpap_v2 |
| **lifter stack** | v3: additive energy construction `e_ll = e_128 + Δ_256 + Δ_512 + Δ_ll`, fed into every LPAP tier | proposed (v3) |

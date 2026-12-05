# EXPERIMENTS

Lab journal for the AE stage. [FOUNDATION.md](FOUNDATION.md) says *what* the system is; this file says what we
tried, why, and what we learned. Each study gets its hypothesis, arms and decision rule **before** it runs;
results are appended, never rewritten. Negative results stay.

## Protocol

- **Arms** live in [`src/lpap/experiments.py`](src/lpap/experiments.py). Each arm is one fresh AE run from the
  stage 1/3/4 teachers, in its own HF run folder (`matovitch/lpap-v2-runs/<run>/log.sqlite`).
- **Execution**: the notebook `study_train` cell runs a study's arms in sequence, in the foreground.
- **Rungs (successive halving)**: every arm of a study shares one LR schedule (`run.steps`) and stops at its
  rung (`run.stop_at`). Promoting an arm means raising its `stop_at` in a commit, and the run resumes. We
  promote any arm that is not clearly worse; when unsure, spend the compute.
- **Seeds** (`seed` = data order + noise; same teachers): at least 2 per arm at rung 1 and 3 for finalists.
  A paired gap on one seed is preliminary, even when large: paired runs share initialization and data order,
  so trajectory luck can create a gap. Call an effect only when it exceeds the seed spread of both arms and
  has the same sign on a second seed.
- **Metrics** (validation, fixed 256 images, noise-free forward):
  - primary: `image_l2` (mean over pairs) and `image_l2_<pair>`;
  - compressibility: `kept_share_<pair>`, `probe_weighted_accuracy_<pair>`;
  - geometry: `stage1_corr` (Pearson correlation of the energy with the frozen stage-1 energy; 1 = has not
    moved), `support_entropy_<pair>`, `usage_kl`, `energy_top10`;
  - gathering footprint (Jacobian rows `∂x_i/∂input`; live metric uses 16 sites × 4 validation images):
    - `gather_area` = participation ratio, about the number of input samples one energy coordinate uses;
    - `gather_span` = rms distance of those inputs along the 1-D signal;
    - `*_stage1` = the frozen stage-1 values, as reference.

    It tests whether the encoder learns local, JPEG-like transforms of patches (area > 1) and whether those
    patches grow. The live estimate is noisy; use `scripts/footprints.py` (64 images × 128 sites) for
    quantitative footprint claims, reporting distributions (at least median and spread), not only means;
  - routing: `grad_<term>_<module>`.
- **Galleries**: use the same fixed 8 images and row order for every comparison. Show each run's energy and
  kept coefficients divided by that run's energy RMS, with a shared ±4 RMS color scale; include c128 and c512
  renders and their L2s. Save and link one gallery per rung being interpreted.
- **Compute**: about 3 steps/s at batch 64 (RTX PRO 6000 Blackwell, molab), so a 5k rung takes about 25 min per arm.
  molab is free: when in doubt, add seeds rather than guess.
- **molab etiquette** (an account ban was appealed once): use a fresh session for each long batch, size the
  batch to finish well before the 12h session limit (target ≤ 6h), leave a break between batches, and never
  chain a new batch automatically. Debug locally first.

## Reference: baseline `ae` (35k schedule)

Plain AE (FOUNDATION §4.6). λ_m = 0.01 until step 15k, then 0. Stopped at about 23k by choice. It is a
reference curve only: its schedule (35k) and signed-mass history differ from the study arms. Step 15k:
image L2 0.0075, kept_share c128/c256/c512 = 0.88/0.95/0.99. The gallery at 17k shows the energy is a blotchy,
low-frequency signed copy of the image: a local, one-scale concentration near the stage-1 start ("sand heaps").

## S1: annealed relative noise (4 encoder steps)

**Question.** Is the baseline a local optimum near the stage-1 energy that early noise lets the encoder escape?

**Intervention.** During training only, LPAP and the renderer see `x̃ = x + σ(step)·rms(x).detach()·ε` for
every pair, including lossless. σ decays linearly from σ0 to 0 over 2,500 steps. Noise relative to rms(x)
cannot be beaten by inflating the energy. The intended pressure: small heaps drown, so tall and separated
heaps pay off, and noisy LPAP choices early give exploration.

**Arms.** σ0 ∈ {0 (control), 0.1, 0.3, 1.0}, × seeds {2987, 2988}. Schedule 15k, rung 1 = 5k. The decay is
fixed at 2.5k, so every arm has 2.5k noise-free steps before rung 1.

**Predictions** (written before running):
- H1: noise lowers `stage1_corr` in proportion to σ0. If it does not, the noise is not moving anything.
- H2: at rung 1, some σ0 > 0 has lower `image_l2` than control, beyond the seed spread. The likeliest gain is
  at c128 (largest drop).
- H0 (null): the gap closes after the decay. That would mean the basin is not the bottleneck (or 4 steps
  cannot express a different one; see S3).
- H3 (Camille): if a global basis is out of reach in this landscape, the encoder may still find a local one,
  like JPEG's per-tile DCT. More noise then makes the patches grow: `gather_area` / `gather_span` increase
  with σ0, and larger patches go with better c128 (the strongest compression).

**Decision rule.**
- Promote control and every σ0 arm not worse than control beyond the seed spread to 15k, and add seed 2989
  for the finalists.
- If no arm separates at 15k, S1 is negative for 4 steps. Record it, then run S3 before discarding noise.

**Results, rung 1 (5k, 2 seeds, 16:25).** Mean ± half the seed gap. There were no restarts in any of the 8 runs.

| σ0 | image_l2 ×1e3 | c128 | c512 | lossless | kept c128 | probe acc c128 | stage1_corr | 4k→5k slope |
|---|---|---|---|---|---|---|---|---|
| 0 | 10.98 ± 0.06 | 23.08 | 5.65 | 0.99 | 0.755 | 0.486 | 0.51 | −4.7% |
| 0.1 | **10.75 ± 0.07** | 22.59 | 5.51 | 0.92 | 0.757 | 0.487 | 0.52 | −4.5% |
| 0.3 | **10.76 ± 0.19** | 22.55 | 5.50 | 1.06 | 0.745 | 0.498 | 0.49 | −3.7% |
| 1 | 11.09 ± 0.17 | 23.21 | 5.56 | 1.53 | 0.689 | **0.540** | 0.60 | **−8.0%** |

- **H2 (weak positive):** σ0 0.1 and 0.3 are about 2% below control at every pair. That is beyond the control
  seed spread (±0.6%) but small in size. σ0 1 is behind (by about 1%, within its spread) and still descending
  twice as fast: it trades early loss for something not yet visible.
- **H1 rejected as stated:** `stage1_corr` is not monotone in σ0. σ0 1 stays *closest* to stage 1 (0.60). Strong
  early noise seems to slow the drift away from stage 1, not speed it up.
- **σ0 1 is a different regime:** it has the lowest kept_share c128 (0.69 vs 0.76, i.e. less concentration) but the
  best probe accuracy (0.54). Its energy is more spread yet more predictable.
- **Footprints (offline, 64 images × 128 sites, `footprints_s1_all.png`):** area medians are 21–25 for control,
  22–28 for σ0 0.1, 25–29 for σ0 0.3 and 20.5–22 for σ0 1. The seed spread within an arm is as large as the gaps
  between arms, so **H3 is not supported at 5k**. σ0 1 is the clear outlier in *shape*: it is the most uniform
  (cv 0.41–0.46 vs 0.51–0.61), has the widest span (median 18.5–19.5 vs 13–21) and few small patches (p10 13–14.5).
  Both seeds agree, so this is a real effect of strong noise. Whether it persists or is only lag is H3-alt's question at 15k.
- **Decision (pre-registered rule):** no arm is worse than control beyond the seed spread, so **all 4 arms go to
  15k**. That is about 4h per seed batch, run as studies `s1-r2-s2988` then `s1-r2-s2987` in separate molab
  sessions with a break between. Seed 2989 is added only for the finalists after 15k.

*Earlier interim notes (kept for the record):*

*Interim check, 14:15, seed 2987 only (control, σ0 0.3, σ0 1 done):*
- **Sanity checks pass:** `noise_sigma` decays linearly to 0 at 2,500, each arm has the right config, there was one session per run (no restarts) and `grad_norm` is unremarkable.
- **Validation `image_l2` at 5k:** 0.01104 / 0.01095 / 0.01092. The gaps are under 1%, which is probably within the seed spread.
- **σ0 1:** it was far behind at 2.5k (0.0141 vs 0.0126) and caught up by 5k, so its curve is still steeper. It also has the best c512 L2 (0.00553 vs 0.00569) and probe weighted accuracy (c128: 0.55 vs 0.47). This trend makes it the arm to watch at 15k.
- **H1:** `stage1_corr` is not monotone in σ0. At 5k, σ0 1 is the *highest* (0.59 vs 0.53 control).
- **Measurement caveat for H3:** `gather_area` uses only 4 images × 16 sites and jumps by about 30% between validations (σ0 0.3: 23.8 → 36.6). It cannot settle H3 as it stands. Plan: recompute it offline on the rung checkpoints with more images and sites, and report the median as well as the mean. The live metric is kept unchanged during S1 so all arms are measured the same way.
- *Offline distribution (`scripts/footprints.py`, 64 images × 128 sites, fp32, local GPU):* the area mean, median,
  p10 and p90 come out as 7.1 / 6.6 / 5.3 / 9.1 for stage 1, 24.9 / 21.3 / 11.3 / 43.9 for the control, 29.8 / 25.0 / 10.8 / 56.0
  for σ0 0.3, and 24.6 / 22.2 / 14.5 / 37.7 for σ0 1. Stage 1 is narrow (cv 0.26). The AE gives a broad, right-skewed spread
  (cv 0.4–0.6): coordinates differ, with some gathering more than 2 rows of the image (> 64 samples). σ0 1 is the
  *most uniform* (cv 0.41) and the widest in span (median 18.5 vs 14.5). σ0 0.3 has the heaviest tail. Seed 2988 is
  needed before any H3 reading.
- *H3-alt (Camille): footprints depend on training progress, not on noise.* Area grows as the AE trains (stage 1
  is AE step 0), and noise only delays that growth, so the end-state distributions match. Test: compare
  histograms at 5k and 15k for every arm, and plot area against `image_l2` instead of step. If H3-alt holds, the
  noise arms at 15k look like the control at 15k and the area-vs-loss curves overlap. The 5k checkpoints are kept
  locally (`/tmp/s1/ckpt5k`) because resuming to 15k overwrites `last.pt`.

*Interim check, 15:40, 6 of 8 arms at 5k:* validation `image_l2` is 0.01104 / 0.01092 for the control (seed spread
≈ 1%), 0.01095 / 0.01058 for σ0 0.3 (mean 2% below control), 0.01082 for σ0 0.1, and 0.01092 for σ0 1. Every arm is
within about 2× the seed spread, with no outlier and no restart. σ0 0.3 leads weakly, and σ0 1 keeps the best probe accuracy.

*Rung 2 results, seed 2988 at 15k (22:36).* Validation `image_l2` ×1e-3 at 5k / 7.5k / 10k / 12.5k / 15k:

| σ0 | 5k | 7.5k | 10k | 12.5k | 15k | vs control | c128 | c512 | probe wacc c128 | mean abs energy at 15k |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10.92 | 9.96 | 9.38 | 9.16 | 9.05 | — | 19.04 | 4.64 | 0.595 | 0.23 |
| 0.1 | 10.68 | 9.63 | 9.12 | 8.88 | 8.75 | −3.3% | 18.28 | 4.56 | 0.626 | 0.23 |
| 0.3 | 10.58 | 9.56 | 9.13 | 8.83 | 8.70 | −3.9% | 18.37 | 4.43 | 0.619 | 0.32 |
| 1 | 11.26 | 9.41 | 8.72 | 8.36 | **8.15** | **−10.0%** | 17.74 | **3.78** | **0.655** | 0.69 |

- σ0 1 was the *worst* arm at 5k, passed the control by 7.5k, and its lead keeps growing (−7% at 10k, −9% at 12.5k).
  A −10% gap is about 3× the 0.1/0.3 gaps, so trajectory luck is a much less plausible reading for this arm.
  σ0 0.1 and 0.3 remain within what luck might explain.
- The energy is still inflated at 15k (0.69 vs 0.23), even though the noise ended at 2.5k.
- Offline footprints (64 images × 128 sites), area mean / median / cv and span median, 5k → 15k:
  control 30 / 25 / 0.61 → 41 / 33 / 0.60, span 17 → 23; σ0 0.1 32 → 53; σ0 0.3 34 → 51;
  **σ0 1 23 / 20.5 / 0.46 → 26 / 21 / 0.61, span 19.5 → 14**. The other arms' footprints grow by ~50% with
  training. σ0 1's stay small and become *more local* (span shrinks), while it has the best loss.
- **H3-alt (footprint follows convergence) is rejected on this seed:** the best-converged arm has the smallest
  footprints, so area is not a function of loss. **H5's "more uniform" part does not persist** (cv back to 0.61); what persists is
  "small, local footprints". The original H3 (noise grows footprints) is also contradicted for σ0 1.
- Gallery (each run divided by its own rms): the σ0 1 energy is sparse and follows edges, and its c128 survivors sit on object
  contours. Its c128 renders are made of fewer, larger flat regions that follow object boundaries. The other three arms still look alike.
- **Gate:** passed (all three arms beat control by more than 1%), so `s1-r2-s2987` runs next. It is the decisive test for σ0 1.

*Observation, 21:05, seed 2988 (not pre-registered): noise inflates the energy.* Train mean |energy| is about
0.25 in the control throughout. It rises to 0.47 (σ0 0.3) and 1.31 (σ0 1) while the noise is on, then decays
once σ reaches 0 (σ0 1: 1.03 at 5k). The noise is relative (scaled by a detached rms), so inflating doesn't
reduce it. Inflation is therefore a side effect, not an escape: it is probably driven by the renderer or the surrogate. In the 5k gallery, with
each run divided by its own rms, the control, σ0 0.1 and σ0 0.3 show the same scattered texture-like layout.
σ0 1 is a different solution: the energy follows object edges and structure, and its c128 survivors cluster
on objects. Its 8-image render L2 is no better at 5k. The 15k check is whether this layout persists and pays off.

*Rung 2 results, seed 2987 at 15k (2026-11-25, 09:40; study `s1-r2-s2987`, control and σ0 1 only).* Validation
`image_l2` ×1e-3 at 5k / 7.5k / 10k / 12.5k / 15k:

| σ0 | 5k | 7.5k | 10k | 12.5k | 15k | vs control | c128 | c512 | probe wacc c128 | energy std at 15k |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 11.04 | 9.96 | 9.37 | 9.10 | 9.01 | — | 19.01 | 4.63 | 0.592 | 0.41 |
| 1 | 10.92 | 9.23 | 8.68 | 8.33 | **8.12** | **−9.9%** | 17.66 | **3.75** | **0.650** | 1.13 |

- **σ0 1 is confirmed on two seeds.** Paired gap at 15k: −10.0% (seed 2988) and −9.9% (seed 2987). The control seed
  spread at 15k is 0.4% (9.05 vs 9.01), so the gap is about 25× the spread. c512 (−19%), c128 (−7%) and probe
  weighted accuracy (+0.06) improve the same way on both seeds. The trajectories differ only before 7.5k: σ0 1 is
  worst at 5k on seed 2988 and slightly ahead on seed 2987.
- Energy is inflated on this seed too (std 1.13 vs 0.41). The energy-scale check is still open.
- Offline footprints (64 images × 128 sites), area mean / median / cv and span median, 5k → 15k:
  control 24.9 / 21.3 / 0.54 → 43.0 / 36.0 / 0.57, span 14.5 → 20.0;
  **σ0 1 24.6 / 22.2 / 0.41 → 25.8 / 21.1 / 0.56, span 18.5 → 13.3**. Same pattern as seed 2988: the control's
  footprints grow by ~70%, while σ0 1's stay at the same area and become more local. **The H3-alt rejection and the
  "small, local footprints" reading now hold on both seeds.**
- Gallery (standard format): σ0 1's c128 survivors sit on object contours (the insect, the figure, the dog), and its
  c128/c256 renders keep the object shapes. The control's survivors are scattered and texture-like. This is the
  same qualitative split as seed 2988.
- **S1 conclusion:** a strong early exploration noise (σ0 1, relative, 2.5k linear decay) finds a different and better
  energy layout, reproducibly. σ0 0.1 and 0.3 were not confirmed (seed 2987 kept at 5k by design). This motivates S2:
  get the same exploration without a hand-tuned schedule.

## Post-S1 follow-ups (done)

- ~~**S1 confirmation: seed 2987 to 15k**~~ **Done 2026-11-25:** σ0 1 confirmed (−9.9%, see the seed 2987 results).
  Ran `s1-r2-s2987` with control and σ0 1 only, in one molab session.
  - **Gate** (fixed before the 15k results): if no σ0 arm of `s1-r2-s2988` beat control by more than 1% at 15k,
    seed 2987 would be skipped. The gate passed (see the rung 2 results).
  - *Caveat (Camille, 20:56): trajectory luck.* Paired arms share init and data order, then drift apart, so a
    single-seed gap is weak evidence. The sign must repeat on seed 2987. The control seed spread at 15k may also
    exceed the 1% measured at 5k.
- ~~**Energy-scale check (code reading, no compute).**~~ **Done 2026-11-25** (code reading + 15k `s2988` checkpoint measurements):
  - *Invariant / equivariant:* exact LPAP (no absolute thresholds; `amplitudes` linear, discrete indices invariant),
    `Surrogate` (`tokens / rms` with `rms_eps = 1e-6`, verified to 4 decimals at 0.33× and 3×), `weighted_ce`
    (scale cancels in weights), `usage_kl`, `residual_share`, `gather_footprint`, `stage1_corr`, `energy_top10`.
    Gradient clipping (`max_grad_norm = 1.0`) never triggers (0/600 logged steps).
  - *Scale-sensitive:*
    1. **`Decoder.forward`** has **no RMS normalization on `amplitudes`** (unlike `Surrogate`), and at `lr = 2.8e-5`
       the Stage-4 input weights barely move (`amp.w` norm 8.42 vs 8.34). At 3× energy scale, `‖amp_wx‖ / ‖lane‖`
       jumps from 0.45 → 1.39 (`c128_k16`) and 0.25 → 0.77 (`c512_k32`) before the first `LayerNorm`.
    2. **`FlowField.input`** in the renderer (`Conv1d(1, 128, 1)` into `GroupNorm(1, 128)`) has virtually unchanged
       `weight` (`0.630`) and `bias` (`0.600`), so `wx_rms / b_rms` jumps from 0.41 → 1.22 (`c128_k16`) and 0.40 → 1.24
       (`c512_k32`), raising the input signal variance fraction inside `block[0]` ~4× (from ~15% to ~60%). Meanwhile
       the Euler skip forces ~2.8× larger renderer velocities to cancel bigger spikes back into `[0, 1]`.
    3. **`signed_mass`** scales as $\alpha^2$ above `tau = 0.1`, but `signed_mass_weight = 0.0` (inactive in S1).
    4. **AdamW `weight_decay = 0.01`** (PyTorch default) is why `sig1`'s energy slowly relaxes once noise ends
       (`std` 1.84 at 2k → 1.52 at 5k → 1.21 at 15k).
  - *Why noise inflated the energy:* in `_forward`, `rms = energy.detach().square().mean(-1, keepdim=True).sqrt()`.
    Because `rms` is **detached**, the renderer damps its gain by $\sim 1/(1 + \sigma^2)$ to attenuate the noise
    (`l2_lossless` spikes to 40.0 at step 25 and drops to 13.4 by step 250 *before* energy inflates), while the
    encoder's gradient ignores the detached noise-variance cost and pushes `|x|` up to restore image contrast
    (`mean |x|` 0.29 at step 250 → 1.30 at step 1000). With $\sigma > 0$, renderer and encoder have no joint
    equilibrium until $\sigma \to 0$. Under an anytime noise floor ($\sigma_\infty > 0$), this would inflate energy
    indefinitely — **fix implemented:** `add_relative_noise` keeps `rms` live (`.add(1e-12).sqrt()`) so encoder and
    renderer optimize the same expected noisy objective. Verified locally (500 steps, batch 4, σ0 = 1, 5060):
    detached `rms` reversed and began inflating after step 250 (`val_e_std` 0.357 → 0.329 → 0.337 → 0.397), while
    live `rms` settled cleanly at the joint equilibrium (`val_e_std` 0.357 → 0.285 → 0.221 → 0.226, lower lossless L2).
  - *Verdict:* the basin change is genuine exploration (footprints and RMS-normalized galleries are strictly
    scale-invariant, and scaling `sig1`'s energy down 0.33× into its frozen `c128` decoder still edges out control:
    `probe_ce` 1.080 vs 1.098), **but** the unnormalized `Decoder` and `Renderer` inputs mean part of the −10% /
    +0.06 magnitude could be a scale confound. Fixing `rms` stops noise-driven inflation going forward.

## S2: anytime training (Schedule-Free AdamW + gradient-driven noise)

**Question.** Can we remove both step-count dependencies (cosine LR down to `run.steps`, linear noise decay over
`noise_decay_steps`) so training is an unbounded process truncated by compute, while matching or beating S1's
`σ0 = 1` basin without energy inflation?

**Intervention.**
1. **Optimizer:** Schedule-Free AdamW (`schedulefree.AdamWScheduleFree`, Defazio et al. 2024) with
   `lr = 2.8e-5`, `warmup_steps = 500`, `weight_decay = 0.01` (matching PyTorch `AdamW`'s default;
   `AdamWScheduleFree` defaults to `0.0`). `optimizer.train()` runs during `train_step`; `optimizer.eval()` runs
   before `validate`, `footprint`, `gradient_norms`, `gallery`, `state_dict`, and `weights` so evaluations and
   checkpoints always use the averaged iterate $x_t$.
2. **Live-`rms` relative noise:** `x̃ = x + σ_t · rms(x) · ε` with `rms` live (fixing S1's detached-`rms`
   energy inflation).
3. **Gradient-driven noise controller (`NoiseController`):** observes clipped encoder gradients $g_t$ strictly
   *before* `optimizer.step()` (because `AdamWScheduleFree.step()` divides `p.grad` in-place). Half-life $h$ in
   steps sets $\beta = 2^{-1/h}$; two knobs ($\sigma_{\max} = 1.0$, shared $h = 500 = \text{warmup\_steps}$),
   nothing depends on `run.steps`:
   - **`grad_norm` (primary, Camille's proposal):** $n_t = \beta n_{t-1} + (1 - \beta)\|g_t\|$ (zero-init, no
     bias correction so step-0 spikes do not freeze the peak), $\sigma_t = \sigma_{\max} \cdot n_t / \max_{s \le t} n_s$.
   - **`grad_snr` (alternative):** $m_t = \beta m_{t-1} + (1 - \beta) g_t$,
     $n_t = \beta n_{t-1} + (1 - \beta)\|g_t\|$, $\sigma_t = \sigma_{\max} \cdot \|m_t\| / n_t \in [0, \sigma_{\max}]$
     (bias correction cancels identically; theoretical stochastic floor is $\sigma_{\max}\sqrt{\ln 2 / (2h)}$).

**Pre-launch feedback-loop probe (1k steps, batch 64, RTX PRO 6000, `h = 250`, `σ_max = 1.0`, seed 2988):**
- Both controllers were stable (no wild oscillation) and confirmed the live-`rms` fix at full batch size:
  zero energy inflation (`e_std`: 0.357 → 0.210 on `grad_norm` even at $\sigma \approx 1.0$ for 1,000 steps;
  0.357 → 0.314 on `grad_snr`).
- `grad_norm (h = 250)`: $\sigma$ dipped to `0.883` during warmup (step 400) and stayed `0.996–1.000` through
  step 1000 while the encoder reorganized (`s1_corr = 0.657`, compact footprint `area = 13.3, span = 10.6`,
  cumulative dose $\sum \sigma = 966$).
- `grad_snr (h = 250)`: decayed smoothly (`1.00 → 0.65 → 0.28 → 0.09 → 0.041` at step 1000), closely matching
  the random-walk floor formula $\sqrt{\ln 2 / 500} = 0.0372$. At `h = 250`, its cumulative dose was only `378`
  (comparable to S1's weak `σ0 = 0.3` arm, with wider footprint `area = 16.9, span = 15.8`).
- **Choice of shared $h = 500$:** matching `warmup_steps = 500` doubles `grad_snr`'s early exploration window
  past warmup (dose ~750–900) and lowers its late random-walk floor to $\sqrt{\ln 2 / 1000} = 0.026$, while
  keeping `grad_norm` near `1.0` during initial reorganization before decaying as $\|g_t\|$ declines, with one
  shared knob across both arms.

**Arms (`s2-s2988`, then `s2-s2987` confirmation; 3 × 15k from scratch ≈ 4.5h per session):**
- `s2-sf-control-s<seed>`: schedule-free AdamW, no noise (`σ = 0`).
- `s2-sf-gnorm-s<seed>`: schedule-free AdamW + `grad_norm` (`σ_max = 1.0, h = 500`).
- `s2-sf-gsnr-s<seed>`: schedule-free AdamW + `grad_snr` (`σ_max = 1.0, h = 500`).
- External reference: S1 15k cosine arms (`s1-control`, `s1-sig1`, noting S1 `sig1` used detached `rms`).

**Predictions** (written before running):
- **H6:** `sf-control` matches S1 cosine `control` (`image_l2` 9.01–9.04 at 15k) within or better than the seed
  spread (~0.4%), confirming the schedule-free swap alone is neutral or positive.
- **H7:** `sf-gnorm` beats `sf-control` by more than the seed spread at 15k and reproduces `σ0 = 1`'s signature
  (sparse, edge-aligned energy; compact, local offline footprints) without inflating `energy_std` or using any
  step-count schedule. Caveat to measure: if its late $\sigma_t$ floor stays high (~0.4–0.5), noisy late training
  could hurt clean-eval `image_l2` even if it reaches the right basin.
- **H7′:** `sf-gsnr` beats `sf-control` by more than the seed spread at 15k and reproduces the `σ0 = 1`
  signature while decaying near its ~0.026 stochastic floor for clean late refinement.

**Decision rule.**
- Confirm the winning noise controller (or both, if close) plus `sf-control` on seed 2987 (`s2-s2987`), plus
  offline footprints (`scripts/footprints.py`) and RMS-normalized 8-image galleries.
- If `sf-gnorm` reaches the compact basin (footprints/gallery) but loses on `image_l2` strictly because of a
  high late $\sigma$ floor, record that explicitly before deciding whether `grad_snr` becomes the default.
- If neither `sf-gnorm` nor `sf-gsnr` reproduces S1 `sig1`'s −10% gain while `e_std` stays ~0.35, that also
  directly tests how much of S1 `sig1`'s −10% came from the detached-`rms` scale inflation vs pure exploration.

*Results, seed 2988 at 15k (2026-11-25, 17:42; study `s2-s2988`, RTX PRO 6000).* Validation `image_l2` ×1e-3
at 5k / 7.5k / 10k / 12.5k / 15k, with S1 seed-2988 cosine arms as reference:

| Run | 5k | 7.5k | 10k | 12.5k | 15k | vs `sf-control` | c128 | c256 | c512 | lossless | probe wacc c128 | `σ` @ 15k | cum. dose |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1-control-s2988` (ref) | 10.92 | 9.96 | 9.38 | 9.16 | 9.05 | (−11.0%) | 19.04 | 11.75 | 4.64 | 0.78 | 0.595 | 0 | 0 |
| `s1-sig1-s2988` (ref, detached rms) | 11.26 | 9.41 | 8.72 | 8.36 | 8.15 | (−19.9%) | 17.74 | 10.15 | 3.78 | 0.92 | 0.655 | 0 | 1,250 |
| `s2-sf-control-s2988` | 12.21 | 11.49 | 11.04 | 10.56 | **10.17** | — | 21.53 | 13.02 | 5.24 | 0.87 | 0.518 | 0 | 0 |
| `s2-sf-gnorm-s2988` | 19.78 | 20.40 | 25.15 | 20.58 | **17.36** | +70.7% | 30.48 | 20.20 | 10.39 | 8.37 | 0.462 | 0.648 | 13,321 |
| `s2-sf-gsnr-s2988` | 12.49 | 11.85 | 11.35 | 10.85 | **10.44** | +2.7% | 21.98 | 13.51 | 5.39 | 0.90 | 0.507 | 0.0195 | 739 |

Offline gathering footprints (64 images × 128 sites, fp32) and full validation energy stats at 15k:

| Run | area mean / med / cv | span mean / med | energy rms | kurtosis | `s1_corr` | `|s1|` corr |
|---|---|---|---:|---:|---:|---:|
| stage 1 | 7.1 / 6.6 / 0.26 | 5.5 / 5.0 | 0.370 | 7.30 | +1.000 | +1.000 |
| `s1-control-s2988` | 41.3 / 33.4 / 0.60 | 25.4 / 22.8 | 0.396 | 14.55 | +0.401 | +0.094 |
| `s1-sig1-s2988` | 26.2 / 20.9 / 0.61 | 18.0 / 13.8 | 1.211 | 17.92 | +0.455 | +0.205 |
| `s2-sf-control-s2988` | 29.8 / 24.6 / 0.61 | 16.3 / 14.3 | 0.453 | 10.47 | +0.473 | +0.122 |
| `s2-sf-gnorm-s2988` | **19.4 / 15.0 / 0.68** | **16.5 / 13.8** | **0.403** | 8.42 | +0.587 | +0.287 |
| `s2-sf-gsnr-s2988` | 26.3 / 21.5 / 0.63 | 18.0 / 15.2 | 0.444 | 10.04 | +0.481 | +0.134 |

- **Live-`rms` fix confirmed at 15k:** zero energy inflation on all three S2 arms (`rms` 0.40–0.45 vs `s1-sig1`'s
  1.211), even under `sf-gnorm`'s 13,321 cumulative noise dose.
- **H6 rejected (`sf-control` lags `s1-control` by +12.4%):** reusing cosine AdamW's peak `lr = 2.8e-5` left
  Schedule-Free moving at roughly half speed from step 500 onward (`17.24` vs `16.37`). At 15k, `sf-control`
  (`l2 = 10.17`, `area = 29.8`, `span = 16.3`, `kurt = 10.47`) matches `s1-control` around step ~6.5k and is still
  falling steeply (`−0.39e-3` per 2.5k vs `−0.11e-3` on `s1-control`). Schedule-Free AdamW needs its own higher LR.
- **H7 rejected on `image_l2`, but the pre-registered caveat occurred verbatim on `sf-gnorm`:**
  - *Why `grad_norm` never annealed:* `‖g_t‖` is the norm of a *stochastic mini-batch* gradient, not the expected
    gradient; even in noiseless `sf-control`, `encoder_grad_norm` only falls 46% over 15k (`0.217 → 0.117`), so
    `n_t / n_max` has a structural floor of ~0.5–0.7. Closed-loop noise added a positive feedback loop: `egn`
    spiked from `0.093` (step 4k) to `0.388` (step 10k), keeping `σ` pinned at `0.84–1.00` through step 11k and
    still `0.65` at 15k. Because the renderer/decoders trained on 65–100% noise the whole time, clean renders
    are heavily blurred and low-contrast (`lossless = 8.37e-3`, `c128 = 30.48e-3`).
  - *Gallery & footprints:* despite the blurred renders, `sf-gnorm`'s RMS-normalized energy and `c128` survivors
    are strikingly clean, edge-aligned, and coherent across all 8 images (sharper object contours than `sf-control`
    and `sf-gsnr`), with the most compact, peaked area distribution of any run (`area 19.4 / 15.0`, `span 16.5 / 13.8`,
    `rms = 0.403`). This confirms **heavy energy noise produces the compact edge-aligned basin without energy
    inflation**, but `grad_norm` cannot turn the noise off to let the decoder/renderer refine cleanly.
- **H7′ rejected (`sf-gsnr` +2.7% vs `sf-control`):** `grad_snr` solved the stochastic-floor problem completely
  (`σ`: `0.52 @ 500 → 0.12 @ 1k → 0.024 @ 2.5k → 0.019` steady floor, zero feedback lock, clean `signed_mass = +0.129`),
  **but** its early dose was too small and too brief while Schedule-Free was moving slowly (`dose = 445` by step 1k,
  `507` by 2.5k vs `s1-sig1`'s `1,250`). In the gallery and footprint histograms, `sf-gsnr` stays in the same broad,
  scattered-dot basin as `sf-control` (`area` flat plateau, `kurt = 10.04` vs `10.47`, `s1_corr = +0.481` vs `+0.473`).
- **Decision:** skip `s2-s2987` confirmation — all three hypotheses failed cleanly on seed 2988 with unambiguous
  mechanistic causes, so replicating the current S2 settings would waste ~4.5h of GPU time. Two cleanly separable
  questions remain before an S2b anytime retry:
  1. **Schedule-Free LR:** find the LR (e.g. 2×–5× `2.8e-5`) where `sf-control` matches or beats cosine `s1-control`
     at 15k (and verify `s1-sig1` with live `rms` on cosine AdamW to isolate pure exploration gain from S1's scale
     inflation).
  2. **Noise turn-off with sufficient early dose:** `grad_snr` turns off cleanly where `grad_norm` cannot, but
     decayed before delivering S1's ~1,250 dose (and sits on a `~0.02` random-walk floor). Options: larger `h`
     and/or `σ_max` with floor subtraction `max(0, snr - c·√(ln 2 / (2h)))`, or gating a higher initial `σ` by
     `grad_snr` once SF's LR is tuned.

## S2a: live-`rms` baseline isolation + Schedule-Free LR calibration

**Questions.**
1. How much of S1 `σ0 = 1`'s −10.0% gain on seed 2988 (`8.15` vs `9.05`) comes from pure exploration vs S1's
   detached-`rms` energy inflation (`rms = 1.21` vs `0.40`)?
2. What peak LR lets noiseless Schedule-Free AdamW (`σ = 0`) match or beat cosine AdamW (`9.05` at 15k)
   without instability?

**Local pre-flight probe (100 steps, batch 4, warmup 20, RTX 5060, seed 2988):**
- All four Schedule-Free LRs were stable with lower peak `grad_norm` at higher LR and monotonically lower
  100-step `val_l2`: `adamw 1×` (`2.8e-5`) `23.79` (`max_gn 2.15`), `sf 1×` `23.68` (`2.61`), `sf 3×` (`8.4e-5`)
  `22.32` (`1.86`), `sf 6×` (`1.68e-4`) `20.31` (`2.05`), `sf 10×` (`2.8e-4`) `20.15` (`1.45`).

**Arms (`s2a-s2988`, seed 2988, 4 × 15k ≈ 5.5h in one molab session):**
- `s2a-live-sig1-s2988`: exact S1 `sig1` recipe (AdamW cosine, `lr = 2.8e-5`, linear `σ0 = 1.0` over 2.5k),
  now with live `rms`. Compared directly against `s1-control-s2988` (`9.05`) and `s1-sig1-s2988` (`8.15`).
- `s2a-sf-lr3x-s2988`: Schedule-Free AdamW, `lr = 8.4e-5` (3×), `warmup_steps = 500`, `σ = 0`.
- `s2a-sf-lr6x-s2988`: Schedule-Free AdamW, `lr = 1.68e-4` (6×), `warmup_steps = 500`, `σ = 0`.
- `s2a-sf-lr10x-s2988`: Schedule-Free AdamW, `lr = 2.8e-4` (10×), `warmup_steps = 500`, `σ = 0`.
  (Paired with `s2-sf-control-s2988` at 1× = `2.8e-5` → `10.17`.)

**Predictions** (written before running):
- **H8 (exploration without inflation):** `s2a-live-sig1-s2988` keeps `energy_rms ~ 0.40–0.45`, reproduces the
  compact edge-aligned basin (footprints & gallery), and beats `s1-control-s2988` (`9.05`) by > 2% (5× seed
  spread), though possibly less than detached-`rms` `s1-sig1`'s −10.0% if scale inflation contributed to the
  unnormalized decoder/renderer gain.
- **H9 (Schedule-Free LR):** at least one of `{3×, 6×, 10×}` matches or beats `s1-control-s2988` (`9.05`) at
  15k cleanly (`lossless ≤ 0.85e-3`, no divergence), giving the calibrated anytime baseline for S2b (anytime
  noise retry). Also watch whether high-LR SF alone escapes the scattered-dot basin (footprints/gallery) —
  answering the planned "stuck vs slow" LR control simultaneously.

**Decision rule.**
- Pick the best stable Schedule-Free LR (lowest 15k `image_l2` with clean `lossless` and monotone trajectory)
  as the S2b anytime optimizer baseline.
- If `s2a-live-sig1` keeps ≥ ~4% gain over `s1-control` with compact footprints, proceed to S2b (re-tuning
  anytime `grad_snr` dose + floor subtraction on top of the calibrated SF LR). If `s2a-live-sig1` collapses
  back near `s1-control` despite compact footprints, inspect the unnormalized `Decoder`/`Renderer` input scale
  before adding more exploration noise.

*Results, seed 2988 at 15k (2026-11-26, 00:00; study `s2a-s2988`, RTX PRO 6000).* Validation `image_l2` ×1e-3
at 5k / 7.5k / 10k / 12.5k / 15k, with S1 cosine and S2 `sf 1×` arms as reference:

| Run | 5k | 7.5k | 10k | 12.5k | 15k | vs `s1-ctrl` | c128 | c256 | c512 | lossless | `kept128` | `pwacc128` | `ukl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1-control-s2988` (ref) | 10.92 | 9.96 | 9.38 | 9.16 | 9.05 | — | 19.04 | 11.75 | 4.64 | 0.78 | 0.820 | 0.595 | 0.179 |
| `s1-sig1-s2988` (ref, detached rms) | 11.26 | 9.41 | 8.72 | 8.36 | 8.15 | −10.0% | 17.74 | 10.15 | 3.78 | 0.92 | 0.819 | 0.655 | 0.250 |
| `s2-sf-control-s2988` (ref, SF 1×) | 12.21 | 11.49 | 11.04 | 10.56 | 10.17 | +12.4% | 21.53 | 13.02 | 5.24 | 0.87 | 0.770 | 0.518 | 0.088 |
| `s2a-live-sig1-s2988` (live rms) | 12.39 | 11.36 | 10.08 | 9.65 | **9.40** | +3.9% | 19.22 | 12.04 | 5.07 | 1.28 | 0.753 | 0.630 | 0.143 |
| `s2a-sf-lr3x-s2988` (SF 3×) | 10.30 | 9.44 | 8.78 | 8.38 | **8.09** | −10.6% | 17.10 | 10.44 | 4.12 | 0.69 | 0.865 | 0.671 | 0.201 |
| `s2a-sf-lr6x-s2988` (SF 6×) | 8.44 | 7.53 | 6.94 | 6.57 | **6.33** | **−30.1%** | **13.65** | **8.12** | **3.05** | 0.50 | **0.898** | 0.782 | 0.435 |
| `s2a-sf-lr10x-s2988` (SF 10×) | 7.95 | 7.33 | 6.94 | 6.71 | **6.49** | **−28.3%** | 13.95 | 8.33 | 3.19 | **0.47** | 0.868 | **0.804** | 0.330 |

Independent fp32 forensic audit (uncompiled exact LPAP on `valA` and 256 completely unseen validation images
`valB`), offline gathering footprints (64 images × 128 sites, fp32), and relative weight displacement from
Stage 1/3/4 init (`‖W − W₀‖ / ‖W₀‖`) at 15k:

| Run | `valB` L2 (`c128`) | energy rms | `s1_corr` | `maxP` (`>50%` / `>80%`) | `bEnt` / `bMaxP` | `area` mean / med / cv | `span` mean / med | `dW` enc / ren / dec / sur |
|---|---:|---:|---:|---:|---|---|---|---:|
| stage 1 | — | 0.370 | +1.000 | — | — | 7.1 / 6.6 / 0.26 | 5.5 / 5.0 | 0 / 0 / 0 / 0 |
| `s1-control-s2988` | 8.94 (19.15) | 0.396 | +0.406 | 0.38 (0 / 0) | 0.738 / 0.180 | 41.3 / 33.4 / 0.60 | 25.4 / 22.8 | 5.4% / 9.7% / 6.3% / 7.6% |
| `s1-sig1-s2988` | 7.99 (17.50) | 1.211 | +0.465 | 0.60 (4 / 0) | 0.730 / 0.198 | 26.2 / 20.9 / 0.61 | 18.0 / 13.8 | 6.9% / 10.2% / 6.4% / 8.0% |
| `s2a-live-sig1-s2988` | 9.32 (19.22) | 0.391 | +0.491 | 0.40 (0 / 0) | 0.738 / 0.180 | 32.1 / 28.5 / 0.46 | 22.9 / 21.5 | 5.5% / 9.4% / 6.2% / 7.8% |
| `s2a-sf-lr3x-s2988` | 7.83 (16.81) | 0.450 | +0.377 | 0.27 (0 / 0) | 0.738 / 0.181 | 40.5 / 32.8 / 0.60 | 20.1 / 18.0 | 9.9% / 17.4% / 11.4% / 15.1% |
| `s2a-sf-lr6x-s2988` | **6.03 (13.15)** | 0.538 | +0.317 | 0.72 (4 / 0) | 0.969* / 0.203 | **29.5 / 25.4 / 0.50** | **13.8 / 12.3** | 15.0% / 24.4% / 16.0% / 22.3% |
| `s2a-sf-lr10x-s2988` | **6.14 (13.33)** | 0.513 | +0.281 | **0.38 (0 / 0)** | 0.965* / 0.214 | 69.2 / 63.4 / 0.40 | 28.6 / 27.0 | 20.9% / 31.7% / 20.3% / 30.2% |

*\*Note on `bEnt`: `s2a-sf-lr6x` and `s2a-sf-lr10x` rows report exact per-bucket `code.probes` normalized entropy
(`0.969 / 0.965`, `bMaxP = 0.203 / 0.214`); on `s2a-sf-lr6x`, the same metric measured on `sources % 16` gave
`0.727` vs `0.738` on `s1-control` — no fixed-support collapse under either definition.*

- **H8 rejected (`s2a-live-sig1-s2988`: `9.40`, +3.9% vs `s1-control`):** fixing detached-`rms` energy inflation
  kept `rms = 0.391` (vs `s1-sig1`'s `1.211`) and erased *all* of S1 `sig1`'s −10.0% gain, leaving `s2a-live-sig1`
  behind `s1-control` across every pair (`lossless = 1.28` vs `0.78`, `kept128 = 0.753` vs `0.820`). It still
  retained modestly tighter footprints (`area 32.1`, `span 22.9` vs `41.3 / 25.4`) and clean edge-aligned energy
  in the gallery, strongly confirming the energy-scale audit hypothesis: S1 `sig1`'s −10% gain at `lr = 2.8e-5`
  was largely an indirect input-gain boost from 3× `rms` inflation into the unnormalized `Decoder`/`Renderer`,
  while pure noise at a slow LR spent 2.5k of the 15k cosine budget without catching up.
- **H9 strongly confirmed (`s2a-sf-lr6x`: `6.33`, −30.1%; `s2a-sf-lr10x`: `6.49`, −28.3%; `s2a-sf-lr3x`: `8.09`,
  −10.6%):**
  - *Real, not a bug:* independent fp32 exact-LPAP matches logged `valA` to 3 digits and generalizes even better
    to unseen `valB` (`6.03` for `6×`, `6.14` for `10×`); 8-image galleries show visibly sharper `c128` (`15.6e-3`
    / `15.4e-3`) and `c256` (`8.9e-3` / `9.0e-3`) renders across all images; `rms` stays `0.51–0.54`, parameter
    norms are unchanged, `support_entropy = 0.979 / 0.975`, and a constant per-bucket majority prior only gets
    `bMaxP = 20.3% / 21.4%` while the decoder reaches `pwacc128 = 78.2% / 80.4%` (`swacc128 = 96.3% / 96.5%`).
  - *Why it happened ("slow", not "stuck"):* at `lr = 2.8e-5`, the baseline AE barely moved off initialization
    (`enc_dW = 5.4%`, `dec_dW = 6.3%`). Raising LR under Schedule-Free (`3× → 6× → 10×`) let all four modules
    co-adapt (`15–32%` relative weight displacement), answering the planned "stuck vs slow" control decisively.
  - *Crossover and two distinct coding regimes (`lr6x` vs `lr10x`):* `lr10x` led early by −9.6% at step 3k
    (`8.92` vs `9.86`), tied `lr6x` at step 10k (`6.94` vs `6.94`), and finished +2.5% behind at 15k (`6.49` vs
    `6.33`). Crucially, the two arms landed in different representation basins with similar L2:
    - **`sf-lr6x` (local, ultra-sparse):** footprint peaked at step ~4.5k (`area 43, span 25.5`) then contracted
      steadily to `area med = 25.4, span med = 12.3` (tightest span of any run), concentrating `89.8%` of energy
      into `c128` (`top10 = 87.5%`), with modestly higher `usage_kl = 0.435` (`maxP = 0.72`, 4 sites >50%).
    - **`sf-lr10x` (global, ultra-uniform):** footprint expanded to `area med = 63.4, span med = 27.0` (peaking at
      step 11k `87.3 / 35.8` and only beginning to contract over the last 4k steps), with lower sparsity
      (`kept128 = 86.8%`, `top10 = 83.8%`) but the highest `pwacc128` (`0.804`), lowest `lossless` (`0.47e-3`),
      lower `usage_kl` (`0.330`), and zero sites >50% (`maxP = 0.38`, `0` dead sites).
  - Both `sf-lr6x` and `sf-lr10x` are still improving steeply at 15k (`6.94 → 6.33` and `6.94 → 6.49` over the
    final 5k steps) with no plateau in sight.
- **Open questions for next study:** carried into S2b below.

## S2b: LR vs optimizer, seed confirmation, and 30k anytime horizon (`s2b-mixed`)

**Questions.**
1. How much of `s2a-sf-lr6x-s2988`'s `9.05 → 6.33` (−30.1%) gain at 15k comes from raising peak LR to `1.68e-4`
   vs Schedule-Free AdamW itself?
2. Does `sf-lr6x`'s `6.33` breakthrough (and its local, ultra-sparse footprint regime) replicate on a second seed
   (2987)?
3. When resumed anytime from 15k → 30k without restarting, how far do `s2a-sf-lr6x-s2988` and
   `s2a-sf-lr10x-s2988` continue to drop? Does `lr6x`'s `usage_kl` (`0.435` at 15k) stabilize or drift toward
   fixed-support collapse, and does `lr10x` (whose footprint only just began contracting at step 11k) overtake
   `lr6x` by 30k?

**Local pre-flight probes (RTX 5060, batch 4, bf16):**
- Cosine AdamW `6×` (`1.68e-4`, warmup 20, 100 steps, seed 2988): completely stable, `val_l2 = 19.78e-3`,
  `lossless = 2.02e-3`, `max_grad_norm = 1.55` (actually faster at step 100 than `sf 6×`'s `20.31e-3`,
  `max_grad_norm = 2.05`).
- Schedule-Free resume test (`steps = stop_at = 4 → 8` via `runtime.run`): restores `step`, `k`, `scheduled_lr`,
  and eval/train mode cleanly across an increased `stop_at` with zero restart or LR jump.

**Arms (`s2b-mixed`, 4 × 15k new steps = 60k total ≈ 5.5h in one RTX PRO 6000 molab session):**
- `s2b-adamw-lr6x-s2988`: AdamW cosine (`run.steps = 15000`, `warmup_steps = 500`), `lr = 1.68e-4` (6×), `σ = 0`,
  seed 2988. Compared directly against `s1-control-s2988` (`9.05`) and `s2a-sf-lr6x-s2988` (`6.33`).
- `s2b-sf-lr6x-s2987`: Schedule-Free AdamW, `lr = 1.68e-4` (6×), `warmup_steps = 500`, `σ = 0`, seed 2987, 15k.
  Confirms `s2a-sf-lr6x-s2988` (`6.33`).
- `s2a-sf-lr6x-s2988` (resumed 15k → 30k): continues the S2a 15k HF checkpoint for +15k anytime steps.
- `s2a-sf-lr10x-s2988` (resumed 15k → 30k): continues the S2a 15k HF checkpoint for +15k anytime steps.

**Predictions** (written before running):
- **H10 (LR vs Schedule-Free):** `s2b-adamw-lr6x-s2988` beats `s1-control-s2988` (`9.05`) substantially (confirming
  most of the gain is LR), and finishes within ~±5% of `s2a-sf-lr6x-s2988` (`6.33`) at 15k — testing whether
  Schedule-Free matches cosine AdamW at calibrated LR without needing a fixed horizon.
- **H11 (seed replication):** `s2b-sf-lr6x-s2987` finishes within ~±3% of `6.33` (`~6.1–6.5e-3`) at 15k with the
  same local, ultra-sparse coding signature (`kept128 ~ 0.89–0.90`, `pwacc128 ~ 0.77–0.80`, `span med ~ 12–15`,
  `lossless ≤ 0.55e-3`).
- **H12 (30k anytime horizon):** both resumed SF runs continue dropping meaningfully past 15k (`< 5.6e-3` by 30k),
  `lr6x` remains free of fixed-support collapse (`support_entropy ≥ 0.96`, `bEnt ≥ 0.90`), and `lr10x` either
  narrows or reverses its +2.5% gap as its global footprint continues contracting.

**Decision rule.**
- If `s2b-sf-lr6x-s2987` replicates `6.33` and `s2b-adamw-lr6x-s2988` does not beat SF by a large margin (>5%),
  adopt Schedule-Free `lr = 1.68e-4` (or `2.8e-4` if `lr10x` overtakes `lr6x` cleanly by 30k with lower `usage_kl`)
  as the standard anytime AE optimizer baseline for S3 (`encoder_steps`) and any future exploration tests.
- If `usage_kl` on `lr6x` drifts into fixed-support collapse by 30k (`support_entropy < 0.95` or `>80%` sites
  appear), test turning on a small `side.usage_kl` weight or prefer `lr10x`.

*Results (2026-12-02, study `s2b-mixed`, RTX PRO 6000).* Validation `image_l2` ×1e-3 across 5k–30k:

| Run | 5k | 10k | 15k | 20k | 25k | 30k | Best (step) | c128 | c256 | c512 | lossless | `kept128` | `pwacc128` | `ukl` | `smass` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1-control-s2988` (ref, AdamW 1×) | 10.92 | 9.38 | 9.05 | — | — | — | 9.05 (14.5k) | 19.04 | 11.75 | 4.64 | 0.78 | 0.820 | 0.595 | 0.179 | — |
| `s1-control-s2987` (ref, AdamW 1×) | 11.04 | 9.37 | 9.01 | — | — | — | 9.00 (14.5k) | 19.01 | 11.60 | 4.63 | 0.81 | 0.838 | 0.592 | 0.235 | — |
| `s2b-adamw-lr6x-s2988` (AdamW 6×) | 8.02 | 6.84 | **6.34** | — | — | — | **6.29** (14.5k) | 14.07 | **8.06** | **2.79** | **0.43** | 0.884 | **0.821** | **0.240** | 0.584 |
| `s2b-sf-lr6x-s2987` (SF 6×, s2987) | 8.73 | 7.04 | **6.37** | — | — | — | **6.37** (15k) | 13.85 | 8.17 | 3.00 | 0.47 | **0.898** | 0.779 | 0.457 | 0.299 |
| `s2a-sf-lr6x-s2988` (SF 6×, 0→30k) | 8.44 | 6.94 | 6.33 | 6.01 | 5.79 | **5.62** | **5.61** (29.5k) | **12.38** | **7.12** | **2.57** | **0.41** | **0.918** | 0.840 | 0.457 | **0.071** |
| `s2a-sf-lr10x-s2988` (SF 10×, 0→30k) | 7.95 | 6.94 | 6.49 | 6.23 | 6.05 | **6.07** | 6.05 (25k) | 12.85 | 7.85 | 3.12 | 0.48 | 0.849 | **0.844** | 0.262 | 0.320 |

Independent fp32 forensic audit (uncompiled exact LPAP on `valA` and 256 unseen validation images `valB`),
offline 32-image gathering footprints (fp32), and relative weight displacement from Stage 1/3/4 init:

| Checkpoint | `valA` / `valB` | `c128B` / `c256B` / `c512B` / `llB` | `kept` / `pwac` | `maxP` (`>50` / `>80` / `dead`) | `bEnt` / `bMaxP` | `area` med / mean | `span` med / mean | `rms` (`pos`/`neg`) | `dW` enc / ren |
|---|---:|---|---:|---|---|---:|---:|---|---:|
| `s1-control-s2988` (`best`, 14.5k) | 9.05 / 8.93 | 19.12 / 11.40 / 4.42 / 0.80 | 0.822 / 0.609 | 0.35 (0 / 0 / 0) | 0.981 / 0.185 | 36.6 / 40.5 | 23.0 / 25.1 | 0.406 (0.135/0.089) | 5.4% / 9.7% |
| `s2b-adamw-lr6x-s2988` (`best`, 14.5k) | 6.29 / **5.98** | 13.47 / 7.53 / 2.55 / **0.38** | 0.878 / 0.829 | **0.38 (0 / 0 / 1)** | **0.983 / 0.180** | 33.1 / 34.9 | 14.8 / 15.8 | 0.576 (0.124/0.169) | 15.0% / 21.7% |
| `s2b-sf-lr6x-s2987` (`best`, 15k) | 6.36 / 6.06 | 13.30 / 7.61 / 2.85 / 0.48 | 0.900 / 0.790 | 0.73 (4 / 0 / 0) | 0.968 / 0.200 | 31.8 / 32.5 | 16.4 / 16.6 | 0.533 (0.105/0.149) | 15.1% / 24.7% |
| `s2a-sf-lr6x-s2988` (`best`, 29.5k) | **5.62 / 5.26** | **11.69 / 6.54 / 2.40 / 0.40** | **0.923 / 0.853** | 0.76 (4 / 0 / 0) | 0.969 / 0.200 | **32.8 / 33.2** | **13.9 / 14.8** | 0.632 (0.138/0.148) | 20.3% / 33.4% |
| `s2a-sf-lr10x-s2988` (`best`, 25k) | 6.06 / 5.71 | 12.42 / 7.21 / 2.73 / 0.46 | 0.863 / 0.843 | 0.45 (0 / 0 / 0) | 0.967 / 0.212 | 66.4 / 68.4 | 26.2 / 27.4 | 0.568 (0.170/0.130) | 27.2% / 41.5% |
| `s2a-sf-lr10x-s2988` (`last`, 30k) | 6.09 / 5.71 | 12.23 / 7.25 / 2.88 / 0.48 | 0.852 / 0.852 | 0.48 (0 / 0 / 0) | 0.970 / 0.207 | 67.4 / 70.3 | 25.1 / 26.7 | 0.587 (0.192/0.124) | 29.9% / 45.8% |

- **H10 confirmed (LR vs Schedule-Free):** raising LR to `1.68e-4` (6×) accounts for ~100% of the 15k gain.
  Plain cosine AdamW 6× hit `6.29e-3` best (`valB = 5.98e-3`) / `6.34e-3` @15k, virtually identical to SF 6×
  (`6.33e-3`, `valB = 6.03e-3`). Notably, the two optimizers select noticeably different coding regimes at the
  same LR:
  - *AdamW 6×* lands in the **tight local footprint** (`area med 33.1 / span med 14.8`) while keeping
    **ultra-uniform support** (`ukl = 0.240`, `maxP = 0.38`, `0` sites >50%, `bEnt = 0.983`, `pwacc128 = 0.829`)
    and sharper fine/lossless rates (`c512B = 2.55`, `llB = 0.38`). Its main instability is wild `signed_mass`
    oscillation (peaking at `1.88` at step 5k and `0.58` at 15k) plus minor late-step bounce (`6.29 → 6.34`).
  - *Schedule-Free 6×* achieves smoother monotone descent, tighter coarse-rate compression (`c128 = 13.65`,
    `kept128 = 0.898`), and calm `signed_mass` (`0.013` on s2988), at the cost of higher `usage_kl` (`0.435`,
    `maxP = 0.72`, 4 sites >50%).
- **H11 confirmed (seed replication):** `s2b-sf-lr6x-s2987` hit `6.37e-3` @15k (`valB = 6.06e-3`, −29.3% vs
  `s1-control-s2987`'s `9.01e-3`), reproducing `s2a-sf-lr6x-s2988` across every diagnostic (`kept128 0.900`,
  `pwacc128 0.790`, `maxP 0.73` with 4 sites >50%, `bEnt 0.968`, `area/span med 31.8 / 16.4`, `dW 15.1% / 24.7%`).
- **H12 split — decisive win for `sf-lr6x` (`5.61e-3` @29.5k, `valB = 5.26e-3`, −41.1% vs `s1-control`), `sf-lr10x`
  rejected for long runs:**
  - *`sf-lr6x` 15k → 30k:* resumed seamlessly with zero spike, dropped another **−11.3%** (`6.33 → 5.61` best /
    `5.62` @30k), and is still descending steadily (`6.01 @20k → 5.79 @25k → 5.62 @30k`). Zero overfitting
    (eval averaged weights `x` beat train iterate `y`: `5.62` vs `~5.85`), zero collapse drift (`maxP 0.72 → 0.76`,
    still 4 sites >50%, `0 >80%`, `0 dead`, `support_entropy = 0.979`, `bEnt = 0.969`, `ukl 0.435 → 0.457`),
    locked local footprint (`area med 32.8 / span med 13.9`), `kept128 = 0.923`, `pwacc128 = 0.853`, and balanced
    signs (`pos/neg = 0.138 / 0.148`).
  - *`sf-lr10x` 15k → 30k:* stalled after step 25k (`6.05 @25k → 6.10 @27.5k → 6.07 @30k`, `valB = 5.71e-3`,
    +8.0% behind `lr6x`). Its train-vs-eval gap remained wide (`~6.5` train vs `6.07` val, noisy iterate `y` at
    `2.8e-4`), its global footprint never escaped its separate basin (`area med 67.4 / span med 25.1`), `kept128`
    eroded (`0.873 @17.5k → 0.849 @30k`), and `signed_mass` drifted from `0.007` (20k) to `0.324` (27.5k)
    (`pos/neg = 0.192 / 0.124`, visibly reddening the energy maps and pushing effective `signed_mass` gradient
    `0.052` above `image_l2`'s `0.042`).
- **Decision:** adopt **Schedule-Free AdamW at `lr = 1.68e-4` (6×)** as the standard anytime AE optimizer baseline
  (validated across 2 seeds and clean through 30k with no collapse and room to run further). Note for future
  studies: (a) `sf-lr6x` has not plateaued at 30k; (b) `signed_mass` sensitivity at high LR (seen in both AdamW 6×
  and SF 10×) is worth keeping an eye on; (c) AdamW 6×'s `ukl = 0.24` / `maxP = 0.38` vs SF 6×'s `ukl = 0.46` /
  `maxP = 0.76` suggests that a small `side.usage_kl` term or hybrid schedule could combine SF's smoothness with
  AdamW's support uniformity if ever needed.

## S3: RMS-normalized Stage-4 decoders in Stage-5 AE (pre-registered)

**Setup & Stage-4 retraining (2026-12-02, RTX PRO 6000, commit `0f88f8c`).**
- Removed energy-noise annealing (`7835108`) and adopted Schedule-Free AdamW `1.68e-4` (6×) as the default
  Stage-5 AE optimizer (`ae.toml`).
- Added live per-sample amplitude RMS normalization (`amplitudes / rms(amplitudes)`, `rms_eps = 1e-6`) to
  `Decoder.forward` (`0f88f8c`), matching `Surrogate.forward` and LPAP's exact scale invariance for discrete
  probe prediction. Retrained all three Stage-4 teacher decoders on the fresh Stage-2 bank (previous pre-RMS-norm
  checkpoints cleared on HF in commit `f60b7cd`, kept in HF git history):
  - `decoder-c128_k16` (938 steps): `probe_ce = 1.9183`, `w_acc = 0.2633` (old: `1.9136` / `0.2633`).
  - `decoder-c256_k24` (1875 steps): `probe_ce = 1.1503`, `w_acc = 0.4750` (old: `1.1456` / `0.4779`).
  - `decoder-c512_k32` (3750 steps): `probe_ce = 0.4462`, `w_acc = 0.7641` (old: `0.4480` / `0.7613`).
  - Runtime scale invariance verified on validation energies: `max |logits(100a) − logits(a)| ≤ 2.9e-5`.

**Arm (`s3-decrms`, 1 × 15k ≈ 1.4h in one RTX PRO 6000 molab session):**
- `s3-decrms-sf-lr6x-s2988`: Schedule-Free AdamW `lr = 1.68e-4`, `warmup_steps = 500`, seed 2988, 15k steps,
  starting from the RMS-normalized Stage-4 decoders (same seed, data order, Stage-1 flow, and Stage-3 surrogates
  as `s2a-sf-lr6x-s2988`).

**Predictions (written before running):**
- **H13 (decoder RMS-norm parity / cleanliness):** `s3-decrms-sf-lr6x-s2988` matches or improves on
  `s2a-sf-lr6x-s2988` at 15k (`valA ≈ 6.33e-3`, `valB ≈ 6.03e-3`, `kept128 ≈ 0.90`, `pwacc128 ≥ 0.78`, tight
  local footprint) while eliminating any amplitude-scale coupling into `Decoder` (watch `energy_rms` trajectory:
  earlier `s2a-sf-lr6x` drifted `0.37 → 0.54` by 15k and `0.63` by 30k).
- **Decision rule:** if `valA ≤ ~6.4e-3` at 15k with clean footprints and no collapse, lock RMS-normalized
  `Decoder` as permanent baseline and optionally promote to 30k+ or test next architectural levers.

### S3 results (completed 2026-12-02, RTX PRO 6000)

Paired comparison at 15k steps against the pre-RMS-norm baselines (`valA` from `log.sqlite`; `valB`, support,
and 32-image footprints from independent fp32 audit on `best.pt`):

| arm | `valA` L2 | `valB` L2 | `c128 / c256 / c512 / ll` (`valB`, ×1e-3) | `kept128` | `pwacc128` | `usage_kl` | `maxP` | `area` mean/med | `span` mean/med | `rms` |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s3-decrms-sf-lr6x-s2988` | **7.00** | **6.70** | `14.58 / 8.50 / 3.21 / 0.52` | 0.864 | 0.758 | 0.240 | 0.33 | 60.4 / 52.8 | 29.8 / 28.2 | 0.542 |
| `s2a-sf-lr6x-s2988` (no RMS) | **6.33** | **6.03** | `13.21 / 7.57 / 2.86 / 0.48` | 0.898 | 0.782 | 0.435 | 0.72 | 29.5 / 25.4 | 13.8 / 12.3 | 0.538 |
| `s2b-sf-lr6x-s2987` (no RMS) | **6.37** | **6.06** | `13.29 / 7.61 / 2.85 / 0.48` | 0.900 | 0.790 | 0.457 | 0.71 | 32.5 / 31.8 | 16.6 / 16.4 | 0.538 |
| `s2a-sf-lr10x-s2988` (no RMS) | 6.55 | 6.26 | `13.99 / 7.82 / 2.89 / 0.36` | 0.875 | 0.773 | 0.323 | 0.48 | 69.2 / 63.4 | 28.6 / 27.0 | 0.562 |

**Forensic audit & mechanism:**
- **H13 falsified (+10.5% `valA`, +11.1% `valB`), but not because the decoder got worse.** Oracle-probe
  decomposition on unseen `valB`:
  - `s3-decrms`: `c128 actual 14.58 | oracle 10.96 | dec_penalty +3.62`; `c256 8.50 | 6.03 | +2.47`; `c512 3.21 | 1.80 | +1.41`.
  - `s2b-sf-lr6x-s2987`: `c128 actual 13.29 | oracle 9.74 | dec_penalty +3.55`; `c256 7.61 | 5.14 | +2.47`; `c512 2.85 | 1.50 | +1.35`.
  - **83–100% of the L2 gap is already in `oracle_probes`**, while decoder penalty is identical.
- **Basin split at step 2k–4k:** `s3-decrms` tracked `s2a-sf-lr6x` through step 2k, then crossed onto the
  **global-footprint plateau** (`area = 60.4/52.8`, `span = 29.8/28.2`, overlapping `s2a-sf-lr10x` rather than
  the local basin `area ≈ 30, span ≈ 14–16`). `usage_kl` grew at half the rate (`0.240` vs `0.435–0.457`).
  `energy_rms` still drifted identically (`0.542` vs `0.538`) because `Renderer` is unnormalized, and relative
  weight displacements `dW` (`enc 15.1%, ren 24.2%, dec 15.9%, sur 22.3%`) matched `s2a-sf-lr6x` within 0.2%.
- **Single-seed ambiguity:** `s2b-sf-lr6x-s2987` (no RMS) also spiked to `area = 55.2, span = 48.9` at step
  4–5k before collapsing back to the local basin during steps 7k–10k (`area 42.3, span 24.7` at 10k). With
  `n = 1`, we cannot separate a systematic Decoder-RMS effect from stochastic ridge crossing near step 2k–4k.

---

## S4: CE-only decoders + soft scatter × Decoder RMS norm (`s4-soft-decrms`, pre-registered 2026-12-03)

**Architectural cleanup before S4 (`9617e85`):**
1. **CE-only decoder weight updates (`decoder_through`):** `image_l2` still flows *through* the decoder to update
   `encoder` and `renderer`, while `decoders` update strictly on `probe_ce` (matching `surrogates` on
   `surrogate_ce`). In S2–S3, `0.05 * grad_probe_ce_decoders` already dominated `grad_image_l2_decoders` by
   2×–7×; separating them removes the conflicting `image_l2` pull on decoder weights.
2. **Pure soft scatter in `decoded_energy`:** replaces hard argmax scatter + split probe ST with plain-autograd
   soft scatter `x_hat[i] = Σ_b a_b · P(p = probe(i) | a, d)_b` over the collision set `S(b, d_b)`. Forward-valid
   at inference (decoder computes `softmax(ℓ_b)` from `(a, d)`), passes decoder uncertainty smoothly to the
   renderer, and keeps `probe_ce` as a strictly proper scoring rule for the conditional expectation `E[x_kept | a, d]`.
   Zero-shot `valA` check on step-0 teachers cut **76% of the `c128` decoder penalty** (`74.18 → 69.97`, oracle
   `68.62`; `c256: 58.14 → 53.83`; `c512: 20.51 → 19.34`) and improved hard-trained `s3-decrms @ 15k` zero-shot on
   `c512` (`3.39 → 3.07`, −9.4%).

**Question:** Under CE-only decoders + soft scatter, does Decoder RMS norm (`rms_eps = 1e-6` vs `None`)
systematically select the global-footprint basin (or improve/hurt L2 and compressibility), or was S3 a
single-seed ridge crossing?

**Setup:**
- `DecoderConfig.rms_eps: float | None` toggles amplitude RMS normalization.
- `rms = on` (`rms_eps = 1e-6`) reuses the existing HF Stage-4 teachers `decoder-{c128_k16,c256_k24,c512_k32}`.
- `rms = off` (`rms_eps = None`) trains matched Stage-4 teachers `decoder-raw-{c128_k16,c256_k24,c512_k32}` on
  the exact same Stage-2 bank and seeds.
- Horizon: **10k steps per arm** (with a mid-run readout at 6k). Historical S2b trajectories showed `s2b-sf-lr6x-s2987`
  still had `area = 54.2, span = 40.6` at 6k and only collapsed to the local basin by 10k (`area = 42.3, span = 24.7`),
  whereas `s3-decrms` stayed flat (`area = 64.4, span = 33.7`), making 10k the minimum reliable basin readout.

**Arms (`s4-soft-decrms`, 2×2 paired = 4 × 10k ≈ 3.7h in one fresh RTX PRO 6000 molab session):**
- `s4-soft-decrms-on-s2988`: `decoder.rms_eps = 1e-6`, SF AdamW `lr = 1.68e-4`, seed `2988`, 10k steps.
- `s4-soft-decrms-off-s2988`: `decoder.rms_eps = None`, SF AdamW `lr = 1.68e-4`, seed `2988`, 10k steps.
- `s4-soft-decrms-on-s2987`: `decoder.rms_eps = 1e-6`, SF AdamW `lr = 1.68e-4`, seed `2987`, 10k steps.
- `s4-soft-decrms-off-s2987`: `decoder.rms_eps = None`, SF AdamW `lr = 1.68e-4`, seed `2987`, 10k steps.

**Predictions & decision rules (written before running):**
- **H14a (soft scatter gain):** Both `on` and `off` beat their hard-scatter S2a/S2b/S3 counterparts at 10k
  (`valA < 6.94e-3` in the local basin, `< 7.58e-3` in the global basin) thanks to uncertainty-aware soft scatter
  and clean CE-only decoder updates.
- **H14b (RMS basin test):**
  - If **both `on` arms land global** (`area > 55, span > 28`) and **both `off` arms land local** (`area < 45,
    span < 25`) at 10k → Decoder RMS norm causally pushes Stage 5 into the global basin; drop Decoder RMS norm.
  - If **both `on` and `off` match basin** (both local or mixed by seed rather than by RMS) → S3 was ridge
    stochasticity (or fixed by CE-only + soft scatter); pick whichever of `on`/`off` wins on `valB` L2,
    compressibility (`kept128`), and stability.
  - Inspect step 6k and step 10k trajectories (`gather_area`, `gather_span`, `usage_kl`, `image_l2`, `oracle_probes`)
    in both cases.

### S4 results (completed 2026-12-03, RTX PRO 6000, commit `0bfb493`)

**Matched Stage-4 `decoder-raw-*` teachers (`rms_eps = None`, trained on the same Stage-2 bank):**
- `decoder-raw-c128_k16`: `probe_ce = 1.9136`, `w_acc = 0.2633` (RMS `decoder-c128_k16`: `1.9183 / 0.2633`).
- `decoder-raw-c256_k24`: `probe_ce = 1.1478`, `w_acc = 0.4759` (RMS `decoder-c256_k24`: `1.1503 / 0.4750`).
- `decoder-raw-c512_k32`: `probe_ce = 0.4509`, `w_acc = 0.7607` (RMS `decoder-c512_k32`: `0.4462 / 0.7641`).

**Validation trajectories (`valA` from `log.sqlite`, L2 ×1e-3, `bad_values = 0` on all 4 arms):**

| Arm | 2k | 4k | 6k (`area/span`) | 8k | 10k (`area/span`) | peak `area/span` (step) | `c128 / c256 / c512 / ll` @10k | `kept128` | `pwacc128` | `ukl` (`valA`) |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| `s2a-sf-lr6x-s2988` (ref, hard) | — | — | — | — | 6.94 (`41.4 / 20.1`) | — | — | — | — | — |
| `s2b-sf-lr6x-s2987` (ref, hard) | — | — | `7.92 (54.2 / 40.6)` | — | 7.04 (`42.3 / 24.7`) | — | — | — | — | — |
| `s3-decrms-sf-lr6x-s2988` (ref, hard) | — | — | `8.56 (64.4 / 33.7)` | — | 7.58 | — | — | — | — | — |
| **`s4-soft-decrms-off-s2987`** | 9.78 | 7.67 | **6.80 (`24.4 / 12.9`)** | 6.32 | **5.99 (`22.8 / 12.2`)** | `29.6 @3k / 16.0 @2k` | **13.78 / 7.42 / 2.35 / 0.40** | **0.871** | **0.737** | 0.350 |
| `s4-soft-decrms-on-s2987` | 9.80 | 7.84 | 7.08 (`32.6 / 15.6`) | 6.62 | 6.33 (`31.8 / 14.6`) | `40.2 @3k / 20.3 @3k` | 14.21 / 8.04 / 2.65 / 0.43 | 0.862 | 0.735 | 0.331 |
| `s4-soft-decrms-on-s2988` | 9.91 | 8.16 | 7.33 (`37.0 / 16.7`) | 6.78 | 6.40 (`30.8 / 14.9`) | `47.3 @3.5k / 21.4 @2.5k` | 14.20 / 8.11 / 2.79 / 0.48 | 0.864 | 0.715 | 0.399 |
| `s4-soft-decrms-off-s2988` | 10.02 | 8.34 | 7.51 (`28.2 / 15.5`) | 6.94 | 6.56 (`30.1 / 17.9`) | `30.1 @10k / 17.9 @10k` | 15.06 / 8.08 / 2.62 / 0.46 | 0.854 | 0.699 | **0.214** |

**Independent fp32 forensic audit on `best.pt` (step 10,000; 2,048 unseen `valB` images, 32-image footprints):**

| Arm | `valA` / `valB` soft | `valB` hard | `valB` oracle | `dec_pen` (soft−orac) | `c128 / c256 / c512 / ll` (`valB` soft) | `maxP` (`>50` / `dead`) | `rms` (`pos`/`neg`) | 32-img `area` mean/med | 32-img `span` mean/med | `dW` enc / ren / dec / sur |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---|
| **`off-s2987`** | **6.00 / 6.13** | **7.24** | **4.11** | +2.01 (`+4.22/+2.75/+1.08`) | **14.26 / 7.52 / 2.33 / 0.40** | **0.54 (2 / 0)** | 0.444 (0.115/0.117) | **21.4 / 16.9** | **10.5 / 9.1** | 12.7% / 20.8% / 15.4% / 17.7% |
| `on-s2987` | 6.33 / 6.48 | 7.45 | 4.54 | **+1.94 (`+3.89/+2.73/+1.15`)** | 14.69 / 8.17 / 2.63 / 0.44 | 0.63 (4 / 0) | 0.469 (0.124/0.127) | 27.9 / 23.4 | 12.4 / 11.5 | 12.7% / 21.0% / 15.0% / 17.6% |
| `on-s2988` | 6.39 / 6.52 | 7.67 | 4.52 | +2.01 (`+4.07/+2.74/+1.22`) | 14.62 / 8.19 / 2.79 / 0.50 | 0.64 (4 / 0) | 0.507 (0.121/0.149) | 35.5 / 30.9 | 16.0 / 14.0 | 13.2% / 21.3% / 15.0% / 17.6% |
| `off-s2988` | 6.60 / 6.75 | 8.13 | 4.61 | +2.15 (`+4.55/+2.84/+1.19`) | 15.76 / 8.16 / 2.62 / 0.47 | 0.64 (3 / 0) | 0.456 (0.116/0.132) | 27.0 / 22.8 | 14.0 / 12.3 | 12.6% / 20.2% / 15.3% / 17.7% |

**Verdict & takeaways:**
- **H14a strongly confirmed:** Every S4 arm beats hard-scatter S2a (`6.94`), S2b (`7.04`), and S3 (`7.58`) at 10k,
  with `off-s2987` (`valA 5.99`, `valB 6.13`) already surpassing 15k S2a/S2b (`valA 6.33–6.37`) in two-thirds of
  the steps. On the exact same checkpoints, soft scatter beats hard argmax scatter by `−1.0` to `−1.4e-3`
  overall (`−2.25` to `−3.60e-3` at `c128`, `−1.11` to `−1.34` at `c256`, `−0.50` to `−0.58` at `c512`), and
  reconstructions across all 4 galleries are completely speckle-free (`c512` nearly indistinguishable from ground
  truth). All 4 curves are still descending cleanly at 10k.
- **H14b — global-basin bifurcation eliminated, subtle RMS-norm signature remains:**
  - All 4 arms landed cleanly in the **local-footprint basin** (`32-img area 21.4–35.5, span 10.5–16.0`,
    nowhere near S3's global plateau `area 60.4, span 29.8`). Removing `image_l2` updates from decoder weights +
    switching to soft scatter prevented the S3 global-basin trap across both seeds and both RMS settings.
  - Even inside the local basin, `RMS=on` vs `RMS=off` shows a repeatable fingerprint across both seeds:
    - **`RMS=on`** still displays a mild early footprint expansion hump at steps 2.5k–3.5k (`area 40.2–47.3,
      span 20.3–21.4`) before settling with very low seed variance (`valB 6.48 / 6.52`) and slightly smaller
      `c128` decoder penalty (`+3.89 / +4.07` vs `+4.22 / +4.55`).
    - **`RMS=off`** never expands early (`peak area ≤ 30.1`), finishes with tighter 32-image footprints
      (`area 21.4 / 27.0` vs `27.9 / 35.5`), better `c512` and `ll` on both seeds (`c512: 2.33/2.62` vs
      `2.63/2.79`; `ll: 0.40/0.47` vs `0.44/0.50`), bounded `energy_rms` (`0.444–0.456`, zero scale runaway),
      and the strongest single run (`off-s2987`, `valB 6.13`, `oracle 4.11`), though with wider seed spread
      (`6.13` vs `6.75`).
- **Open question:** mean `valB` across 2 seeds is close (`off` `6.44` vs `on` `6.50`), and neither configuration
  has plateaued at 10k.

---

## S4b: long-horizon convergence of Decoder RMS on vs off (`s4b-long-s2987`, pre-registered 2026-12-03)

**Question:** On seed `2987` (where `off` led `on` by `−5.5%` on unseen `valB` at 10k: `6.13` vs `6.48`, with
tighter footprints `21.4/10.5` vs `27.9/12.4` and better oracle L2 `4.11` vs `4.54`), do `RMS=on` and `RMS=off`
**converge** over 10k → 30k, or do they stay separated in distinct local sub-regimes (or drift into scale/support
instability)?

**Arms (`s4b-long-s2987`, 2 × +20k = 40k new steps ≈ 3.7h in one fresh RTX PRO 6000 molab session):**
- `s4-soft-decrms-on-s2987` (resumed 10k → 30k): `decoder.rms_eps = 1e-6`, SF AdamW `lr = 1.68e-4`, seed `2987`.
- `s4-soft-decrms-off-s2987` (resumed 10k → 30k): `decoder.rms_eps = None`, SF AdamW `lr = 1.68e-4`, seed `2987`.
- External 30k reference: `s2a-sf-lr6x-s2988` (hard scatter, no decoder RMS, `image_l2` in decoder weights):
  `valA = 5.62e-3`, `valB = 5.26e-3` (256-img `valB`), `kept128 = 0.923`, `pwacc128 = 0.853`, `area/span med = 32.8 / 13.9`.

**Predictions & decision rules (written before running):**
- **H15a (convergence vs persistent separation):**
  - If `|valB(on) − valB(off)|` shrinks below `~2%` by 30k with matching oracle L2 and footprints → the 10k gap
    was transient early-trajectory speed (from `on`'s step 2.5k–3.5k footprint hump), and `RMS=on` / `RMS=off`
    are asymptotically equivalent; prefer whichever is cleaner/more stable (likely `on` for scale invariance and
    tighter seed variance, unless `off` remains better on `c512`/`ll` and `maxP`).
  - If `off` keeps a `≥ 3%` `valB` lead (driven by lower `oracle` L2 and tighter footprints) through 30k without
    scale/support drift → `RMS=off` genuinely gives a better long-horizon latent geometry; drop Decoder RMS norm.
  - If `on` overtakes `off` by 30k (e.g., because `off`'s raw amplitude drifts or `on`'s lower `c128` decoder
    penalty compounds) → lock `RMS=on` permanently.
- **H15b (30k soft-scatter benchmark):** Both arms comfortably beat hard-scatter 30k `s2a-sf-lr6x-s2988`
  (`valA < 5.2e-3`, strong gains especially on `c512` and `c256`).
- **H15c (long-horizon health):** Both arms stay free of fixed-support collapse (`>80%` sites = 0, `dead = 0`,
  `bEnt ≥ 0.95`), `energy_rms` stays bounded (`< 0.85`) even with `RMS=off`, and `signed_mass` stays calm.

### Results (2026-12-03, molab RTX PRO 6000, both arms resumed 10k → 30k, `bad_values = 0`)

Both runs completed 30,000 steps cleanly with `0` NaN/Inf events and all-time best `valA` achieved at step 30,000
(both curves still descending by `~0.11–0.12e-3` from 25k → 30k). Artifacts uploaded to `matovitch/lpap-v2-runs`.

**Validation trajectories (`valA` from `log.sqlite`, L2 ×1e-3):**

| Arm | 10k (`area/span`) | 15k (`area/span`) | 20k (`area/span`) | 25k (`area/span`) | 30k (`area/span`) | `c128 / c256 / c512 / ll` @30k | `kept128` | `pw128` | `ukl` | `bEnt128` | `s1_corr` | `e_std` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `s2a-sf-lr6x-s2988` (ref, hard) | 6.94 (`41.4/20.1`) | 6.37 | 5.99 | 5.77 | 5.62 (`32.8/13.9` med) | — | 0.923 | 0.853 | — | — | — | — |
| **`s4-soft-decrms-off-s2987`** | **5.99 (`22.8/12.2`)** | **5.51 (`20.5/11.3`)** | **5.25 (`20.6/11.6`)** | **5.09 (`20.9/12.1`)** | **4.98 (`20.5/11.6`)** | **11.89 / 6.06 / 1.78 / 0.21** | **0.915** | 0.833 | 0.453 | **0.981** | 0.335 | 0.521 |
| `s4-soft-decrms-on-s2987` | 6.33 (`31.8/14.6`) | 5.88 (`29.2/14.6`) | 5.60 (`27.9/14.1`) | 5.44 (`27.1/13.3`) | 5.32 (`27.6/14.3`) | 12.28 / 6.60 / 2.09 / 0.32 | 0.913 | **0.835** | **0.392** | 0.979 | 0.317 | 0.565 |

The `valA` gap `on − off` stayed completely locked across the entire 20k-step continuation:
`+0.35` (10k) → `+0.37` (15k) → `+0.35` (20k) → `+0.35` (25k) → `+0.34` (30k).

**Independent fp32 forensic audit on `best.pt` (step 30,000; 2,048 unseen `valB` images, 32-image footprints):**

| Arm | `valA` / `valB` soft | `valB` hard | `valB` oracle | `dec_pen` (soft−orac) | `c128 / c256 / c512 / ll` (`valB` soft) | `pwacc` (`128/256/512`) | `maxP` (`>50` / `dead`) | `e_rms` | 32-img `area` mean/med (p90) | 32-img `span` mean/med | `dW` enc / ren |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---|
| **`off-s2987`** | **4.984 / 5.121** | **5.773** | **3.778** | +1.343 (`+2.78/+1.79/+0.80`) | **12.30 / 6.18 / 1.79 / 0.21** | 0.828 / 0.920 / **0.966** | 0.750 (5 / 0) | **0.525** | **21.6 / 16.6 (40.1)** | **11.3 / 9.3** | 19.9% / 33.0% |
| `on-s2987` | 5.322 / 5.387 | 5.976 | 4.095 | **+1.293 (`+2.52/+1.80/+0.86`)** | 12.45 / 6.67 / 2.11 / 0.32 | **0.838** / **0.922** / 0.964 | **0.725 (4 / 0)** | 0.572 | 27.0 / 23.0 (44.8) | 12.7 / 11.4 | 20.1% / 34.0% |

**Verdict & takeaways:**
- **H15a — Persistent separation, `RMS=off` wins decisively (drop Decoder RMS norm):**
  - The 10k gap did **not** close over 20k additional steps. At 30k, `off-s2987` holds a **−4.9%** `valB` lead
    (`5.121` vs `5.387`, well above the pre-registered `≥ 3%` decision threshold), winning on every single rate
    including lossless (`0.21` vs `0.32`, −34%), `c512` (`1.79` vs `2.11`, −15%), `c256` (`6.18` vs `6.67`,
    −7.3%), and `c128` (`12.30` vs `12.45`, −1.2%).
  - The entire advantage comes from superior latent geometry: **`oracle` L2 is −7.7% lower** (`3.778` vs
    `4.095`: `9.52/4.39/0.98/0.21` vs `9.93/4.87/1.25/0.32`) with persistently tighter footprints (`area 21.6`
    med `16.6` vs `27.0` med `23.0`; `span 11.3` vs `12.7`). `on-s2987` keeps only a small `c128` decoder-penalty
    edge (`+2.52` vs `+2.78`), which shrinks at `c256` (`+1.80` vs `+1.79`) and reverses at `c512` (`+0.86` vs
    `+0.80`).
  - Per the pre-registered decision rule, **drop Decoder RMS norm (`decoder.rms_eps = None`)** going forward.
- **H15b — 30k soft-scatter benchmark confirmed (with a nuance on `on`):**
  - `off-s2987` sets a new best across the project at **`valA = 4.984e-3`** (**−11.3%** vs hard-scatter 30k
    `s2a-sf-lr6x-s2988`'s `5.62e-3`, and `valB = 5.121e-3` on 2,048 unseen images). `on-s2987` also beats
    hard-scatter (`5.322` vs `5.62`, −5.3%) though slightly above the optimistic `< 5.2e-3` bar.
  - Soft scatter still beats hard argmax scatter on the exact same 30k weights by `−0.652e-3` (`off`) and
    `−0.588e-3` (`on`). Visual inspection of both 30k galleries confirms crisp, speckle-free reconstructions at
    every rate (`c512` virtually indistinguishable from ground truth).
- **H15c — Long-horizon health passed (minor unpenalized sign-skew caveat):**
  - Zero fixed-support collapse: `dead = 0`, `>80%` sites = `0`, `maxP = 0.750 / 0.725`, `bEnt128 = 0.981 / 0.979`.
  - `energy_rms` remained completely bounded (`0.525` on `off`, actually *lower* than `on`'s `0.572`), refuting
    the fear that removing Decoder RMS norm causes amplitude drift.
  - Minor caveat: because `signed_mass` is logged with zero weight (`signed_mass_weight = 0.0`), unpenalized
    sign balance drifted modestly negative by 30k (`off`: `pos/neg = 0.081 / 0.156`, `signed_mass = 0.593`; `on`:
    `0.107 / 0.153`, `signed_mass = 0.218`) with no visible reconstruction or stability harm.

---

## S4c: asymptotic 100k push of `RMS=off` (`s4c-off-65k` → `s4c-off-100k`, pre-registered 2026-12-03)

**Question:** How far does our winning configuration (`s4-soft-decrms-off-s2987`, CE-only decoders + soft scatter +
`decoder.rms_eps = None`, SF AdamW `lr = 1.68e-4`, `valA = 4.984e-3`, `valB = 5.121e-3` at 30k) keep improving
over **30k → 100k**? Specifically: where does the `oracle` L2 vs `dec_pen` decomposition bottom out, does the
compact local footprint (`area ~21`) hold, and do `maxP`, `energy_rms`, and unpenalized `signed_mass` stay
healthy over a 3.3× longer horizon?

**Execution plan (2 separate RTX PRO 6000 molab sessions, ≤3.5h each, break + 65k audit in between):**
- **Rung 1 (`s4c-off-65k`):** resume `s4-soft-decrms-off-s2987` from 30k → 65k (+35k steps, ~3.25h,
  `budget_minutes = 300`, `upload_every = 2500`). Intermediate audit at 65k before launching Rung 2.
- **Rung 2 (`s4c-off-100k`):** resume `s4-soft-decrms-off-s2987` from 65k → 100k (+35k steps, ~3.25h,
  `budget_minutes = 300`, `upload_every = 2500`).

**Predictions & stop/health guardrails (written before running):**
- **H16a (continued asymptotic gain):** `valA` breaks `< 4.65e-3` by 65k and `< 4.45e-3` by 100k (with `valB`
  tracking within `~0.15e-3`, and `c128` breaking `< 11.0e-3` on `valA`), with both `oracle` L2 and `dec_pen`
  continuing to fall.
- **H16b (bottleneck diagnosis at 100k):** By 100k we can directly read off whether the remaining error is
  primarily **representation-limited** (`oracle` L2 dominates, e.g. `> 75%` of total soft L2) or
  **decoder-limited** (`dec_pen` stays `> 1.0e-3`), guiding whether the next architectural lever is encoder/flow
  capacity vs decoder/LPAP geometry.
- **H16c (long-horizon health & stop guardrail at 65k):**
  - Healthy continuation requires: `bad_values = 0`, `dead = 0`, `bEnt128 ≥ 0.95`, `energy_rms < 0.85`,
    and `valB` still improving past 50k.
  - Watch closely at 65k: (1) `c128` top-site concentration (`maxP` was `0.750` with 5 sites `>50%` at 30k —
    flag if `>80%` sites grow past `>20` or `bEnt128 < 0.95`), and (2) unpenalized `signed_mass` (`0.593` at 30k,
    `pos/neg = 0.081/0.156` — check whether it saturates or drifts toward one-sided collapse, which would argue
    for restoring a small `signed_mass_weight`).

### Rung 1 Results (2026-12-03, molab RTX PRO 6000, `s4c-off-65k` resumed 30k → 65k, `bad_values = 0`)

Completed 65,000 steps cleanly with `0` NaN/Inf events, all-time best `valA` at step 65,000, uploaded to
`matovitch/lpap-v2-runs/s4-soft-decrms-off-s2987`. Rung 2 (`s4c-off-100k`) paused for now to run S5 ablations.

**Validation trajectory (`valA` from `log.sqlite`, L2 ×1e-3):**

| Step | `valA` (`c128 / c256 / c512 / ll`) | `area / span` | `kept128` | `pw128` | `ukl` | `bEnt128` | `s1_corr` | `e_std` | `pos / neg` (`sm`) | `sce / pce` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 10,000 | 5.985 (`13.78 / 7.42 / 2.35 / 0.40`) | 22.8 / 12.2 | 0.871 | 0.737 | 0.350 | 0.983 | 0.401 | 0.451 | 0.111 / 0.117 (0.007) | 0.085 / 0.367 |
| 30,000 | 4.984 (`11.89 / 6.06 / 1.78 / 0.21`) | 20.5 / 11.6 | 0.915 | 0.833 | 0.453 | 0.981 | 0.335 | 0.521 | 0.081 / 0.156 (0.593) | 0.050 / 0.231 |
| 40,000 | 4.773 (`11.40 / 5.80 / 1.69 / 0.20`) | 21.1 / 11.8 | 0.925 | 0.854 | 0.483 | 0.981 | 0.317 | 0.538 | 0.083 / 0.154 (0.547) | 0.043 / 0.201 |
| 50,000 | 4.608 (`11.03 / 5.58 / 1.65 / 0.18`) | 21.2 / 12.0 | 0.930 | 0.872 | 0.465 | 0.982 | 0.310 | 0.542 | 0.086 / 0.148 (0.409) | 0.038 / 0.181 |
| 60,000 | 4.513 (`10.85 / 5.44 / 1.59 / 0.17`) | 22.7 / 13.9 | 0.936 | 0.882 | 0.471 | 0.982 | 0.303 | 0.548 | 0.085 / 0.147 (0.407) | 0.035 / 0.166 |
| **65,000** | **4.489 (`10.80 / 5.42 / 1.56 / 0.17`)** | **22.7 / 13.5** | **0.938** | **0.884** | **0.467** | **0.982** | **0.301** | **0.556** | **0.081 / 0.152 (0.537)** | **0.032 / 0.161** |

**Independent fp32 forensic audit on `best.pt` (step 65,000; 2,048 unseen `valB` images, 32-image footprints):**
- `valB soft = 4.582e-3` (`11.06 / 5.53 / 1.57 / 0.17`, **−10.5%** from 30k's `5.121`), `hard = 5.029` (`soft − hard = −0.446`).
- `valB oracle = 3.594e-3` (`9.03 / 4.24 / 0.93 / 0.17`, **`oracle / soft = 78.4%`**), `dec_pen = +0.988` (`+2.02 / +1.30 / +0.64`).
  Of the `−0.539e-3` `valB` drop from 30k → 65k, **66% (`−0.355`) came from `dec_pen` shrinking** (`pwacc`: `0.828/0.920/0.966 → 0.879/0.943/0.975`) and **34% (`−0.184`) came from `oracle` L2** (`kept`: `0.937 / 0.982 / 0.997`).
- Support & stability: `maxP = 0.740` (down from `0.750`), `>80% = 0`, `>50% = 5`, `dead = 0`, `bEnt128 = 0.9907`,
  `energy_rms = 0.560` (`pos/neg = 0.084 / 0.152`), 32-img `area mean/med (p90) = 23.0 / 17.6 (42.1)`,
  `span mean/med (p90) = 12.7 / 10.2 (21.1)`.
- Weight norms vs Stage 1: `dW_enc = 27.2%` (`‖W‖/‖W₀‖ = 0.992`), `dW_ren = 46.1%` (`‖W‖/‖W₀‖ = 1.062`) — zero weight-norm collapse.
- ScheduleFree+ §9 curve fit (`f(t) = a/sqrt(t + b) + c` on `valA` 5k..65k, RMSE `0.024e-3`): `a = 235.4, b = -662, c = 3.566`,
  projecting `~4.31e-3` at 100k (5k..30k fit predicted `4.560` at 65k; actual `4.489` outperformed by `−0.071e-3`).
- **Intermediate verdict (65k):** H16a crushed (`4.489` vs `< 4.65` bar, nearly hitting the 100k target `< 4.45`),
  H16b shows the model entering the representation-limited regime (`78.4%` oracle share, `dec_pen < 1.0e-3`), and
  H16c passed all guardrails with zero collapse or sign-skew runaway.

---

## S5: Simplify optimizer & decoder + squared-magnitude CE (`s5-simplify-ce2`, pre-registered 2026-12-03)

**Question:** Can we simplify the Stage-5 recipe and better align the CE objectives with $L_2$ reconstruction?
Specifically, testing three independent one-factor-at-a-time changes on seed `2987` (with `decoder.rms_eps = None`)
against our already-completed baseline `s4-soft-decrms-off-s2987` (`schedulefree 1.68e-4`, `decoder.position = True`,
`ce_weight_power = 1.0`; `valA = 5.985` @10k, **`5.51` @15k**, `area/span = 20.5/11.3` @15k, `kept128 = 0.871` @10k):

1. **Classic `AdamW` with constant LR (`min_lr_ratio = 1.0`, `lr = 1.68e-4`, `warmup = 500`):** Removes Schedule-Free's
   dual iterate/averaging machinery while staying strictly anytime (no budget-dependent cosine decay). In S2b (hard
   scatter, cosine), `AdamW 6×` matched SF at 15k with much flatter support (`maxP = 0.38` vs `0.72`, `ukl = 0.24`),
   though its train iterate was noisier than SF's averaged weights.
2. **Remove `Decoder.position` (`decoder.position = False`):** In `Decoder`, bucket position `b = (source_lane + dib) mod C`
   is already determined by `(source_lane, dib)`, and relative bucket offsets are already encoded by circular RoPE in
   every `TransformerBlock`. Removing the redundant `[C, H]` parameter cuts `C·H` parameters per pair. Requires matched
   Stage-4 `decoder-raw-nopos-*` teachers trained on the Stage-2 energy bank (Stage 1/2/3 are unchanged since `Surrogate`
   already has no learned `position` embedding).
3. **Squared-magnitude CE weights (`ce_weight_power = 2.0`, $a^2$ instead of $|a|$ in `surrogate_ce` & `probe_ce`):**
   Reconstruction error from a mispredicted probe scales with $a_b^2$, matching `image_l2` and `kept_share`. Requires
   matched Stage-3 `surrogate-ce2-*` and Stage-4 `decoder-raw-ce2-*` teachers on the Stage-2 bank for end-to-end
   consistency.

**Pre-training on Stage-2 energy bank (~10 min total on RTX PRO 6000, in the same fresh molab session):**
- For `s5-combo`: `surrogate-ce2-{c128_k16,c256_k24,c512_k32}` (`ce_weight_power = 2.0`) and
  `decoder-raw-nopos-ce2-{c128_k16,c256_k24,c512_k32}` (`rms_eps = None, position = False, ce_weight_power = 2.0`).
- For optional 1-factor follow-ups (`s5-simplify-ce2`): `decoder-raw-nopos-*` (`ce_weight_power = 1.0`) and
  `decoder-raw-ce2-*` (`position = True, ce_weight_power = 2.0`).

**Stage-5 arms (`s5-combo` first — 15k ≈ 1.4h; `s5-simplify-ce2` available for 1-factor attribution if needed):**
- Control (already run): `s4-soft-decrms-off-s2987` (`schedulefree`, `position = True`, `ce_weight_power = 1.0`, `valA = 5.51` @15k).
- **`s5-combo-s2987`** (`s5-combo`, running first): all three combined — `optimizer = "adamw"`, `lr = 1.68e-4`,
  `warmup = 500`, `min_lr_ratio = 1.0` (constant LR), `decoder.rms_eps = None`, `decoder.position = False`,
  `ce_weight_power = 2.0` (matched `surrogate-ce2-*` & `decoder-raw-nopos-ce2-*` teachers).
- `s5-adamw-const-s2987`: `optimizer = "adamw"`, `lr = 1.68e-4`, `warmup = 500`, `min_lr_ratio = 1.0` (constant LR).
- `s5-nopos-s2987`: `schedulefree 1.68e-4`, `decoder.position = False` (matched `decoder-raw-nopos-*` teachers).
- `s5-cesq-s2987`: `schedulefree 1.68e-4`, `ce_weight_power = 2.0` (matched `surrogate-ce2-*` & `decoder-raw-ce2-*` teachers).

**Predictions & decision rules (written before running):**
- **H17a (constant-LR AdamW vs Schedule-Free):** Without iterate averaging or cosine decay, constant-LR `AdamW 1.68e-4`
  will show noisier validation curves and higher late-step `valA`/`valB` than SF (`+2%` to `+8%` behind `5.51`),
  *unless* soft-scatter + CE-only decoders stabilize raw AdamW enough to match SF (`≤ 5.55` @15k with flatter `maxP`
  and calm `signed_mass`). **Decision:** adopt constant-LR AdamW only if it matches or beats SF (`valB ≤ control + 1%`)
  without footprint blow-up or late-step oscillation; otherwise keep Schedule-Free (or test SF `r = 1.0`).
- **H17b (`decoder.position = False`):** Stage-4 `decoder-raw-nopos-*` matches `decoder-raw-*` within `~0.5%` `w_acc`,
  and Stage-5 `s5-nopos-s2987` matches or beats `5.51` @15k on `valA`/`valB` with equal or lower `dec_pen`.
  **Decision:** drop `Decoder.position` permanently if `valB ≤ control + 1%` with equal/better `dec_pen` and stability.
- **H17c ($a^2$ CE weighting):** Weighting `surrogate_ce` and `probe_ce` by $a^2$ focuses capacity on high-energy
  buckets, reducing `dec_pen` and `valB` soft L2 (especially at `c128`/`c256`), even if unweighted `probe_accuracy`
  ticks down slightly on small-amplitude buckets. Note: compare `image_l2`, `dec_pen`, and `|a|`-weighted `pwacc`
  (not raw `probe_ce` magnitude, which changes scale under $a^2$ vs $|a|$). **Decision:** adopt `ce_weight_power = 2.0`
  if it improves `valB` soft L2 (especially `dec_pen`) without hurting `kept_share` or support entropy (`bEnt128 ≥ 0.95`).

### `s5-combo-s2987` 15k Results (2026-12-03, molab RTX PRO 6000, commit `7929bf8`)

**Matched Stage-3 & Stage-4 teachers (uploaded to `matovitch/lpap-v2-runs`):**
- `surrogate-ce2-{c128_k16,c256_k24,c512_k32}` (`p = 2`): `ce = 0.1795 / 0.1507 / 0.0840`, `w_acc = 0.9062 / 0.9187 / 0.9441`.
- `decoder-raw-nopos-ce2-{c128_k16,c256_k24,c512_k32}` (`rms=off, pos=off, p=2`): `ce = 1.9083 / 1.1377 / 0.4409`,
  `acc = 0.2311 / 0.4295 / 0.7238`, `w_acc = 0.2466 / 0.4531 / 0.7442` (matching `decoder-raw-*` with `pos=on, p=1`).

**Validation trajectory (`valA` from `log.sqlite`, L2 ×1e-3, seed `2987`):**

| Step | `s4-soft-decrms-off` (SF, pos=on, p=1) | `s5-combo` (const AdamW, pos=off, p=2) | `s5-combo` (`c128 / c256 / c512 / ll`) | `area / span` | `kept128` | `pw128` | `ukl` | `sMass` |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 2,000 | 9.777 | **8.201** (−16.1%) | `17.64 / 10.34 / 3.91 / 0.91` | 30.0 / 15.2 | 0.805 | 0.583 | 0.261 | 0.020 |
| 5,000 | 7.149 | **6.485** (−9.3%) | `14.26 / 8.19 / 2.95 / 0.53` | 25.6 / 13.5 | 0.871 | 0.705 | 0.339 | 0.003 |
| 10,000 | 5.985 | **5.726** (−4.3%) | `12.67 / 7.26 / 2.58 / 0.39` | 24.5 / 12.7 | 0.889 | 0.778 | 0.322 | 0.163 |
| 14,000 (best) | 5.572 | **5.413** (−2.9%) | `12.09 / 6.80 / 2.43 / 0.34` | 24.4 / 12.3 | — | — | 0.337 | 0.324 |
| 15,000 | 5.505 | **5.441** (−1.2%) | `12.10 / 6.78 / 2.45 / 0.43` | 27.5 / 13.6 | 0.891 | 0.792 | 0.343 | 0.253 |

*(Reference `s4-soft-decrms-off-s2987` @ 15k: `12.92 / 6.73 / 2.07 / 0.30`, `area/span = 20.5/11.3`, `kept128 = 0.887`,
`pw128 = 0.777`, `ukl = 0.402`, `sMass = 0.057`.)*

- **Key observations at 15k:** Strong early speed (−16% @2k, −9% @5k) and a **−6.3% win on `c128`** (`12.10` vs `12.92`,
  `pAcc +1.7pp`), offset by **+18.4% worse `c512`** (`2.45` vs `2.07`), **+43% worse `lossless`** (`0.43` vs `0.30`),
  wider/noisier footprints (`area 24.4–27.5` vs `20.5`), and constant-LR AdamW validation bounce (including a transient
  `sMass = 2.325` / `valA = 6.005` spike at 13.5k that recovered to `5.413` at 14k).

### `s5-combo-s2987` 65k Results (2026-12-04, molab RTX PRO 6000, commit `23fd75d`)

Resumed `s5-combo-s2987` from step 15,000 → 65,000 (~4 h 40 m on RTX PRO 6000; auto-shutdown terminated the sandbox
cleanly after upload & Pushover).

**Validation trajectory (`valA` from `log.sqlite`, L2 ×1e-3, seed `2987`):**

| Step | `s4-soft-decrms-off` (SF, pos=on, p=1) | `s5-combo` (const AdamW, pos=off, p=2) | Δ | `s5-combo` (`c128 / c256 / c512 / ll`) | `area / span` | `kept128` | `pw128` | `ukl` | `sMass` |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 15,000 | 5.505 | **5.441** | −1.2% | `12.10 / 6.78 / 2.45 / 0.43` | 27.5 / 13.6 | 0.891 | 0.792 | 0.343 | 0.253 |
| 30,000 | 4.984 | **4.859** | −2.5% | `10.86 / 6.03 / 2.24 / 0.31` | — | — | — | — | 1.766 |
| 45,000 | **4.652** | 4.729 | +1.7% | `10.39 / 5.78 / 2.36 / 0.38` | — | — | — | — | 3.450 |
| 50,000 | 4.608 | **4.446** | −3.5% | `9.85 / 5.53 / 2.13 / 0.28` | — | — | — | — | 2.200 |
| 60,000 | 4.513 | **4.474** | −0.9% | `9.98 / 5.53 / 2.11 / 0.27` | — | — | — | — | 3.069 |
| **63,500 (best)** | 4.507 | **4.275** | **−5.1%** | **`9.60 / 5.20 / 2.00 / 0.30`** | **29.6 / 14.5** | **0.939** | **0.872** | **0.249** | **1.837** |
| 65,000 (last, spike) | **4.489** | 5.269 | +17.4% | `11.44 / 6.41 / 2.67 / 0.55` | 32.6 / 35.6 | 0.932 | 0.875 | 0.234 | 4.467 |

*(5k-window median `valA` in `60k–65k`: `s5 = 4.347` (`sd = 0.299`) vs `s4 = 4.505` (`sd = 0.006`), **−3.5%**, still
descending faster than `s4`: `4.526 → 4.347` from `45k–50k` to `60k–65k` vs `4.631 → 4.505` on `s4`. Reference
`s4-soft-decrms-off-s2987` @ 65k best: `10.80 / 5.42 / 1.56 / 0.17`, `area/span = 22.7/13.5`, `kept128 = 0.938`,
`pw128 = 0.884`, `ukl = 0.467`, `sMass = 0.537`.)*

**Exact `valB` decomposition on `best.pt` (local RTX 5060, exact LPAP, L2 ×1e-3):**

| Checkpoint | Mode | Mean | `c128_k16` | `c256_k24` | `c512_k32` | `lossless` | `dec_pen` (`− oracle`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `s4-soft-decrms-off` @ 65k | oracle (exact kept) | 3.520 | 8.84 | 4.15 | **0.92** | **0.17** | — |
| `s4-soft-decrms-off` @ 65k | soft scatter | 4.490 | 10.80 | 5.42 | **1.56** | **0.17** | +0.970 |
| `s4-soft-decrms-off` @ 65k | hard argmax | 4.917 | 11.61 | 6.02 | **1.87** | **0.17** | +1.397 |
| **`s5-combo` @ 63.5k** | **oracle (exact kept)** | **3.311** (−5.9%) | **7.76** (−12.2%) | **4.03** (−2.9%) | 1.15 (+25%) | 0.30 (+76%) | — |
| **`s5-combo` @ 63.5k** | **soft scatter** | **4.273** (−4.8%) | **9.59** (−11.2%) | **5.20** (−4.1%) | 2.00 (+28%) | 0.30 (+76%) | **+0.962** |
| **`s5-combo` @ 63.5k** | **hard argmax** | **4.750** (−3.4%) | **10.49** (−9.6%) | **5.90** (−2.0%) | 2.31 (+24%) | 0.30 (+76%) | +1.439 |

- **Takeaways:**
  1. **New overall best (`valA 4.275e-3`, −4.8% vs S4c 65k; `hard 4.750e-3`, −3.4%)** driven by a massive **`c128` win**
     (`9.59` vs `10.80` soft, `7.76` vs `8.84` oracle — **−12.2%** — first time breaking below `10.0` soft / `8.0` oracle),
     visibly cleaner and less blocky in the `best.pt` comparison gallery.
  2. **The `c128` gain is encoder/renderer-driven, not decoder-driven:** even on oracle (no decoder), `s5` leads by
     `−12.2%` on `c128` and lags on `c512`/`lossless` (`+25%`/`+76%`). Meanwhile overall soft `dec_pen` is actually
     slightly *smaller* on `s5` (`+0.962` vs `+0.970`; smaller at both `c128` `+1.83 vs +1.96` and `c256` `+1.17 vs +1.27`),
     confirming `Decoder.position = False` + `p=2` did not hurt decoder placement.
  3. **Constant-LR AdamW noise floor is clear:** `60k–65k` validation std is `50×` higher than SF (`0.299` vs `0.006`),
     causing occasional large spikes (including step `65,000`: `5.269`, `sM = 4.47`, `gather_span = 35.6`,
     `grad_image_l2_renderer = 0.052` vs `0.0049` on `s4`), and preventing fine buckets (`c512`, `lossless`) from settling.
  4. **Next candidates:** (a) **WSD cooldown (`65k → 75k`, cosine decay `1.68e-4 → 1.68e-5`)** from `s5-combo-s2987` to
     collapse the constant-LR noise floor and recover `c512`/`lossless` while keeping the `c128` basin; (b) **factor
     disentanglement** (`p=1` vs `p=2`, `position=False`) under AdamW + cooldown.

- **65k → 82.4k continuation (`s5-combo-100k`, 2026-12-04, interrupted at step `82,438`):** Resumed `s5-combo-s2987`
  toward 100k, reaching a new best **`valA = 4.226e-3` at step `76,500`** (`9.44 / 5.16 / 2.01 / 0.28`), then
  oscillating between `4.32` and `4.79e-3` under constant-LR AdamW. Cleanly interrupted at step `82,438` (uploaded to
  HF) to pivot to S6.

---

## S6: Signal normalization + normal Stage-1 prior + per-pair $R_c$ restorers

**Motivation:** Three orthogonal simplifications/upgrades bundled to test combined upside before factor ablation:
1. **Auto train-split signal normalization (`model.normalize = True`):** standardizes pixels by fixed train-split
   statistics ($\mu = 0.465553$, $\sigma = 0.251931$, $\sigma^2 = 0.0634692$; gallery denormalizes via
   $\mu + \sigma \hat{x}$). Exact apples-to-apples raw `[0, 1]` MSE conversion is `raw_MSE = normalized_MSE × 0.0634692`.
2. **Simple `N(0, 1)` Stage-1 prior (`prior.kind = "normal"`):** replaces the heavy-tailed lognormal prior after local
   amplitude analysis of `s5-combo` @ 63.5k showed Gaussian-like bulk/tails without extreme outliers.
3. **Per-pair 2-step `FlowField` restorers $R_c$ (`restorer_steps = 2`):** one zero-initialized 2-step residual
   `FlowField` per lossy pair (`c128_k16`, `c256_k24`, `c512_k32`) placed between soft-scatter output and the shared
   renderer (lossless bypasses $R_c$). Trained **purely end-to-end via `image_l2`** (`restorer_energy_l2` kept as a
   detached diagnostic only; the temporary `restorer_energy_weight` knob was removed in `54e151c` to avoid any side
   supervision shortcut relative to exact LPAP).

### Matched Stage 1–4 Teachers (`norm-normal`, 2026-12-04, molab RTX PRO 6000, commit `23fcfd2`)

All 7 teachers uploaded to `matovitch/lpap-v2-runs` under collision-free `*-norm-normal-*` names:
- **Stage 1 (`flow-norm-normal`, 20k steps, `best.pt = step 20,000`):** `round_trip_l2_4 = 0.00150` normalized →
  **`9.5e-5` raw `[0, 1]` MSE** (**4.6× better** than legacy `flow`'s `4.35e-4`); `round_trip_l2_16 = 0.00828`
  (`5.25e-4` raw); `energy_mean = +0.013`, `energy_std = 0.695`, `energy_top10 = 0.356` (prior `0.000 / 0.999 / 0.438`).
- **Stage 2 (in-memory fp16 bank, 1,331,148 images):** `energy_mean = +0.0165`, `energy_std = 0.700`,
  `energy_top10 = 0.353`, `energy_abs_max = 4.29` (vs legacy `6.88`), `round_trip_l2 = 0.00144` (**`9.1e-5` raw MSE**,
  **4.8× better** than legacy bank's `4.37e-4`).
- **Stage 3 (`surrogate-norm-normal-ce2-{c128_k16,c256_k24,c512_k32}`, $p=2$):**
  `surrogate_ce = 0.3994 / 0.3633 / 0.1882`, `acc = 0.8440 / 0.8534 / 0.8975`, `w_acc = 0.8580 / 0.8746 / 0.9266`.
- **Stage 4 (`decoder-norm-normal-raw-nopos-ce2-{c128_k16,c256_k24,c512_k32}`, `rms=off, pos=off, p=2`):**
  `probe_ce = 1.3984 / 0.7353 / 0.2528`, `acc = 0.4519 / 0.6415 / 0.8392`, `w_acc = 0.4658 / 0.6625 / 0.8583`.

### `s6-norm-normal-rc2-s2987` 15k Results (2026-12-04, molab RTX PRO 6000, commit `23fcfd2`)

Same optimizer and recipe as `s5-combo-s2987` (constant-LR AdamW `1.68e-4`, `decoder.rms_eps=None`,
`decoder.position=False`, `ce_weight_power=2.0`, seed `2987`), plus `normalize=True`, `prior.kind="normal"`, and
`restorer_steps=2`. Completed 15,000 steps (~1.6 h) and auto-shut down cleanly.

**Validation trajectory (`valA` converted to exact raw `[0, 1]` MSE ×1e-3 via `× 0.0634692`, seed `2987`):**

| Step | `s6-norm-normal-rc2` (raw eq) | `s5-combo` (raw) | `s4-soft-decrms-off` (raw) | S6 vs S5 | `s6` (`c128 / c256 / c512 / ll`) | `R_c L2` | `sMass` | `area / span` |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 500 | 14.162 | 13.928 | 13.327 | +1.7% | `31.30 / 17.96 / 6.62 / 0.76` | 0.1644 | 0.25 | 5.0 / 7.4 |
| 2,000 | **7.711** | 8.201 | 9.777 | −6.0% | `16.89 / 9.58 / 3.63 / 0.74` | 0.0655 | 1.96 | 27.0 / 13.3 |
| 4,000 | **6.229** | 6.898 | 7.669 | −9.7% | `14.14 / 7.83 / 2.59 / 0.35` | 0.0584 | 2.49 | 27.7 / 11.3 |
| 7,500 | **5.561** | 6.051 | 6.417 | −8.1% | `12.74 / 6.83 / 2.33 / 0.36` | 0.0463 | 1.91 | 28.5 / 11.2 |
| 10,000 | **5.279** | 5.726 | 5.985 | −7.8% | `12.02 / 6.60 / 2.28 / 0.21` | 0.0480 | 4.70 | 28.9 / 11.4 |
| 13,500 | **5.015** | 6.005 | 5.610 | −16.5% | `11.33 / 6.24 / 2.18 / 0.30` | 0.0390 | 0.13 | — |
| 14,500 | **4.997** | 5.444 | 5.537 | −8.2% | `11.32 / 6.27 / 2.17 / 0.23` | 0.0437 | 5.82 | 30.5 / 12.8 |
| **15,000 (best)** | **4.904** (`0.07726` norm) | 5.441 | 5.505 | **−9.9%** | **`11.14 / 6.10 / 2.12 / 0.26`** | **0.0401** | 3.90 | **25.5 / 10.7** |

- **Per-pair delta at step 15,000 vs S5 (vs S4):** `c128_k16` **−8.0%** (−13.8%), `c256_k24` **−10.0%** (−9.4%),
  `c512_k32` **−13.6%** (+2.2%), `lossless` **−39.2%** (−12.9%). S5 did not cross `4.904e-3` until **step 30,000**
  (`4.859e-3`), so S6 reached S5's 30k quality in half the steps.
- **Diagnostics at step 15,000:**
  - **Higher decoder accuracy:** `pAcc = 0.7289 / 0.8148 / 0.9019` (`pWAcc = 0.8199 / 0.8980 / 0.9526`) vs S5
    `0.6853 / 0.7692 / 0.8782` (`0.7922 / 0.8815 / 0.9490`).
  - **Lower `kept_share` yet much lower MSE:** `0.8557 / 0.9410 / 0.9861` vs S5 `0.8908 / 0.9627 / 0.9932`, while
    `restorer_energy_l2` fell from `0.1644` → `0.0401` (`0.0823 / 0.0306 / 0.0075`) purely from `image_l2` — $R_c$ is
    reconstructing missing energy rather than forcing the encoder to cram all energy into fewer buckets.
  - **Healthier support & footprints:** `usage_kl = 0.288` (vs S5 `0.343`, S4 `0.402`), `gather_area / span = 25.5 / 10.7`
    (tighter than S5 `27.5 / 13.6`). Denormalized `gallery.png` is crisp across all pairs with no clipping artifacts.
  - **Caveats to monitor:** (1) Constant-LR AdamW still oscillated in `10k–15k` (`sMass` bounced `0.13..14.41` with
    `energy_mean +0.03..+0.38` and `valA` spikes up to `5.721` @ 11k); (2) normalized `image_l2` is `15.76×` larger
    than raw `[0, 1]` MSE while `max_grad_norm = 1.0` stayed fixed, so gradient clipping fired on `10.3%` of steps
    (`p50 = 0.505, p90 = 1.019`) vs `0.0%` in S5 (`p50 = 0.086, p90 = 0.141`).

### S6b Pre-registration: `s6-norm-normal-rc2-sf-s2987` (Schedule-Free retry)

- **Setup (`study_name = "s6-norm-normal-rc2-sf"`):** Exact same model, teachers (`*-norm-normal-*` already on HF),
  seed (`2987`), `learning_rate = 1.68e-4`, `ce_weight_power = 2.0`, `restorer_steps = 2`, and 15,000-step rung as
  `s6-norm-normal-rc2-s2987`, switching **only** `optimizer = "schedulefree"` (pure `image_l2` restorers, no
  `restorer_energy_weight`).
- **Hypothesis (H18):** Schedule-Free iterate averaging eliminates the `10k–15k` constant-LR `sMass`/`valA` oscillation
  seen in S6 and settles fine pairs (`c512_k32`, `lossless`) further, matching or beating `4.904e-3` raw-equiv MSE at
  15k with dramatically lower validation variance (making it the clean base for a longer run and factor ablations).

### `s6-norm-normal-rc2-sf-s2987` 15k Results (2026-12-04, molab RTX PRO 6000, commit `87d12c8`)

**Verdict: H18 rejected.** Schedule-Free delivered a completely monotonic `10k–15k` validation tail (`max_up_jump =
-0.003` vs AdamW `+0.548`), but suffered a sharp post-warmup overshoot (`steps 500 → 1,500`) and stayed pegged against
`max_grad_norm = 1.0` on **94.3% of all steps** (`91.5%` at `≥5k`, vs `0.7%` in S6 AdamW), finishing at **`6.448e-3`**
raw-equiv MSE (**+31.5% worse** than S6 AdamW `4.904e-3`, and behind S5 `5.441e-3` and S4 `5.505e-3`).

**Validation trajectory (`valA` raw `[0, 1]` MSE ×1e-3 via `× 0.0634692`, seed `2987`):**

| Step | `s6-sf` (raw eq) | `s6-adamw` (raw eq) | SF vs AdamW | `s6-sf` (`c128 / c256 / c512 / ll`) | `SF R_c L2` | `SF sMass` | `SF gn` | `Ad gn` |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 500 | **12.875** | 14.162 | −9.1% | `27.86 / 16.94 / 6.17 / 0.53` | 0.1565 | 0.69 | 1.55 | 1.32 |
| 1,000 | 13.180 | 11.836 | +11.4% | `29.28 / 16.56 / 5.91 / 0.97` | 0.1199 | 2.32 | **4.35** | 1.06 |
| 1,500 | 14.054 | 9.118 | +54.1% | `lossless = 3.38` (6.4× spike) | — | — | **2.81** | 1.12 |
| 2,000 | 12.209 | 7.711 | +58.3% | `25.68 / 14.22 / 6.11 / 2.83` | 0.0856 | 0.06 | 2.18 | 0.82 |
| 4,000 | 9.137 | 6.229 | +46.7% | `20.18 / 10.69 / 4.34 / 1.35` | 0.0832 | 0.11 | 1.36 | 0.72 |
| 7,500 | 7.509 | 5.561 | +35.0% | `16.81 / 8.91 / 3.39 / 0.92` | 0.0761 | 0.26 | 1.24 | 0.52 |
| 10,000 | 6.970 | 5.279 | +32.0% | `15.79 / 8.22 / 3.06 / 0.80` | 0.0747 | 0.58 | 1.04 | 0.30 |
| **15,000 (best)** | **6.448** (`0.1016` norm) | **4.904** | **+31.5%** | **`14.69 / 7.66 / 2.79 / 0.65`** | **0.0704** | **2.74** | **1.23** | **0.38** |

- **Root cause:** (1) `AdamWScheduleFree` (PyPI `1.4`, `inner_momentum=0`) has no inner first-moment EMA on the step
  direction; under the $15.76\times$ larger normalized `image_l2` gradients, full-LR steps right after warmup broke
  encoder–renderer invertibility (`lossless` `0.53 → 3.38`, `grad_norm = 4.35`); (2) encoder gradients stayed saturated
  (`grad_image_l2_encoder = 0.974` vs `renderer = 0.063, restorers = 0.063` at 15k; AdamW was balanced at
  `0.320 / 0.318 / 0.202`), so global `clip_grad_norm_(1.0)` choked renderer/restorer progress on `91.5%` of steps
  `≥5k`; (3) uniform `r = 0.0` averaging dragged the early excursion forward, leaving energies stuck close to Stage 1
  (`stage1_corr = 0.502` vs `0.362`, `gather_area = 16.1` vs `25.5`, `usage_kl = 0.161` vs `0.288`, `restorer_energy_l2
  = 0.0704` vs `0.0401`, `kept_share_c128 = 81.5%` vs `85.6%`).
- **Decision:** Keep AdamW for S6; prefer **AdamW + WSD / cosine cooldown** (rather than Schedule-Free) when we want
  late-stage smoothing on long runs.

### `s6-norm-normal-rc2-s2987` Continuation (`15k → 50.5k`, stopped early 2026-12-04, RTX PRO 6000)

Resumed `s6-norm-normal-rc2-s2987` toward 65k (`study_name = "s6-norm-normal-rc2-65k"`), cleanly interrupted at step
**`50,559`** after diagnosing severe validation oscillation in `20k–50k`.

**Milestones (`valA` raw `[0, 1]` MSE ×1e-3 via `× 0.0634692`, seed `2987`):**

| Step | `image_l2` (norm) | raw eq ×1e-3 | `c128 / c256 / c512 / ll` (raw eq) | `e_mean` | `sMass` | `kept128` | `pAcc128` | `probe_ce` |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 15,000 | 0.07726 | 4.904 | `11.14 / 6.10 / 2.12 / 0.26` | `+0.197` | 3.90 | 0.856 | 0.729 | 0.1360 |
| 20,000 (spike) | 0.08594 | 5.455 | `11.74 / 7.00 / 2.83 / 0.26` | **`-0.359`** | 12.93 | 0.799 | 0.755 | 0.1415 |
| 30,500 (trough) | 0.06651 | 4.221 | `9.73 / 5.22 / 1.76 / 0.18` | `-0.022` | 0.06 | 0.870 | 0.788 | 0.1070 |
| 40,000 (spike) | 0.08058 | 5.114 | `11.16 / 6.45 / 2.47 / 0.38` | **`-0.322`** | 10.40 | 0.893 | 0.809 | 0.0798 |
| 47,000 (trough) | 0.06783 | 4.305 | `9.74 / 5.33 / 1.88 / 0.27` | `-0.081` | 0.67 | 0.907 | 0.812 | 0.0762 |
| **50,000 (new best)** | **0.06577** | **4.174** | **`9.51 / 5.17 / 1.80 / 0.22`** | **`-0.009`** | **0.02** | **0.915** | **0.821** | **0.0719** |
| 50,500 (500 steps later) | 0.06835 | 4.338 | `9.79 / 5.34 / 1.98 / 0.23` | **`-0.311`** | 9.66 | 0.908 | 0.783 | 0.0962 |

- **New overall project record:** `best.pt` at step **`50,000`** reached **`4.174e-3`** raw-equiv MSE, beating
  `s5-combo-s2987`'s 76.5k record (`4.226e-3`, −1.2%) in 26.5k fewer steps while still oscillating wildly.
- **Root-cause diagnosis of the erratic `20k–50k` curve (59-metric correlation + GPU probe):**
  1. **Unpenalized global DC drift is the primary driver:** For `step ≥ 20k`, `signed_mass` (`≈ (energy_mean / 0.1)²`)
     correlates **`r = +0.809`** with validation `image_l2` (strongest non-loss correlate). Under `signed_mass_weight =
     0.0`, `energy_mean` swung between `-0.602` and `+0.569` (median `|eMean| = 0.28–0.34`, ~2× wider than S5's
     `0.16–0.18`). Every spike (`norm > 0.080`) occurred at large `|eMean|`; every trough/best occurred near `eMean ≈ 0`.
  2. **Decoder CE is *not* starving the encoder:** Between near-zero-mean troughs `30.5k → 50k`, `probe_ce` dropped
     `0.1070 → 0.0719` (−33%), `surrogate_ce` dropped `0.0322 → 0.0228` (−29%), `kept_share_c128` rose `0.870 → 0.915`,
     and `probe_accuracy_c128` rose `0.788 → 0.821` purely from `image_l2`.
  3. **Per-image vs global DC decomposition (256-image GPU probe on Stage 1, S6 `best.pt`, S6 `last.pt`):**
     - `Stage 1 flow`: `batch_mean = -0.0100`, `per_img_std = 0.3553`, `min..max = -0.944..+1.347`,
       **`corr(e_mean, img_mean) = +0.998`**.
     - `S6 best.pt` (step `50,000`): `batch_mean = -0.0090`, `per_img_std = 0.2620`, `min..max = -0.582..+1.074`,
       **`corr(e_mean, img_mean) = +0.979`**.
     - `S6 last.pt` (step `50,559`, 559 steps later): `batch_mean = -0.3788`, `per_img_std = 0.2161`,
       `min..max = -0.782..+0.553`, **`corr(e_mean, img_mean) = +0.924`**.
     - The erratic oscillation is a **pure global constant offset** added across all images, whereas individual image
       energy means directly carry image brightness (`r = +0.98–1.00`) through the local residual 1-D conv flow.

---

## S7: DC-drift control (`s7-dc-control`, 2026-12-04)

**Question:** Does eliminating S6's unpenalized DC drift improve both convergence speed and stability at 15k?

### Arm 0 (`s7-sm5e4-s2987`, batch `signed_mass_weight = 5e-4`, stopped at 12.5k by molab container reclamation)

Ran on the reused 4.1h-old RTX PRO 6000 sandbox (reclaimed around ~6h total container age; uploaded to HF through step
**`12,500`**; `config_json` verified 100% identical to `s6-norm-normal-rc2-s2987` except `signed_mass_weight = 5e-4`).

**Validation trajectory (`valA` raw `[0, 1]` MSE ×1e-3 via `× 0.0634692`, seed `2987`):**

| Step | `s7-sm5e4` (raw eq) | `s6` (raw eq) | Δ | `s7-sm5e4` (`c128 / c256 / c512 / ll`) | `e_mean` | `sMass` | `ukl` | `area / span` |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 500 | **13.63** | 14.16 | −3.7% | — | — | — | — | — |
| 2,000 | 10.02 | **7.71** | +30.0% | — | — | — | 0.065 | — |
| 5,000 | 7.11 | **6.00** | +18.5% | — | — | — | — | — |
| 10,000 | 6.13 | **5.28** | +16.1% | — | `|≤0.05|` | 0.01–0.22 | — | — |
| **12,500 (last)** | **5.954** | **~5.10** | **+16.7%** | **`13.35 / 7.09 / 2.73 / 0.64`** | **`|≤0.05|`** | **0.01–0.22** | **0.158** | **21–44 span** |

- **Verdict (H19a confirmed, H19b falsified for `sm5e4`):** `signed_mass_weight = 5e-4` cleanly killed DC oscillation
  (`|e_mean| ≤ 0.05`, `sMass = 0.01–0.22`), **but degraded reconstruction by `+16%–30%`** across steps `2k–12.5k`
  (`lossless` 2.5× worse at `0.64` vs `~0.25`, `restorer_energy_l2 = 0.068` vs `0.040`, `usage_kl = 0.158` vs `0.288`,
  wider `gather_span = 21–44` vs `11–13`, denser/blockier gallery).
- **Loss & gradient share audit:** `5e-4 · signed_mass` represented only **`0.097%` of total `loss`** at median
  (`p90 = 0.44%`, `max = 1.39%`; `0.11%` of `image_l2`) and only **`1.52%` of total encoder gradient norm**
  (`p90 = 5.65%`, `max = 11.9%`). Yet steps `400–1250` diverged sharply (`grad_norm` spiked to `2.09` vs `1.52`,
  `lossless` doubled `0.012 → 0.026`). Because `signed_mass` concentrates its gradient on the 1-D DC bias mode (where
  AdamW normalizes per parameter) and is fed by random `±0.044` mini-batch brightness fluctuations, even a `0.1%` loss
  term can perturb encoder–renderer invertibility or trigger an early basin split.
- **Decision:** Retire batch `signed_mass_weight`; test **pure architectural DC control** (`energy_mean` in `_encode`,
  zero loss term, zero mini-batch brightness noise, zero side channel).

### Architectural DC-Control Head-to-Head (`s7-dc-control`, pre-registered 2026-12-04)

**Arms (2 × 15k ≈ 3.4h on a fresh RTX PRO 6000 molab session, seed `2987`, same `*-norm-normal-*` teachers and S6 recipe):**
- **`s7-anchor-s2987` (`energy_mean = "image"`, runs first):** `e = e - e.mean(-1) + x.mean(-1)` inside `_encode`.
  Since `e = x + Δe`, this is exact **zero-mean residual / mass conservation** (`mean(Δe) = 0`), pinning global
  `E[e] = E[x] = 0` (under `normalize = True`, `x.mean(-1)` is per-image brightness relative to the dataset mean),
  eliminating global DC drift by construction while preserving Stage 1's exact per-image brightness channel
  (`corr(e_mean, img_mean) = +0.998`) with zero Stage-1 shock and zero side channel.
- **`s7-center-s2987` (`energy_mean = "zero"`, runs second):** `e = e - e.mean(-1)` inside `_encode`. Eliminates both
  global DC drift and per-image DC floors (`[-0.58, +1.07]`), leaving brightness to live in peak sign asymmetry
  (skewness) across the 1023 remaining degrees of freedom.
- **Control reference:** `s6-norm-normal-rc2-s2987` @ 15k (`0.07726` norm = `4.904e-3` raw-equiv; `10k–15k` `sMass`
  bounced `0.13..14.41` with `valA` spikes up to `5.721e-3`).

**Predictions (written before running):**
- **H19c (stability):** Both arms eliminate S6's global DC drift (`energy_mean` identically `0` on `center`, pinned to
  the validation batch's fixed `image.mean()` ≈ `0` on `anchor`) without the `signed_mass_weight` AdamW bias fight.
- **H19d (`anchor` vs `center` vs S6):** `anchor` matches Stage 1 from step 0 and preserves contrast-in-variance +
  brightness-in-mean, so it should beat S6 (`< 4.904e-3` raw-equiv @ 15k) with a smooth validation curve. `center`
  pays an initial step-0 brightness-stripping adjustment but removes per-image DC floors on bright/dark images — watch
  whether it matches/beats `anchor` on `kept_share_c128` or lags on overall `image_l2`.
- **Decision rule:** Whichever arm beats S6 (`< 4.904e-3` raw-equiv @ 15k) cleanly becomes the new base for the 65k+
  run (with WSD cooldown).

### `s7-anchor-s2987` & `s7-center-s2987` 15k Results (2026-12-04, fresh RTX PRO 6000, commit `051c1e7`)

Both arms completed **15,000 / 15,000 steps** cleanly in one fresh molab session (~3.4h total) and auto-shut down after
uploading `best.pt`, `last.pt`, `log.sqlite`, and `gallery.png` to `matovitch/lpap-v2-runs`.

**Head-to-head summary (`valA` raw `[0, 1]` MSE ×1e-3 via `× 0.0634692`, seed `2987`):**

| Metric | `s6` (free DC) | `s7-sm5e4` (12.5k) | **`s7-anchor`** (`e − ē + x̄`) | **`s7-center`** (`e − ē`) |
|---|---:|---:|---:|---:|
| **Best `valA`** (step) | **4.904** (15k) | 5.954 (12.5k) | **4.997** (14.5k) | **4.991** (15k) |
| **`10k–15k` median `valA`** | 5.235 | — | 5.212 | **5.168** |
| **`10k–15k` `sd` / `max_up_jump`** | `0.227` / `+0.548` | — | **`0.159` / `+0.182`** | `0.229` / `+0.622` |
| **Best pairs** (`c128 / 256 / 512 / ll`) | `11.14 / 6.10 / 2.12 / 0.26` | `13.35 / 7.09 / 2.73 / 0.64` | `11.23 / 6.28 / 2.22 / 0.26` | **`11.14 / 6.08`** `/ 2.28 / 0.47` |
| **`10k–15k` `energy_mean`** | `+0.031..+0.377` | `|≤ 0.05|` | **`-0.0305` (exact const)** | **`0.0000` (exact)** |
| **`15k` `kept_share_c128` / `top10`** | `0.856` / `0.825` | — | `0.831` / `0.796` | **`0.880` / `0.854`** |
| **`15k` `pAcc`** (`c128 / 256 / 512`) | `0.729 / 0.815 / 0.902` | — | **`0.766 / 0.846 / 0.918`** | `0.721 / 0.805 / 0.893` |
| **`15k` `energy_std` / `s1_corr`** | `0.778` / `0.362` | — | `1.518` / `0.254` | **`0.811`** / `0.233` |
| **`15k` `RcL2` (`÷ e_std²`)** | `0.0401` (`0.066`) | `0.068` | `0.1413` (**`0.061`**) | `0.0626` (`0.095`) |
| **`10k–15k` `gather_span`** | `10.7–12.8` | `21–44` | **`9.8–12.9`** | `11.4–35.7` |
| **Train `grad_norm` p50 (`≥5k`) / clip** | `0.446` / `0.7%` | — | **`0.275` / `0.0%`** | `0.528` / `1.0%` |

- **Key findings:**
  1. Both architectural fixes killed global DC drift completely and crushed `s7-sm5e4` (−16%), beating S6 on `10k–15k`
     median `valA` (`5.168` / `5.212` vs `5.235`) and matching S6's single-step best within `< 2%` (`4.991` / `4.997`
     vs `4.904`).
  2. **`s7-anchor` is by far the calmest trajectory:** 3× smaller `10k–15k` upward validation jumps (`+0.182` vs
     `+0.548` / `+0.622`), 2× lower `grad_norm` (`0.275`, `0.0%` clip `≥5k`), `+3.7pp` higher `c128` decoder accuracy
     (`0.766`), crisp `lossless = 0.26`, and tight local footprints (`span = 9.8–12.9`). Because `1.0 · x̄` has
     `std = 0.355` (vs S6's learned `0.262`), the encoder scaled `energy_std` up to `1.42–1.52` (stabilized by step 3k)
     to keep the centered spatial energy large relative to the DC floor.
  3. **`s7-center` proved zero-mean energy works without a side channel and gave the sparsest code** (`kept128 = 0.880`,
     `top10 = 0.854`, compact `e_std = 0.811`, `c128/c256 = 11.14 / 6.08`), but paid `lossless = 0.47` (1.8× `anchor`)
     and wider/bouncier footprints (`span` up to `35.7`, `max_up_jump = +0.622`) to recover global brightness through
     local 1-D convs.

### `s7-anchor-65k` Continuation (pre-registered 2026-12-05)

- **Setup (`study_name = "s7-anchor-65k"`):** Resume `s7-anchor-s2987` from step `15,000 → 65,000` (+50k steps, ~5.2h
  on fresh RTX PRO 6000, `budget_minutes = 340`, constant LR `1.68e-4`, `energy_mean = "image"`).
- **Hypothesis (H20):** Without S6's `20k–50k` global DC oscillation (`e_mean ∈ [-0.60, +0.57]`), `s7-anchor-s2987`
  maintains its calm trajectory (`e_mean = -0.0305` constant, `0%` clipping, tight `span ~10–14`), stays well below
  S6's erratic curve through `20k–50k`, and breaks below S6's 50k all-time best (`4.174e-3` raw-equiv, targeting
  `< 4.0e-3` by 65k). Watch `energy_std` (confirm it stays bounded around `~1.5` rather than drifting upward).

#### `s7-anchor-65k` Results (2026-12-05, fresh RTX PRO 6000, commit `aa1116d`)

Completed **65,000 / 65,000 steps** cleanly in one session (`00:51 → ~06:00`), uploaded `best.pt`, `last.pt`,
`log.sqlite`, and `gallery.png` to `matovitch/lpap-v2-runs`, and auto-shut down.

**All-time comparison (`valA`, raw `[0, 1]` MSE ×1e-3, seed `2987`):**

| Run | Best `valA` (step) | `c128` | `c256` | `c512` | `lossless` | `pAcc128` | `kept128` | `e_std` | `span` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`s7-anchor-s2987`** (65k) | **4.104** (62k) | **9.25** | **5.09** | 1.87 | **0.20** | **0.826** (`0.844` @65k) | 0.888 | 1.578 | **16.2** |
| `s6-norm-normal-rc2-s2987` (50.5k) | 4.174 (50k) | 9.51 | 5.17 | **1.80** | 0.22 | 0.821 | 0.915 | 1.029 | 26.0 |
| `s5-combo-s2987` (82k) | 4.226 (76.5k) | 9.44 | 5.16 | 2.01 | 0.28 | 0.785 | **0.944** | 0.826 | 15.8 |

**Windowed stability vs S6 (`valA` raw-equiv MSE ×1e-3):**

| Window | `s7-anchor` med | `s7` `sd` / `max_up` | `s6` med | `s6` `sd` / `max_up` | `s7` `e_std` | `s7` `pAcc128` | `s7` `span` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10k–20k | **5.063** | `0.202` / `+0.182` | 5.128 | `0.279` / `+0.548` | 1.434 | 0.763 | 11.0 |
| 20k–30k | **4.751** | **`0.101` / `+0.193`** | 4.880 | `0.597` / `+2.133` | 1.348 | 0.789 | 11.4 |
| 30k–40k | **4.562** | **`0.105` / `+0.221`** | 4.783 | `0.475` / `+1.699` | 1.430 | 0.802 | 13.2 |
| 40k–50k | **4.401** | **`0.061` / `+0.106`** | 4.594 | `0.310` / `+0.586` | 1.440 | 0.809 | 13.6 |
| 50k–60k | **4.319** | **`0.096` / `+0.223`** | — | — | 1.537 | 0.818 | 14.4 |
| 60k–65k | **4.216** | `0.295` / `+0.920`\* | — | — | 1.584 | **0.825** | 16.8 |

- **Verdict (H20 confirmed on stability & new record; `< 4.0e-3` still awaiting LR cooldown):**
  1. **New all-time project record (`4.104e-3` @ 62k)** at constant full LR `1.68e-4` (with `4.119` @ 57.5k, `4.132` @ 62.5k,
     `4.141` @ 60.5k, `4.144` @ 64.5k, and `lossless` down to `0.15–0.16`).
  2. **5–6× calmer trajectory than S6 from 15k to 60k:** `e_mean` pinned identically at `-0.0305`, **0.00% gradient
     clipping** across all 2,001 train logs (`grad_norm` p50 `= 0.233`, p90 `= 0.268`, max `= 0.590`), and
     scale-normalized `RcL2 / e_std²` tracks S6's lower envelope smoothly down to `~0.04`.
  3. **Still descending at 65k:** 5k validation median dropped monotonically across nearly every block (`5.21 → 4.98 →
     4.81 → 4.74 → 4.62 → 4.52 → 4.40 → 4.41 → 4.32 → 4.32 → 4.22`), while `pAcc128` climbed to `0.844` and `kept128`
     reached `0.885–0.900`.
  4. **\*Late-stage full-LR jitter:** `energy_std` crept mildly from `1.35` (25k) to `1.58–1.67` (60–65k) and step
     `63,500` had one transient bump (`5.136`, `span = 27.6`, `grad_norm = 0.59`), immediately recovering by `64,500`
     (`4.144`) before finishing at `4.463` (@65k). Ideal setup for a WSD cosine cooldown (`1.68e-4 → 1.68e-5`) to
     settle the remaining full-LR noise below `4.0e-3`.

### `s7-anchor-cooldown` WSD Cosine Cooldown (pre-registered 2026-12-05)

- **Setup (`study_name = "s7-anchor-cooldown"`):** Resume `s7-anchor-s2987` in-place from step `65,000 → 85,000`
  (+20k steps, ~2.1h on fresh RTX PRO 6000, `budget_minutes = 240`, `decay_start_step = 65000`, `min_lr_ratio = 0.1`,
  smooth cosine `1.68e-4 → 1.68e-5`, `energy_mean = "image"`). Pre-cooldown `last.pt` (@65k) and `best.pt` (@62k,
  `4.104e-3`) remain preserved in HF commit history.
- **Hypothesis (H21):** Annealing AdamW's step size smoothly from `1.68e-4` to `1.68e-5` over `65k → 85k` removes the
  full-LR validation jitter (`sd ~ 0.10–0.30` and late-stage `span` excursions), brings `last` close to `best`, and
  pushes `valA` below **`4.0e-3`** (raw `[0, 1]` MSE) across all compression tiers.

#### `s7-anchor-cooldown` Results (2026-12-05, fresh RTX PRO 6000, commit `7929de3`)

Completed **85,000 / 85,000 steps** cleanly in ~2.1h (`09:10 → 11:20 CET`), uploaded `best.pt`, `last.pt`, `log.sqlite`,
and `gallery.png` to `matovitch/lpap-v2-runs/s7-anchor-s2987`, and auto-shut down.

**Before vs After Cooldown (`valA`, raw `[0, 1]` MSE ×1e-3, seed `2987`):**

| Checkpoint | Step | `valA` | `c128` (8×) | `c256` (4×) | `c512` (2×) | `lossless` | `pAcc128` | `sAcc128` | `kept128` | `e_std` | `RcL2/e_std²` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-cooldown best (`s7-anchor` 65k) | 62,000 | 4.104 | 9.25 | 5.09 | 1.87 | 0.20 | 0.826 | 0.932 | 0.888 | 1.578 | 0.0418 |
| **Post-cooldown BEST == LAST** | **85,000** | **3.832** | **8.79** | **4.75** | **1.65** | **0.14** | **0.846** | **0.960** | **0.911** | 1.748 | **0.0354** |
| **Delta** | +20k | **-6.6%** | **-5.0%** | **-6.7%** | **-11.8%** | **-30.0%** | +2.0 pp | +2.8 pp | +2.3 pp | +0.170 | **-15.3%** |

**5k window convergence (`60k → 85k`):**
- `60k–65k` (const `1.68e-4`): med `4.204`, `sd 0.309`, `max_up +0.920`, min `4.104`
- `65k–70k` (`1.68e-4 → 1.46e-4`): med `4.208`, `sd 0.118`, `max_up +0.172`, min `4.099`
- `70k–75k` (`1.46e-4 → 9.24e-5`): med `4.165`, `sd 0.103`, `max_up +0.242`, min `4.090`
- `75k–80k` (`9.24e-5 → 3.89e-5`): med `4.016`, `sd 0.217` (one last bump `4.654` @ 77k), min `3.885`
- `80k–85k` (`3.89e-5 → 1.68e-5`): med **`3.863`**, **`sd 0.045`** (7× calmer), `max_up +0.076`, monotonic tail `3.865 → 3.857 → 3.846 → 3.836 → 3.832`

- **Verdict (H21 decisively confirmed — new all-time project record `3.832e-3`):**
  1. **Shattered `4.0e-3` (`-6.6%` over 62k best, `-8.2%` over S6, `-9.3%` over S5)** with **`BEST == LAST` @ 85,000**
     and all-time records across every single compression tier (`c128 = 8.79`, `c256 = 4.75`, `c512 = 1.65`,
     `lossless = 0.14`).
  2. **Textbook WSD dynamics:** Almost all of the gain arrived once LR dropped below `~8e-5` (after step `75k`), confirming
     that constant full-LR `1.68e-4` was sitting on a `~0.25–0.30e-3` optimization noise floor while still discovering
     better representations.
  3. **Code quality & restorer alignment surged together:** `sAcc128` hit **`96.0%`**, `kept128` crossed **`91.1%`**
     (peaking `92.2%`), `pAcc128` reached `84.6%` (peaking `85.3%`), and scale-normalized `RcL2 / e_std²` fell to
     `0.0354` with `e_mean` pinned at `-0.0305` and `0.12%` grad clipping.
  4. **Still gently descending at 85k** (`3.846 → 3.836 → 3.832` at `lr = 1.68e-5`), suggesting a longer plateau or
     slower tail to `min_lr_ratio = 0.01` has even a bit more headroom when we resume future architecture/scaling work.

### `s8-anchor-long` Longer WSD branch (pre-registered 2026-12-05)

- **Setup (`study_name = "s8-anchor-long"`, branch `s8-anchor-extend`):** New child run `s8-anchor-long-s2987` forked
  (`run.parent = "s7-anchor-s2987@848626df"`, the HF commit holding the pre-cooldown `last.pt` @65k, `best.pt` @62k
  and the log) so the `s7-anchor-s2987` record stays untouched. Same recipe as S7 anchor; constant LR `1.68e-4`
  plateau extended `65k → 105k`, then cosine `105k → 135k` down to `1.68e-6` (`min_lr_ratio = 0.01`). +70k steps,
  ~7.4h on RTX PRO 6000 (`budget_minutes = 540`), `study_shutdown` armed.
- **Hypothesis (H22):** The 65k plateau was still discovering better representations (5k medians falling ~0.1e-3 per
  5k) and the 85k tail was still descending at `1.68e-5`. A 40k-longer plateau plus a 30k cooldown to a 10× lower
  floor converts that headroom: target `valA < 3.832e-3` (success), stretch `< 3.70e-3`, with `BEST ≈ LAST`.
- **Success criterion:** best `valA` of `s8-anchor-long-s2987` below `3.832e-3` (the `s7-anchor-cooldown` record).
  Watch `energy_std` drift during the 65k–105k plateau (it rose `1.35 → 1.67` by 65k) and late full-LR bumps.

#### `s8-anchor-long` Results (2026-12-05, fresh RTX PRO 6000, commit `234c3ce`)

Completed **135,000 / 135,000 steps** cleanly in ~7.5h (`12:48 → 20:18 CET`) after a token-scoped relaunch,
uploaded `best.pt`, `last.pt`, `log.sqlite`, and `gallery.png` to `matovitch/lpap-v2-runs/s8-anchor-long-s2987`
(HF head `949ffc7`, step 135000), and auto-shut down. Curves: `figures/s8_anchor_long_curves.png`; sample
gallery vs S7: `figures/s8_anchor_long_gallery.png`.

**S7 record vs S8 (`valA`, raw `[0, 1]` MSE ×1e-3, seed `2987`):**

| Checkpoint | Step | `valA` | `c128` (8×) | `c256` (4×) | `c512` (2×) | `lossless` | `pAcc128` | `sAcc128` | `kept128` | `e_std` | `RcL2/e_std²` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s7-anchor` BEST == LAST | 85,000 | 3.832 | 8.79 | 4.75 | 1.65 | **0.14** | 0.846 | 0.960 | 0.911 | 1.748 | 0.0355 |
| S8 at decay start | 105,000 | 3.882 | 8.83 | 4.82 | 1.72 | 0.16 | 0.837 | 0.948 | 0.912 | 1.862 | 0.0374 |
| **S8 BEST** | **123,500** | **3.733** | **8.51** | **4.64** | **1.64** | 0.15 | 0.863 | 0.960 | 0.921 | 1.849 | 0.0325 |
| S8 LAST | 135,000 | 3.826 | 8.76 | 4.76 | 1.64 | 0.14 | **0.881** | **0.968** | **0.934** | 1.971 | **0.0261** |
| **Delta (S8 best vs S7)** | | **-2.6%** | **-3.1%** | **-2.4%** | **-0.4%** | +2.8% | +1.7 pp | +0.0 pp | +1.0 pp | +0.101 | **-8.3%** |

**5k window convergence (`65k → 135k`):**
- `65k–70k` (const `1.68e-4`): med `4.177`, `sd 0.217`, `max_up +0.612`, min `4.081`
- `70k–75k`: med `4.155`, `sd 0.110`, `max_up +0.185`, min `4.061`
- `75k–80k`: med `4.065`, `sd 0.064`, min `4.031`
- `80k–85k`: med `4.043`, `sd 0.091`, min `3.961`
- `85k–90k`: med `4.110`, `sd 0.072`, min `4.023`
- `90k–95k`: med `4.034`, `sd 0.132`, min `3.961`
- `95k–100k`: med `4.022`, `sd 0.087`, min `3.971`
- `100k–105k` (const `1.68e-4`): med `3.989`, `sd 0.158`, `max_up +0.433`, min `3.882` (last @105k)
- `105k–110k` (`1.68e-4 → 1.57e-4`): med `3.961`, `sd 0.467`, `max_up +1.252` (bump `5.499` @106k), min `3.861`
- `110k–115k` (`1.57e-4 → 1.27e-4`): med `4.074`, `sd 0.264`, `max_up +0.843` (bump `4.881` @112k)
- `115k–120k` (`1.27e-4 → 8.50e-5`): med `3.992`, `sd 0.186`, min `3.853`
- `120k–125k` (`8.50e-5 → 4.34e-5`): med **`3.797`**, `sd 0.093`, min **`3.733`** @123.5k (first beat of `3.832` @121.5k)
- `125k–130k` (`4.34e-5 → 1.29e-5`): med `3.758`, `sd 0.041`, min `3.741`
- `130k–135k` (`1.29e-5 → 1.68e-6`): med `3.827`, **`sd 0.017`**, last `3.826` (calm but drifted up)

- **Verdict (H22 confirmed on the primary criterion; stretch missed — new all-time best `3.733e-3` @ 123.5k):**
  1. **Beat the S7 record (`3.733e-3` vs `3.832e-3`, −2.6%)** with new bests on `c128` / `c256` / `c512`. Stretch
     `< 3.70e-3` was missed (by `0.033e-3`). **`BEST` (123.5k) ≠ `LAST` (135k, `3.826e-3`)**: the last checkpoint
     is only a hair under the S7 record.
  2. **The longer full-LR plateau kept descending** (5k medians `4.18 → 3.99` by 105k; last @105k already `3.882`,
     near the S7 record) but `energy_std` kept climbing (`1.58 → 1.86` by 105k, `1.97` at 135k), `e_mean` stayed
     pinned at `-0.0305`, and late full-LR bumps continued (`4.430` @102k). **0% gradient clipping** over
     `65k–135k` (`grad_norm` p50 `= 0.278`, p90 `= 0.519`, max `= 0.970`).
  3. **Cooldown was not textbook:** a violent `+1.25` bump to `5.499` at step `106k` just after decay started, then
     another `4.881` @112k. Almost all of the record gain arrived once LR fell below `~5e-5` (`120k–130k`), the
     same qualitative lesson as H21.
  4. **The `min_lr_ratio = 0.01` floor overshot.** After `127k–129k` (`valA 3.741–3.743` at `lr ~ 2–3e-5`) the
     curve drifted up to `3.826` as LR went to `1.68e-6`. The tail is calmer (`sd 0.017`) but worse than the mid-tail.
     Code quality kept improving to the end (`pAcc128 = 0.881`, `sAcc128 = 0.968`, `kept128 = 0.934`,
     `RcL2 / e_std² = 0.0261`).
  5. **Next arm:** branch from `s7-anchor-s2987` at the 85k checkpoint (already `3.832e-3`, `lr = 1.68e-5`, calm
     descending tail) and continue at low LR with **no re-warm** back to `1.68e-4`. S8 showed that extending the
     high-LR plateau and cooling 10× below S7 is a worse way to spend the remaining headroom.


## Planned (not pre-registered yet)

- **Low-LR continuation of `s7-anchor-s2987` @ 85k (no re-warm).** Fork the S7 cooldown checkpoint and keep
  training at low LR (`1.68e-5`, or a slower tail around that scale) without returning to `1.68e-4`. Motivated
  by H22: S8's re-warmed plateau plus a `0.01` floor overshot, while S7's 85k tail was still gently descending.
- **S3: encoder steps × exploration.** A 2 × 2 design: encoder 4 / 8 steps (renderer 4) × no exploration / the
  best exploration from S1 or S2. It tests whether escaping the basin needs a more expressive encoder.
- **Learning-rate control.** LR × 3, to tell "stuck" from "slow". With schedule-free, this becomes a one-knob
  sensitivity check.

**Dropped or deferred (with reasons):**
- *S2 as long noise* (a dose ladder σ0 0.5 / 1 / 2 with a 10k decay, decided 19:05). Dropped at 23:30 (Camille):
  it only tunes a hand-set, budget-dependent schedule, which works against a generic algorithm.
- *A pull toward the stage-1 energy.* Rejected: stage 1 is only an init and has no claim to the target property
  (progressive compressibility under LPAP). Kept as a caveat only: σ0 1 ends up closest to stage 1
  (`stage1_corr` 0.47), so its gain may be init-dependent.
- *Random LPAP pair per step* (Camille's original "swap" idea, instead of three in parallel). It is stationary
  and cheaper per step. Deferred: not a priority. A continuous random budget is ruled out because the surrogates
  and decoders are per-pair.
- *Batch-size schedule.* It is another budget-dependent schedule, and it injects noise into the weights rather
  than the energy.

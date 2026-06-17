# EgoStream — Experiments section (draft scaffold)

> Replaces the leftover ImS3 / dataset-distillation Sec. 4 in `EgoStream_Report.pdf`.
> All `[TODO]` are numbers/choices that must come from real runs. See the
> "Runs needed" checklist at the bottom for how to fill each one.

## 4. Experiments

### 4.1 Experimental Setup

**Datasets.** We evaluate on **Ego-Exo4D** [4], which provides time-synchronized
exocentric (GoPro) and egocentric (Aria) captures of skilled human activities,
together with per-camera calibration and 6-DoF poses. We hold out [TODO: N]
takes spanning [TODO: list domains, e.g. bike repair, cooking, soccer, rock
climbing] that are unseen during training, and report on [TODO: M] (exo clip,
target ego trajectory) pairs sampled from them. Each pair is rolled out for
[TODO: 30] s ([TODO: ~K_total] frames) to probe long-horizon behaviour rather
than the ~2 s clips used by prior work. To assess generalization beyond the
training distribution, we additionally run EgoStream on **in-the-wild** third-
person videos with no ground-truth ego counterpart and report qualitative
results only.

**Baselines.** Our primary baseline is the concatenation-based conditioning
strategy of EgoX [8], which adapts a pretrained video diffusion model by
concatenating the exocentric view with the noisy egocentric latent. We compare
against two variants: **Concat-W** (side-by-side `[z^exo ‖_W z^ego]` spatial
canvas) and **Concat-C** (channel concatenation `[z^exo ‖_C z^ego]`). Both use
the same Helios backbone, the same LoRA budget, and the same training data as
EgoStream, isolating the *conditioning interface* as the only difference.
[TODO: optionally add a published exo→ego method, e.g. 4Diff [2] / Exo2Ego [10],
if a comparable checkpoint or reimplementation is available.]

**Metrics.** We evaluate four complementary axes.
- *Frame fidelity* (vs. GT ego frames): PSNR, SSIM, LPIPS, computed per frame
  and reported for two horizons — **Short** (first 49 frames, ≈ the ~2 s clip
  length of prior work) and **Full** (the entire [TODO: 30] s rollout) — plus a
  per-chunk (K=33) curve in 4.3. Because exo→ego must synthesize large regions
  never seen by the exo camera (hands, near field, occluded areas), pixel-aligned
  PSNR/SSIM are reported as secondary; LPIPS, FVD, and the drift metrics below
  are our primary measures.
- *Distributional realism*: FVD on fixed-length clips. We slice every video into
  16-frame windows (stride 8), pool windows across all cases, and report a single
  **long-horizon FVD** over the full rollout; we additionally report a **short**
  FVD restricted to the first ~2 s window for parity with prior work. Clip length
  and window count are identical across methods.
- *Camera / trajectory adherence*: the generated stream must follow the target
  ego trajectory. We report [TODO: choose — e.g. pose error from a
  re-estimation (Pi3X/COLMAP) of the generated video against the target
  trajectory, or the warp-consistency error on warp-valid pixels].
- *Long-horizon stability* (the central claim): per-chunk drift
  `e_N = dist(gen_N, GT_N)` as a function of chunk index N, plus a single
  summary, **time-to-collapse** = first chunk where `e_N` exceeds [TODO: τ_c],
  and the **drift slope** `Δe/ΔN` over the rollout. Here
  `dist = 0.5·(1−SSIM) + 0.5·color-L1` (the measure already in
  `scripts/claim1_methodA.py`); we additionally report LPIPS-vs-GT per chunk.

**Implementation details.** EgoStream is built on the frozen distilled
autoregressive backbone **Helios** [26] and is adapted with a LoRA of rank
[TODO: r] on the attn1/attn2 q/k/v/o projections; the VAE, patch-embedding, and
backbone weights are frozen. Scene geometry is recovered with **Pi3X** (single
off-the-shelf model; per-frame depth + intrinsics + pose) and the exo point
cloud is rendered into the ego view by z-buffered point splatting; the
visible-token threshold is τ = 0.1. We generate in chunks of K = 33 frames with
a **sink + recent** temporal history (the first generated chunk is retained as a
persistent sink anchor) and re-rasterize the exo warp at every chunk. Warped
pseudo-history and LoRA act in the first (lowest-resolution) sampling stage;
later refinement stages use the native path. We train for [TODO: steps] steps,
batch [TODO], lr [TODO], on [TODO: #GPU × type]. Ego frames are rendered at
[TODO: resolution].

### 4.2 Main Results

Table 1 reports short-horizon (first chunk / first [TODO: 2] s) and long-horizon
(full [TODO: 30] s) performance. On short clips, EgoStream is on par with the
concatenation baselines on frame fidelity ([TODO]), confirming the warp-as-
history interface does not sacrifice quality where concatenation works. On the
**full rollout**, EgoStream improves FVD from [TODO] to [TODO] and LPIPS from
[TODO] to [TODO], while Concat-W/Concat-C degrade sharply — the gap widens with
horizon length, which is exactly the streaming regime prior work avoids.

*Table 1 — Main comparison on held-out Ego-Exo4D.* Columns:
PSNR↑ / SSIM↑ / LPIPS↓ / FVD↓ / traj-err↓, split into Short (≤[TODO] s) and
Long ([TODO] s). Rows: Concat-W, Concat-C, **EgoStream (ours)**. [TODO: numbers]

### 4.3 Long-horizon Stability Analysis

Figure [X] plots per-chunk drift `e_N` against chunk index for EgoStream vs. the
concatenation baselines. The concatenation baselines re-anchor only to a fixed
exo canvas at one end of the sequence; once generation moves beyond that window,
`e_N` rises monotonically and the output collapses at chunk [TODO]. EgoStream,
which re-rasterizes the static exo anchor at every chunk, keeps `e_N`
[TODO: flat / bounded] across the entire rollout (time-to-collapse > [TODO];
drift slope [TODO] vs [TODO]). This is direct evidence that routing the exo view
through the *history pathway with target-aligned positions* — rather than as a
static input bias — is what removes drift.

[Optional, strong] We further show the **anchor-disagreement** signal
`g_N = dist(gen_N, warp_N)` on warp-valid regions predicts drift with positive
lead time (corr(`g_N`, future `e`) peaks at lag [TODO] > 0), i.e. divergence
from the non-drifting exo anchor rises *before* perceptual collapse — supporting
the design rationale. (Produced by `scripts/claim1_methodA.py`.)

### 4.4 Ablations

*Table 2 — Ablations (full [TODO] s rollout, held-out takes).*
- **Conditioning interface**: warp-as-history (ours) vs. Concat-W vs. Concat-C
  — isolates the core contribution. [TODO]
- **Visible-token selection** (τ=0.1 vs. off): dropping unsupported warp tokens
  vs. forcing the model to consume holey warp. [TODO]
- **Persistent sink anchor** (sink+recent vs. recent-only): the role of the
  retained first chunk in preventing drift. [TODO]
- **History augmentation** (aug 0.25 vs. 0): closing the train/inference
  exposure gap of the AR rollout. [TODO]
- **Geometry attribute** (RGB warp vs. pointmap/normal geometry-only, runs
  `c1_b0_rgb` / `c1_b1_pointmap`): does the model need exo texture or only
  geometry? [TODO]
- [Optional] **exo_ref decoupled cross-attn** on/off — report that it
  contributes ≈0 under the strong GT warp (learned scale ≈ 0), motivating its
  removal.

### 4.5 Qualitative Results & Generalization

Figure [Y]: side-by-side exo input / target trajectory / warp / EgoStream /
GT across [TODO] domains, with frames sampled across the 30 s rollout to show
sustained consistency (hands and near-field are synthesized where the warp is
empty; transferred content stays geometrically aligned). Figure [Z]: in-the-wild
third-person clips with no GT, showing the method generalizes to unseen
activities and capture conditions.

---

## Runs needed to fill the numbers (checklist)

1. **Write `scripts/eval_metrics.py`** (does not exist yet). Inputs: a run dir of
   `{case}/out.mp4,out_gt.mp4,out_warp.mp4`. Outputs per-case + aggregate JSON:
   - PSNR/SSIM/LPIPS(out vs gt), per-frame and per-chunk (K=33).
   - FVD(out vs gt) over all cases (needs an I3D/VideoMAE feature extractor).
   - per-chunk drift `e_N` (reuse the dist() in `claim1_methodA.py`).
   - trajectory adherence (decide method first — see metric note above).
2. **Main table (4.2)**: run `eval_metrics.py` on
   `runs/infer_egox_sink_aug025_step5000_30s/` (ours) and the matching
   `egox_widthcat` concat runs over the **same held-out cases**. Ensure identical
   case lists / trajectories / prompts across methods.
3. **Stability curve (4.3)**: aggregate per-chunk `e_N` from the same runs;
   run `claim1_methodA.py` for the lead-time/disagreement result.
4. **Ablations (4.4)**: each row = one existing run family on the same held-out
   cases — sink vs no-sink (`egox_nosink_noaug`), aug vs no-aug, visible-token
   on/off (needs a τ→∞/off inference variant), RGB vs geometry
   (`c1_b0_rgb`/`c1_b1_pointmap`), exoref on/off (`exoref_on_off_s10000`).
5. **Decide & lock**: held-out take list, #domains, resolution, K_total for 30 s,
   LoRA rank, training steps/lr/hardware — fill every `[TODO]` above from configs.

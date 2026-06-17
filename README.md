<div align="center">

# EgoStream: Streaming Exocentric-to-Egocentric Video Generation

**Generate long-horizon first-person (egocentric) video from a single third-person (exocentric) video.**

<img src="assets/egostream_pipeline.jpg" alt="EgoStream pipeline" width="100%">

</div>

---

## Overview

EgoStream synthesizes a coherent **egocentric** video that matches a target head-camera
trajectory, conditioned on a single **exocentric** video of the same scene. It bridges the
extreme exo→ego viewpoint gap by lifting the exocentric input into 3D and warping it into
the egocentric frame, then generating the final video with a pretrained video-diffusion model.

The pipeline, per autoregressive chunk:

1. **Lift** — run [Pi3](https://github.com/yyfz/Pi3) on the exocentric frames to recover per-frame depth / point geometry.
2. **Cross-view warp** — project the exocentric content into the target egocentric camera to obtain a geometric *ego prior* (a warped, partially-observed view).
3. **Condition** — combine the clean exocentric latent and the warped ego-prior latent (width-/channel-wise concatenation in latent space) and feed them to a [Helios](helios/) video-diffusion transformer fine-tuned with LoRA.
4. **Stream** — generate the video chunk-by-chunk autoregressively, with a *sink* frame and recent-history augmentation for long-horizon stability (tested to 30 s).

This repository contains the training, inference, and evaluation code for the exo→ego model,
built on top of the Helios distilled video-diffusion backbone and the Warp-as-History warp
mechanism (see [Acknowledgements](#acknowledgements)).

## Repository structure

```
EgoStream/
├── warp_as_history_rfm/      # core package: cross-view warp + streaming diffusion pipeline
│   ├── pipeline.py           #   exo→ego generation pipeline
│   ├── cross_view_warp.py    #   exo→ego geometric warp
│   ├── camera_warp.py        #   Pi3X warp renderer
│   ├── rolling_point_cloud.py, keyframe_memory.py, ego_memory.py, warp_latent.py
│   └── training/             #   LoRA training core, data loaders, exo-ego cache
├── warp_as_history/          # base Warp-as-History pipeline (single-view warp variant)
├── helios/                   # Helios video-diffusion transformer (base model)
├── scripts/
│   ├── train_exo_to_ego_lora.py        # LoRA fine-tuning entrypoint
│   ├── infer_exo_to_ego.py             # single-clip inference (one take, N chunks)
│   ├── batch_infer_exo_ego.py          # sharded batch inference over a CSV
│   ├── compute_table1_metrics_resumable.py  # image metrics: PSNR/SSIM/LPIPS/CLIP-I
│   ├── compute_fvd.py                  # video metric: FVD (I3D)
│   └── ...                             # trajectory / figure / utility scripts
├── third_party/Pi3           # Pi3 geometry estimator (git submodule)
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## Installation

```bash
git clone --recurse-submodules <your-repo-url> EgoStream
cd EgoStream

conda create -n egostream python=3.10 -y
conda activate egostream

# Install torch / torchvision matching your CUDA stack first, e.g.:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e .
```

You also need:
- **Helios distilled** weights under `checkpoints/helios-distilled/` (base video-diffusion backbone).
- **Pi3** weights for the geometry estimator (fetched via the `third_party/Pi3` submodule).
- For evaluation: `lpips`, `pytorch-fid`, `cd-fvd`, and `transformers` (CLIP); VBench in a separate env for temporal metrics.

## Data format

Each dataset is a CSV with one row per (take, exo-camera, window):

| column | meaning |
|---|---|
| `take_name`   | scene/take identifier |
| `ego_video`   | path to the GT egocentric video (training target / eval reference) |
| `exo_video`   | path to the exocentric input video |
| `traj_dir`    | directory with the egocentric camera trajectory / calibration |
| `cam_uid`     | exocentric camera id |
| `cam_rank`    | camera ranking weight (training) |
| `prompt`      | text prompt for the diffusion model |
| `coverage`    | warp coverage statistic (optional, for filtering) |
| `frame_start` | start frame offset into the source videos |

## Training

```bash
torchrun --nproc_per_node=4 scripts/train_exo_to_ego_lora.py \
    --prompt_csv  data/training/train.csv \
    --base_model_path checkpoints/helios-distilled \
    --output_dir  runs/exo_to_ego_lora \
    --max_steps 5000 --lora_rank 128 --lora_alpha 128 \
    --lora_target_modules "attn1.to_q,attn1.to_k,attn1.to_v,attn1.to_out.0,attn2.to_q,attn2.to_k,attn2.to_v,attn2.to_out.0" \
    --height 384 --width 640 --num_frames 33 \
    --lr 1e-4 --warmup_steps 200 --gradient_checkpointing \
    --use_sink --recent_aug_strength 0.25 --warp_mode gt \
    --cam_rank_weight 2.0 --max_sequence_length 1024 \
    --save_every 1000 --tensorboard
```

Key options: `--use_sink` + `--recent_aug_strength` enable the streaming-stability terms;
`--warp_mode gt` uses the ground-truth ego trajectory for the cross-view warp; `--resume_from`
auto-resumes from a checkpoint.

## Inference

**Single take** (chunked autoregressive generation; `--num_chunks 15` ≈ 30 s at 16 fps):

```bash
python scripts/infer_exo_to_ego.py \
    --exo_video <exo.mp4> --ego_video <ego.mp4> --traj_dir <traj> --cam_uid cam01 \
    --lora_path runs/exo_to_ego_lora/lora_step5000.pt \
    --use_sink --warp_mode gt --num_chunks 15 --max_sequence_length 1024 \
    --out runs/infer/out.mp4
```

Outputs `out.mp4` (generated ego), `out_warp.mp4` (warp conditioning), `out_gt.mp4` (GT ego).

**Batch / multi-GPU** (shard a CSV across GPUs):

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/batch_infer_exo_ego.py \
    --csv data/training/test.csv \
    --lora_path runs/exo_to_ego_lora/lora_step5000.pt \
    --out_root runs/infer_test \
    --num_chunks 15 --shard 0 --n_shards 4 --skip_existing \
    --use_sink --warp_mode gt --max_sequence_length 1024
```

`--skip_existing` makes batch runs resumable across preemption. Custom camera trajectories
(arc sweeps, continuous turns, panoramas) can be generated with `scripts/generate_custom_traj.py`
and passed via `--custom_traj`.

## Evaluation

**Image fidelity** (PSNR / SSIM / LPIPS / CLIP-I), pooled over all evaluated frames:

```bash
python scripts/compute_table1_metrics_resumable.py \
    --root runs/infer_test --gen out.mp4 --gt out_gt.mp4 \
    --skip_frames 9 --n_frames 999 --clip_i
```

`--skip_frames 9` drops the GT-conditioned anchor + early influenced frames; `--n_frames 999`
evaluates the full clip. The script caches per-take results so it resumes after interruption.

**Video quality**:
- **FVD** (I3D, via `cd-fvd`): `python scripts/compute_fvd.py --gen_dir <gen> --gt_dir <gt>`
- **Temporal Flickering / Motion Smoothness / Dynamic Degree**: [VBench](https://github.com/Vchitect/VBench) in custom-input mode over the generated clips.

## Acknowledgements

EgoStream builds on:
- **[Helios](helios/)** — the distilled video-diffusion transformer used as the generative backbone.
- **Warp-as-History** (Wang & He) — the warp-as-conditioning mechanism this work adapts to the exo→ego streaming setting.
- **[Pi3](https://github.com/yyfz/Pi3)** — feed-forward geometry estimation for the cross-view warp.

## License

See [LICENSE](LICENSE).

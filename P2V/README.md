# Pose-to-Video (Pix2Pix GAN)

A conditional GAN (Pix2Pix-style, image-to-image translation) that generates realistic human sign-language video frames from a rendered 2D skeleton/pose input. The pipeline goes: **video → MediaPipe pose/hand/face keypoints → normalized pose vectors → rendered skeleton frames → GAN inference/training**.

This is stage 2 of the full pipeline. Stage 1, text/gloss → pose, lives in [`../G2P/`](../G2P/README.md); its predicted `.skels` output is the pose data this stage's inference step consumes (hand-off is manual for now, see the root [README](../README.md)).

## Repository structure

```
preprocessing/   Turns raw sign-language videos into GAN-ready (human | skeleton) image pairs
training/        Trains the generator/discriminator from scratch on prepared image pairs
inference/       Runs a trained generator on new pose data and evaluates outputs (SSIM/PSNR, videos)
```

`preprocessing/` output feeds both `training/` and `inference/`: run it once over your full video set to produce `data/merged/` image pairs, then split those into train/val (for `training/`) and test (for `inference/`) sets. `preprocessing/` and `inference/` share a common `data/` directory layout at each stage's working directory (not committed; see `.gitignore`). `training/` and `inference/` each have their own `config.py`, since they're run independently (train once, then copy the resulting checkpoint into `inference/`).

## Setup

```bash
cd P2V
python -m venv venv && source venv/bin/activate   # or your preferred env manager
pip install -r requirements.txt
```

Requires Python 3.9+ and, for GPU training/inference, a CUDA-enabled PyTorch build (install `torch`/`torchvision` from the appropriate index for your CUDA version before running `pip install -r requirements.txt`, or edit the requirement afterward).

## 1. Preprocessing (`preprocessing/`)

Converts a folder of raw `.mp4`/`.avi`/`.mov`/`.mkv`/`.flv` videos into the side-by-side (human | skeleton) images the GAN consumes. Each script's default paths point at a local `data/...` layout: edit the constants at the top of each script (or the `__main__` block) to point at your own video folder before running.

| Step | Script | Input → Output |
|---|---|---|
| 1 | `1.frame_extraction.py` | source videos → `data/frames/{video}/{video}_frameNNNNNN.png` (every frame) |
| 2 | `2.keypoint_extraction.py` | source videos → `data/keypoints/{video}/NNNNNNNNNNNN_keypoints.json` (MediaPipe Holistic: pose + both hands + face, OpenPose-style JSON) |
| 3 | `3.keypoints_normalization.py` | keypoint JSONs → `data/normalized/test.skels` + `test.files` (neck-relative, 534-dim pose vector per frame) |
| 4 | `4.draw_keypoints.py` | `.skels`/`.files` → `data/pose_videos/{video}.mp4` (skeleton rendered as a video) |
| 5 | `1.frame_extraction.py` (reused, second path block) | skeleton videos → `data/poses/{video}/{video}_frameNNNNNN.png` |
| 6 | `merge_skeleton_and_human_video_frames.py` | `data/frames/` + `data/poses/` → `data/merged/{video}/*.png` (**final GAN input**, human frame on the left, skeleton on the right) |

Note: `1.frame_extraction.py` is intentionally reused for both step 1 (raw video → frames) and step 5 (skeleton video → pose frames): its `__main__` block has both path pairs, with the one you need active and the other commented out. Swap them between runs.

Cropping (`5.crop_images.py`, `cropping.py` from earlier iterations) is **not required**: the GAN handles arbitrary input resolution internally via a resize transform in `config.py` (`IMAGE_HEIGHT`/`IMAGE_WIDTH`), so those scripts aren't included here.

## 2. Training (`training/`)

```bash
cd training
python train.py
```

Edit `config.py` first: `TRAIN_DIR` / `VAL_DIR` should point at folders of `data/merged`-style (human | skeleton) PNGs, and set `LR_GEN` / `LR_DISC` / `NUM_EPOCHS` / `L1_LAMBDA` / `BATCH_SIZE` as needed. Set `LOAD_MODEL = True` to resume from `CHECKPOINT_GEN`/`CHECKPOINT_DISC` if present.

Training recipe: LSGAN loss, spectral-normalized PatchGAN discriminator, gradient clipping on both networks, two generator updates per discriminator step. Outputs:
- `checkpoints/`: periodic + best-by-(SSIM+PSNR) generator/discriminator checkpoints
- `loss_logs/loss_history.csv`, `loss_logs/training_time.txt`
- `evaluation/`: sample generated frames per epoch
- `loss_plots/`: loss curve plots every 10 epochs

## 3. Inference (`inference/`)

```bash
cd inference
python test.py
```

Edit `config.py` first: `TEST_DIR` should point at a `data/merged`-style folder (one subfolder per video), and `CHECKPOINT_GEN` should point at a trained generator checkpoint: **copy the checkpoint produced by `training/` into place manually** (e.g. into `inference/models/gen.pth.tar`, the default path), since the two stages don't share a checkpoint directory automatically.

For each video, `test.py` generates frames, reconstructs a side-by-side (label vs. generated) video and a generated-only video, computes per-frame SSIM/PSNR, optionally categorizes frames into best/average/worst by quality (`ENABLE_IMAGE_CATEGORIZATION`), optionally computes hand-region SSIM/PSNR against OpenPose-style JSONs (`ENABLE_HAND_METRICS`), and reports computational cost (parameter count, FLOPs if `torchinfo`/`thop` is installed, CPU/GPU latency and FPS) via `REPORT_COMPUTATIONAL_METRICS`.

## Citation

<!-- FILL BEFORE RESUBMISSION: author list and order must match the PeerJ submission
     system exactly, and cannot be corrected after acceptance. Add the DOI on
     publication. -->

```bibtex
@article{psl_diffusion_gan_2026,
  title   = {Advancing low-resource Pakistan sign language production with a
             diffusion-GAN framework for word-level generation},
  author  = {AUTHOR LIST FILL},
  journal = {PeerJ Computer Science},
  year    = {2026},
  doi     = {DOI FILL}
}
```

## License

MIT, see [../LICENSE](../LICENSE). Copyright (c) Center for Language Engineering (CLE).

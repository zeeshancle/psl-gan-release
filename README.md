# Pakistan Sign Language Production Pipeline (Text to Pose to Video)

Reference implementation for the paper *"Advancing low-resource Pakistan sign language
production with a diffusion-GAN framework for word-level generation"*
(see [Citations](#citations); DOI added on publication).

## Description

This repository contains the full code for a two-stage Pakistan Sign Language (PSL)
production system that turns a written word into a video of a human signer producing
that sign. The two stages are trained and run separately:

- **[`G2P/`](G2P/README.md), gloss/text to pose.** A diffusion transformer
  ([Sign-IDD](https://arxiv.org/abs/2412.13609), adapted) that generates a skeleton pose
  sequence from gloss or text input. Each generated frame is a 534-dimensional joint
  vector (body, both hands, and face).
- **[`P2V/`](P2V/README.md), pose to video.** A Pix2Pix-style conditional GAN that
  renders photorealistic signer frames from a rasterized 2D skeleton image.

The two stages are deliberately not fused into a single executable pipeline: they require
mutually incompatible Python environments (see [Requirements](#requirements)), and the
hand-off between them is a file on disk. Running the system end to end therefore means
running stage 1, rendering its output to skeleton frames, then running stage 2. The exact
commands are in [Usage Instructions](#usage-instructions).

## Dataset Information

The system is trained and evaluated on a purpose-built word-level PSL video corpus. Each
sample is one video clip of a signer producing a single PSL word, paired with the written
form of that word; the naming convention the code expects (`Sister_02.mp4` against a
`SENTENCE_NAME,SENTENCE` row of `Sister_02,Sister`) allows several recorded takes per word.

<!-- FILL BEFORE RESUBMISSION: the numbers below must match the manuscript exactly. -->
| Property | Value |
|---|---|
| Distinct PSL words | `FILL` |
| Signers | `FILL` |
| Clips per word | `FILL` |
| Total clips | `FILL` |
| Resolution / frame rate | `FILL` |
| Recording setup | `FILL` |
| Split sizes (train / dev / test) | `FILL` |

The corpus is **not** distributed inside this git repository, both because of its size and
because it consists of video recordings of identifiable human participants. It is
distributed as a separate archived deposit with its own DOI, listed under Data
availability below, released under the terms of the consent given by the participants.

### Data format used by the code

Both stages consume pose data in the same intermediate format, so a dataset prepared for
one can be reused by the other:

- `*.skels`: one line per video, whitespace-separated floats, 535 values per frame (534
  joint coordinates plus a frame-index counter).
- `*.gloss`: one line per video, the target token sequence.
- `*.files`: one line per video, the sample name.

`G2P/preprocessing/` produces these from raw video via MediaPipe;
`P2V/preprocessing/3.keypoints_normalization.py` produces the same 534-dimensional
vectors independently for the GAN's own preprocessing path.

### Data availability

<!-- FILL BEFORE RESUBMISSION: replace with the real DOIs once the deposits exist. -->
- Video corpus and evaluation data: `DOI FILL`
- This code: `DOI FILL` (archived release of this repository)

## Code Information

```
G2P/                 Stage 1: gloss/text to pose (diffusion transformer)
  preprocessing/       Raw video and CSV to .skels/.gloss/.files pose data (CLE code)
  training/            The Sign-IDD model, unmodified from upstream, plus the train|test
                       entry point and all runtime I/O
  inference/           Test-time postprocessing: DTW-score classification, CSV generation
  requirements.txt     Pinned environment for this stage only
  LICENSE.md           Sign-IDD's own MIT license (third-party code)

P2V/                 Stage 2: pose to video (conditional GAN)
  preprocessing/       Raw videos to (human | skeleton) paired training images
  training/            Trains the generator and discriminator from scratch
  inference/           Runs a trained generator, computes SSIM/PSNR, writes videos
  requirements.txt     Environment for this stage only

CITATION.cff         Machine-readable citation metadata
CONTRIBUTING.md       How to report issues and which files not to modify
LICENSE              CLE MIT license, covers P2V/
```

Two points a reader should know before reading the code:

- **`G2P/training/` mirrors upstream Sign-IDD byte for byte**, with the single exception of
  `__main__.py`, the entry point, which was modified to also drive preprocessing. All other
  CLE-authored code for stage 1 lives in `G2P/preprocessing/` and `G2P/inference/` and is
  imported by `__main__.py` through `sys.path`, not through a package install. This keeps
  the boundary between third-party and original code visible at the directory level.
- **One-off scripts with hardcoded local paths were excluded** from both stages rather than
  shipped in a non-working state. Each stage README lists exactly what was left out.

Known limitations of the implementation are documented in each stage README rather than
omitted; see [`G2P/README.md`](G2P/README.md#implementation-notes-and-known-limitations).

## Usage Instructions

Full instructions, including data placement and every configuration option, are in the two
stage READMEs. The minimum end-to-end path is:

**Stage 1, generate pose sequences from words.**

```bash
cd G2P
python -m venv venv; source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cd training
python __main__.py train ./Configs/Sign-IDD.yaml
python __main__.py test ./Configs/Sign-IDD.yaml
```

This writes predicted skeleton sequences to `G2P/training/Models/Base/phoenix14t.skels.test`
and DTW scores to `Models/Base/test_videos/test_dtw.txt`.

**Hand-off, rasterize the predicted poses.** Copy the predicted `.skels` (and its matching
`.files`) into `P2V/preprocessing/data/normalized/`, then render them to skeleton video:

```bash
cd P2V/preprocessing
python 4.draw_keypoints.py
```

**Stage 2, render video frames from poses.** In a separate environment:

```bash
cd P2V
python -m venv venv; source venv/bin/activate
pip install -r requirements.txt
cd training
python train.py          # edit config.py first
cd ../inference
python test.py           # edit config.py first, point CHECKPOINT_GEN at the trained generator
```

`inference/test.py` writes generated frames, side-by-side comparison videos, and per-frame
SSIM/PSNR for each test video.

Both stages read their settings from files rather than command-line flags:
`G2P/training/Configs/Sign-IDD.yaml` for stage 1, and separate `config.py` files in
`P2V/training/` and `P2V/inference/` for stage 2. Read those before the first run.

## Requirements

Each stage has its own `requirements.txt` and needs its own virtual environment. They
cannot share one.

The `G2P/` Python range below is the intersection implied by its pins (`torch==1.7.1` caps
at 3.9, `mediapipe==0.10.9` requires 3.8 or newer) rather than a range that has been
verified by installation; see the note after the table.

| | `G2P/` | `P2V/` |
|---|---|---|
| Python | 3.8 or 3.9 | 3.9 or newer |
| PyTorch | `torch==1.7.1`, `torchvision==0.8.2` | current release |
| Other key deps | `torchtext==0.8.1`, spaCy `en_core_web_sm`, MediaPipe | MediaPipe, albumentations, OpenCV, scikit-image |
| GPU | recommended for training | recommended for training |

The old PyTorch pin in `G2P/` is a hard constraint, not an oversight. Upstream Sign-IDD's
`data.py` and `training.py` use the legacy `torchtext.data` API (`Field`, `BucketIterator`)
via `from torchtext import data`. That top-level API moved to `torchtext.legacy` in
torchtext 0.9 and was removed in 0.12, so no modern torch has a compatible torchtext for
this code as written. Upgrading would require porting `data.py` off torchtext, which would
mean modifying upstream model code this repository deliberately leaves untouched. If
`torch==1.7.1` has no wheel for your CUDA version, pick the nearest matched pair from the
[torchtext compatibility table](https://github.com/pytorch/text#installation) rather than
bumping `torch` alone. These pins have not yet been installed and exercised end to end on a
GPU machine, so treat the `G2P/` environment specification as unverified.

## Methodology

The processing chain, in the order the code executes it:

1. **Keypoint extraction.** MediaPipe Holistic extracts pose, both hands, and face
   landmarks per frame from each raw PSL video
   (`G2P/preprocessing/preprocess_rawdata.py`, `P2V/preprocessing/2.keypoint_extraction.py`).
2. **Normalization.** Landmarks are made neck-relative and scaled, and a fixed joint
   selection (8 body, 21 per hand, 128 face) is flattened to a 534-dimensional vector per
   frame, with a frame-index counter appended
   (`G2P/preprocessing/generate_pose_files.py`, `P2V/preprocessing/3.keypoints_normalization.py`).
3. **Target preparation.** Written words are lowercased, stripped of punctuation,
   lemmatized with spaCy, and stopword-filtered into gloss targets; a source vocabulary is
   built from the same CSVs (`G2P/preprocessing/`).
4. **Pose generation (diffusion).** The adapted Sign-IDD transformer is trained to denoise
   a pose sequence conditioned on the source token sequence. Checkpoint selection uses DTW
   distance on the dev split (`G2P/training/`).
5. **Pose rasterization.** Predicted joint vectors are drawn as a skeleton video, then
   split back into frames (`P2V/preprocessing/4.draw_keypoints.py`, `1.frame_extraction.py`).
6. **Video synthesis (GAN).** A Pix2Pix-style conditional GAN is trained on
   (human frame | skeleton frame) pairs using LSGAN loss, a spectral-normalized PatchGAN
   discriminator, gradient clipping on both networks, and two generator updates per
   discriminator step (`P2V/training/train.py`).
7. **Evaluation.** DTW distance for generated poses, and per-frame SSIM and PSNR (with an
   optional hand-region variant) for generated video, plus parameter count, FLOPs, and
   latency (`G2P/inference/`, `P2V/inference/test.py`).

Model architecture, hyperparameters, and the quantitative results are described in the
paper; this repository is the implementation those results were produced with.

## Citations

<!-- FILL BEFORE RESUBMISSION: author list and order must match the PeerJ submission
     system exactly, and cannot be corrected after acceptance. Add volume/pages/DOI on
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

Stage 1 adapts Sign-IDD, which should be cited alongside this work:

```bibtex
@inproceedings{tang2025sign,
  title={Sign-IDD: Iconicity Disentangled Diffusion for Sign Language Production},
  author={Tang, Shengeng and He, Jiayi and Guo, Dan and Wei, Yanyan and Li, Feng and
          Hong, Richang},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={39},
  number={7},
  pages={7266--7274},
  year={2025}
}
```

## License and Contribution Guidelines

This repository has two licenses, because stage 1 incorporates third-party code:

- **[`LICENSE`](LICENSE)** (MIT, Copyright (c) Center for Language Engineering) covers the
  repository root and all of **`P2V/`**.
- **[`G2P/LICENSE.md`](G2P/LICENSE.md)** (MIT, Copyright (c) 2025 Jiayi He) covers
  **`G2P/`**, as required by the original Sign-IDD license. CLE's additions within `G2P/`
  (`preprocessing/`, `inference/`, and `training/__main__.py`) are released under the same
  MIT terms.

Both licenses are MIT, so reuse conditions are identical; the split exists to preserve
upstream attribution.

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report a problem and which files should
not be modified in place.

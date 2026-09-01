# Pakistan Sign Language Production Pipeline (Text to Pose to Video)

Reference implementation for the paper *"Advancing low-resource Pakistan sign language
production with a diffusion-GAN framework for word-level generation"*, PeerJ Computer
Science.

## Description

A two-stage system that turns a written PSL word into a video of a human signer producing
that sign:

- **[`G2P/`](G2P/README.md)** — gloss to pose. A diffusion transformer
  ([Sign-IDD](https://arxiv.org/abs/2412.13609), adapted) generating a skeleton pose
  sequence from gloss input. Each frame is a 534-dimensional joint vector covering body,
  both hands, and face.
- **[`P2V/`](P2V/README.md)** — pose to video. A Pix2Pix-style conditional GAN rendering
  photorealistic signer frames from a rasterized 2D skeleton.

The two stages are not fused into one executable pipeline: they need mutually incompatible
Python environments, and the hand-off between them is a file on disk.

## Dataset Information

A purpose-built word-level PSL video corpus. Each sample is one clip of a signer producing
a single PSL word, paired with the written form of that word.

| Property | Value |
|---|---|
| Distinct PSL words | 580 in the corpus; **218** in the subset used for every reported result |
| Signers | 2 in the corpus, one per participating institution; **1** in the 218-word subset |
| Clips per word | 3 recorded repetitions |
| Total clips | 1,740 |
| Resolution / frame rate | 1920 x 1080, 120 fps |
| Recording setup | Studio, static green background, uniform illumination, fixed frontal camera ~3 m from the signer, uniform attire across sessions |
| Annotated sentences | 648, reserved for future work and not used in the reported experiments |
| Semantic categories | 7 |
| Annotation tool | ELAN v7.0 |

**Evaluation split.** Repetition-based, not vocabulary-based. The gloss inventory is
identical across training and evaluation; held-out data consists of different recorded
repetitions of the same words. The 218-word G2P model trains on one repetition and is
evaluated on another repetition of the same words; an earlier configuration trains on two
and evaluates on the third. P2V trains on keyframes from the full 218-word set and is
evaluated on frames held out from that pool. This tests reproduction of a learned sign
across intra-signer variation, not generalisation to unseen glosses.

**Data format.** Both stages use the same intermediate format, one line per video:
`*.skels` (535 floats per frame — 534 joint coordinates plus a frame-index counter),
`*.gloss` (target token sequence), `*.files` (sample name).

### Third-party datasets — not redistributed

| Dataset | Used for | Licence |
|---|---|---|
| [How2Sign](https://how2sign.github.io/) | G2P sentence-level validation; P2V stabilisation ablation | CC BY-NC 4.0, research use only |
| [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) | G2P word-level transfer validation | Microsoft Research licence, research use only |

Neither licence permits the redistribution this repository's licence assumes, so no
frames, clips, or derived keypoints from either corpus are included here. Download them
from source under their own terms; the identifier and split lists used in the paper are in
`splits/`, so the exact subsets can be reconstructed.

### Data availability

| Resource | Location |
|---|---|
| This code | `DOI FILL` — archived release of this repository |
| Analysis data | Supplemental file with the article: per-sample DTW, SSIM and PSNR for every reported configuration, and the raw subjective-evaluation ratings behind the reported means of 4.13, 3.56, 4.08 and 3.87 |
| PSL video corpus | Available from the Center for Language Engineering on request under a data use agreement |

The corpus was collected under ethics approval **ORIC/GIC/307** (28 August 2025) from the
Institutional Review Board Committee, University of Engineering and Technology, Lahore.
Written informed consent was obtained from every signer before recording. Because the
recordings show identifiable individuals and that consent does not extend to open
redistribution, the corpus is released under controlled access; requests go to
`najm.sehar@kics.edu.pk`. The analysis data contains no identifying content, so the
paper's statistics can be checked without corpus access.

## Code Information

```
G2P/                Stage 1 — gloss to pose (diffusion transformer)
  preprocessing/      Raw video and CSV to .skels/.gloss/.files pose data
  training/           Sign-IDD model plus the train|test entry point
  inference/          DTW-score classification, CSV generation
  requirements.txt    Environment for this stage only
  LICENSE.md          Sign-IDD's own MIT licence (third-party code)

P2V/                Stage 2 — pose to video (conditional GAN)
  preprocessing/      Raw videos to (human | skeleton) paired training images
  training/           Trains generator and discriminator from scratch
  inference/          Runs a trained generator, computes SSIM/PSNR, writes videos
  requirements.txt    Environment for this stage only

splits/             Sample identifiers and split lists, including for the third-party
                    corpora, which are not redistributed here
CITATION.cff        Machine-readable citation metadata
CONTRIBUTING.md     How to report issues and which files not to modify
LICENSE             CLE MIT licence, covers P2V/
```

`G2P/training/` mirrors upstream Sign-IDD byte for byte except `__main__.py`, which was
modified to also drive preprocessing. All CLE-authored stage-1 code lives in
`G2P/preprocessing/` and `G2P/inference/`, imported through `sys.path` rather than a
package install, which keeps the boundary between third-party and original code visible at
the directory level. One-off scripts with hardcoded local paths were excluded rather than
shipped broken; each stage README lists what was left out, along with known limitations.

## Usage Instructions

Full detail is in the two stage READMEs. Minimum end-to-end path:

**Stage 1 — words to poses.**

```bash
cd G2P
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cd training
python __main__.py train ./Configs/Sign-IDD.yaml
python __main__.py test  ./Configs/Sign-IDD.yaml
```

Writes predicted skeleton sequences to `Models/Base/phoenix14t.skels.test` and DTW scores
to `Models/Base/test_videos/test_dtw.txt`.

**Hand-off — rasterize the predicted poses.** Copy the predicted `.skels` and its matching
`.files` into `P2V/preprocessing/data/normalized/`, then:

```bash
cd P2V/preprocessing
python 4.draw_keypoints.py
```

**Stage 2 — poses to video.** In a separate environment:

```bash
cd P2V
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cd training    && python train.py   # edit config.py first
cd ../inference && python test.py   # edit config.py, set CHECKPOINT_GEN
```

`inference/test.py` writes generated frames, side-by-side comparison videos, and per-frame
SSIM/PSNR for each test video.

Both stages read settings from files, not command-line flags:
`G2P/training/Configs/Sign-IDD.yaml`, and separate `config.py` files in `P2V/training/`
and `P2V/inference/`. Read those before the first run.

## Requirements

Each stage needs its own virtual environment; they cannot share one.

| | `G2P/` | `P2V/` |
|---|---|---|
| Python | 3.8 or 3.9 | 3.9 or newer |
| PyTorch | `torch==1.7.1`, `torchvision==0.8.2` | current release |
| Other key deps | `torchtext==0.8.1`, spaCy `en_core_web_sm`, MediaPipe | MediaPipe, albumentations, OpenCV, scikit-image |
| GPU | recommended for training | recommended for training |

The old torch pin in `G2P/` is a hard constraint. Upstream Sign-IDD uses the legacy
`torchtext.data` API, which moved to `torchtext.legacy` in torchtext 0.9 and was removed in
0.12, so no modern torch has a compatible torchtext for this code as written. If
`torch==1.7.1` has no wheel for your CUDA version, choose a matched pair from the
[torchtext compatibility table](https://github.com/pytorch/text#installation) rather than
bumping torch alone. The `G2P/` Python range is the intersection implied by these pins and
has not been verified by installation.

**Hardware and runtime.** Published results came from a workstation with dual NVIDIA
GeForce RTX 3060 GPUs (12 GB each), an Intel Xeon Silver 4208 and 5.5 TB storage on Ubuntu
24.04, and from an HPC node with an A100-PCIe-40GB.

| Stage | Hardware | Runtime |
|---|---|---|
| G2P, 218 words, 20,000 epochs | dual RTX 3060 | 19 h 19 min |
| P2V, 1024 x 512, 200 epochs | A100-PCIe-40GB | 5 d 8 h 30 min |

The trained P2V generator has 54.41 M parameters and 14.9 ms per-frame inference latency
on the A100. Training at 1024 x 512 on 12 GB cards is not advised; reduce the resolution in
`config.py` first.

## Methodology

1. **Keypoint extraction** — MediaPipe Holistic extracts pose, both hands and face
   landmarks per frame from each raw video.
2. **Normalization** — landmarks made neck-relative and scaled; 8 body, 21 per hand and
   128 face joints flattened to 534 dimensions plus a frame counter.
3. **Redundancy removal** — at 120 fps consecutive frames are near-duplicates. Frames
   above 0.95 keypoint similarity are clustered; G2P keeps 20 per cluster within each
   video, P2V 10 per cluster globally across all videos.
4. **Target preparation** — words lowercased, depunctuated, lemmatized with spaCy and
   stopword-filtered into gloss targets.
5. **Pose generation** — the adapted Sign-IDD transformer denoises a pose sequence
   conditioned on the token sequence; checkpoints selected by dev-split DTW.
6. **Rasterization** — predicted joint vectors drawn as skeleton video, then split to
   frames.
7. **Video synthesis** — Pix2Pix-style cGAN on (human | skeleton) pairs with LSGAN loss, a
   spectral-normalized PatchGAN discriminator, gradient clipping on both networks, and two
   generator updates per discriminator step.
8. **Evaluation** — DTW for generated poses; per-frame SSIM and PSNR for generated video,
   plus parameter count, FLOPs and latency.

Architecture, hyperparameters and quantitative results are in the paper; this repository is
the implementation those results were produced with.

## Citations

<!-- FILL: verify author list and order against the PeerJ submission system, which is
     authoritative and locks at acceptance. Add volume, pages and DOI on publication. -->

```bibtex
@article{sehar2026psl,
  title    = {Advancing low-resource Pakistan sign language production with a
              diffusion-GAN framework for word-level generation},
  author   = {Sehar, Najm Ul and Javed, Zeeshan and Ahmad, Zaeem and
              Sajid, Maham and Rauf, Sahar and {Qurat Ul Ain} and Shams, Sana},
  journal  = {PeerJ Computer Science},
  year     = {2026},
  doi      = {DOI FILL}
}
```

Stage 1 adapts Sign-IDD, which should be cited alongside this work:

```bibtex
@inproceedings{tang2025sign,
  title     = {Sign-IDD: Iconicity Disentangled Diffusion for Sign Language Production},
  author    = {Tang, Shengeng and He, Jiayi and Guo, Dan and Wei, Yanyan and
               Li, Feng and Hong, Richang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {39},
  number    = {7},
  pages     = {7266--7274},
  year      = {2025}
}
```

If you use the validation or ablation experiments, cite How2Sign (Duarte et al., CVPR 2021)
and ASL Citizen (Desai et al., NeurIPS 2023) as well.

## License and Contribution Guidelines

Two licences, because stage 1 incorporates third-party code:

- **[`LICENSE`](LICENSE)** — MIT, Copyright (c) Center for Language Engineering. Covers the
  repository root and all of `P2V/`.
- **[`G2P/LICENSE.md`](G2P/LICENSE.md)** — MIT, Copyright (c) 2025 Jiayi He. Covers `G2P/`,
  as required by the original Sign-IDD licence. CLE's additions within `G2P/` are released
  under the same terms.

Both are MIT, so reuse conditions are identical; the split preserves upstream attribution.
Neither licence extends to the How2Sign or ASL Citizen corpora, or to the PSL video corpus.

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report a problem and which files should
not be modified in place.

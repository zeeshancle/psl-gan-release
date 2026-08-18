# Sign Language Production Pipeline (Text → Pose → Video)

An end-to-end sign language production pipeline: **gloss/text → skeleton pose sequence → rendered sign-language video**, in two stages, each in its own top-level folder with its own setup/license.

- **[`G2P/`](G2P/README.md)** — gloss/text-to-pose: a diffusion transformer ([Sign-IDD](https://arxiv.org/abs/2412.13609), adapted) that generates a skeleton pose sequence from gloss/text input.
- **[`P2V/`](P2V/README.md)** — pose-to-video: a conditional GAN (Pix2Pix-style) that generates realistic human sign-language video frames from a rendered 2D skeleton/pose input.

This repository accompanies our paper. <!-- TODO: add paper title, authors, venue, and DOI/arXiv link -->

`G2P/` and `P2V/` are separate Python environments (different, incompatible pinned dependencies — each has its own `requirements.txt`) and aren't wired to feed one into the other automatically yet; the hand-off is manual for now: take `G2P/`'s predicted `.skels` output and feed it into `P2V/preprocessing/`'s skeleton-rendering step (`4.draw_keypoints.py`) to continue into the GAN pipeline.

For setup, data placement, training, and inference instructions, see each stage's own README:

- [`G2P/README.md`](G2P/README.md)
- [`P2V/README.md`](P2V/README.md)

## Citation

<!-- TODO: fill in once the paper is published -->
```bibtex
@article{TODO,
  title   = {TODO},
  author  = {TODO},
  journal = {TODO},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). Copyright (c) Center for Language Engineering (CLE). This covers `P2V/`. `G2P/` incorporates third-party code (Sign-IDD, Copyright (c) 2025 Jiayi He) and keeps its own [LICENSE](G2P/LICENSE.md).

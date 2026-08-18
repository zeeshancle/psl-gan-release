# Gloss/Text-to-Pose Generation (Sign-IDD)

Generates a skeleton pose sequence from gloss/text input. This is stage 1 of the full pipeline: **gloss/text → pose (this folder) → video** (see [`../P2V/`](../P2V/README.md) for stage 2, pose-to-video).

This is an adaptation of [Sign-IDD](https://arxiv.org/abs/2412.13609) (Tang et al., AAAI 2025), a diffusion transformer that maps a source token sequence (gloss or text) to a 534-dimensional per-frame skeleton vector.

## Repository structure

```
preprocessing/   Raw video/CSV → .skels/.gloss/.files pose data (CLE's own code)
training/        The Sign-IDD model itself, unmodified from upstream, plus the train|test entry point
inference/       Test-time postprocessing: DTW-score classification, Phoenix-style CSV generation (CLE's own code)
```

This split doesn't mirror `P2V/`'s exactly, because Sign-IDD's train and test modes aren't separable the way the GAN's are: they share the same model class, vocabulary, and config, and both run through one entry point (`training/__main__.py train|test`, matching [upstream Sign-IDD's own usage](https://arxiv.org/abs/2412.13609)) rather than two independent scripts with their own checkpoints. So:

- **`training/`** holds every upstream Sign-IDD file **unmodified** (`model.py`, `training.py`, `data.py`, `vocabulary.py`, `constants.py`, `batch.py`, `builders.py`, `loss.py`, `helpers.py`, `initialization.py`, `embeddings.py`, `encoder.py`, `transformer_layers.py`, `ACD.py`, `ACD_Denoiser.py`, `ID.py`, `dtw.py`, `plot_videos.py`, `aligned_pose_viz.py`) plus `__main__.py` (CLE-modified to also drive preprocessing) and `Configs/`. It's also where you actually run commands from — see below.
- **`preprocessing/`** and **`inference/`** hold CLE's own additions, physically split out for organization. `training/__main__.py` imports them directly via `sys.path` (added at the top of the file) rather than through a proper package — no `pip install -e .` needed, `python __main__.py train|test ...` from inside `training/` still works exactly as before the split.
- **Runtime I/O (raw videos, generated JSON/pose files, checkpoints, the source CSVs) all stay under `training/`**, not `preprocessing/` — because `training/__main__.py` is what you actually invoke, and it resolves all of these paths relative to its own working directory. Moving the *code* into `preprocessing/`/`inference/` didn't change *where things run from*, on purpose (see "What was fixed" below for why touching more than necessary here was avoided).

**License note:** this folder keeps its own [LICENSE.md](LICENSE.md) (MIT, Copyright (c) 2025 Jiayi He) as required by the original Sign-IDD license, separate from the repo root's CLE license which covers `P2V/`.

## Setup

```bash
cd G2P
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

`requirements.txt` pins `torch==1.7.1` / `torchvision==0.8.2` / `torchtext==0.8.1`. This is deliberate, not an oversight: `data.py`/`training.py` use the legacy `torchtext.data.Field`/`BucketIterator` API via `from torchtext import data`. That top-level API was moved under `torchtext.legacy` in torchtext 0.9 and dropped entirely in 0.12+, so there is no combination of a modern torch and a working torchtext for this code as written — it needs an old, matched pair. These exact pins have **not been live-tested** on a GPU box yet; if `torch==1.7.1` doesn't have a wheel for your CUDA version, you'll need to find the closest matching pair from the [torchtext release compatibility table](https://github.com/pytorch/text#installation) rather than just bumping `torch` on its own.

## 1. Place your data

All of this goes inside `training/` (see the structure note above for why).

You need three CSVs (already present as empty templates in `training/` — fill them in) mapping a video/sample name to its text:

```csv
SENTENCE_NAME,SENTENCE
Sister_02,Sister
Brother_01,Brother
```

- `training/how2sign_realigned_train.csv`, `how2sign_realigned_val.csv`, `how2sign_realigned_test.csv`
- The `how2sign_realigned_*` filenames are inherited from the upstream codebase (it originally targeted the How2Sign dataset) — they're just the fixed names the code looks for, not an indication this project uses How2Sign or Phoenix2014T data.
- **`val` and `test` must reference different videos, not just different rows with the same content.** The code picks the best checkpoint using `val` (`training.eval_metric`/`early_stopping_metric: dtw` in the config), so if `test` is the same underlying recordings as `val`, your "test" DTW score is measuring the data the checkpoint was already selected on, not a real holdout.

Then place the raw videos, one folder per split, named to match `SENTENCE_NAME` (e.g. `Sister_02.mp4`), inside `training/`:

```
training/
  raw_train/
    Sister_02.mp4
    Brother_01.mp4
    ...
  raw_dev/
    ...
  raw_test/
    ...
```

You don't need to create `raw_dev/`/`raw_test/`/`raw_train/` in advance if you don't have videos for a split yet — a missing or empty raw folder is a safe no-op (skipped, nothing gets generated or overwritten for that split).

If you already have preprocessed pose files (`.skels`/`.gloss`/`.files`, 535 floats per frame — 534 joint coordinates + a frame-index counter) from elsewhere, skip straight to placing them at `training/Data/tmp/{train,dev,test}.skels` / `.gloss` / `.files` and set `data.rawdata: false` and `data.jsons: false` in the config (see below) so the raw-video step is skipped entirely.

## 2. Configure

Edit `training/Configs/Sign-IDD.yaml`:

- `data.rawdata: true` — start from raw videos in `raw_train/raw_dev/raw_test` (runs MediaPipe extraction, then builds `.skels`/`.gloss`/`.files`, then trains). This is the default, for a first run.
- `data.jsons: true` (with `data.rawdata: false`) — you already have MediaPipe JSON keypoints (e.g. under `json/training_json/`, `json/dev_json/`, `json/testing_json/`) and just want to (re)build `.skels`/`.gloss`/`.files` from them without re-running MediaPipe.
- Both `false` — use the `Data/tmp/*.skels` files as-is, skip preprocessing entirely. **Use this for every run after the first**, so training doesn't spend time re-running MediaPipe/pose-file generation over data that hasn't changed.
- `training.model_dir` — where checkpoints, logs, and test output land (default `./Models/Base`).
- `training.epochs`, `training.batch_size`, `model.trg_size` (534, don't change unless you change the joint selection in `preprocessing/generate_pose_files.py`) — standard training knobs.

## 3. Train

```bash
cd training
python __main__.py train ./Configs/Sign-IDD.yaml
```

Preprocessing (governed by `rawdata`/`jsons` above) runs automatically before training starts. Checkpoints, TensorBoard logs, validation videos, and `training_curves.png` are written under `training.model_dir` (default `Models/Base/`).

## 4. Test / infer

```bash
cd training
python __main__.py test ./Configs/Sign-IDD.yaml [--ckpt path/to/checkpoint.ckpt]
```

Yes, this also runs from `training/`, not `inference/` — see the structure note above. `inference/`'s two scripts (`classify_results.py`, `create_phoenix_csv.py`) get pulled in by `__main__.py` automatically.

Without `--ckpt`, it loads the best checkpoint from `training.model_dir`. Produces, under `Models/Base/`:
- `test_videos/{dev,test}_dtw.txt` — DTW scores
- `test_videos/*.mp4` — predicted-vs-reference comparison videos (test split only)
- `phoenix14t.skels.{dev,test}` — pickled raw predicted skeleton sequences
- `classified_results/{best,average,worst}/` — test videos bucketed by DTW score (thresholds in `classification` in the yaml)

## What was fixed here vs. the code as received

Whoever handles this integration had never personally run this pipeline before, so it got a full static audit rather than being taken on faith. Two real bugs were fixed in the CLE-authored glue code (not in the upstream Sign-IDD model code, which was left untouched):

1. `preprocessing/preprocess_rawdata.py` used to create its output JSON folder even when a raw split had zero videos, which made `training/__main__.py` think that split was "ready" and run pose-file generation against an empty folder — silently overwriting any existing `Data/tmp/*.skels` with empty files. An empty/missing raw folder is now a genuine no-op.
2. `test` mode used to unconditionally require `Models/Base/csv/{dev,test}_phoenix2014t.csv`, a file only ever produced as a side effect of `train` mode's raw/JSON preprocessing step. If you trained straight off pre-built `Data/tmp` (`rawdata: false`, `jsons: false` — the normal steady-state case), those CSVs never existed and `test` crashed on its first split. `test` mode now backfills them itself from the source CSVs if missing.

Also fixed: a config/code key mismatch that silently disabled `save_aligned_poses` regardless of the yaml setting, and `inference/classify_results.py`'s output paths were hardcoded to `Models/Base/...` instead of reading `training.model_dir` from the config.

**Not included**, mirroring what was excluded from the `P2V/` repo build — standalone one-off scripts not wired into `__main__.py`'s actual flow, each with hardcoded personal paths: `keypoint_extraction.py`, `Text2gloss/text2gloss preprocessing.py`, `missing_keypoints_filling/average_hand_filling.py`, `buckets.py` (+ its `buckets*.csv`/`bucket_mapping*.csv` outputs), `test_2.py`, `test_aligned_pose_viz.py`, `merge_frames.py`, and `preprocess-config.yaml` (never actually loaded by anything).

**Known, not fixed:** `preprocessing/build_text_src_vocab.py`'s vocabulary is built from raw sentence text, while the actual `.gloss` training targets (in `preprocessing/generate_pose_files.py`) go through spaCy lemmatization and stopword removal. These only coincide for single-word entries; real multi-word sentences with plurals/verb forms/stopwords will get lemmatized differently in `.gloss` than in the vocab, pushing some tokens to `<unk>`.

**Not live-tested** — this machine has no working torchtext install and too little free disk to set one up, so the fixes above were verified by static tracing and by diffing the sample data directly, not by an actual training run. Worth a smoke test on the real training server before relying on it.

## Citation

```bibtex
@inproceedings{tang2025sign,
  title={Sign-IDD: Iconicity Disentangled Diffusion for Sign Language Production},
  author={Tang, Shengeng and He, Jiayi and Guo, Dan and Wei, Yanyan and Li, Feng and Hong, Richang},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={39},
  number={7},
  pages={7266--7274},
  year={2025}
}
```

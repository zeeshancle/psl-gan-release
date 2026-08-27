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

- **`training/`** holds every upstream Sign-IDD file **unmodified** (`model.py`, `training.py`, `data.py`, `vocabulary.py`, `constants.py`, `batch.py`, `builders.py`, `loss.py`, `helpers.py`, `initialization.py`, `embeddings.py`, `encoder.py`, `transformer_layers.py`, `ACD.py`, `ACD_Denoiser.py`, `ID.py`, `dtw.py`, `plot_videos.py`, `aligned_pose_viz.py`) plus `__main__.py` (CLE-modified to also drive preprocessing) and `Configs/`. It's also where you actually run commands from, see below.
- **`preprocessing/`** and **`inference/`** hold CLE's own additions, physically split out for organization. `training/__main__.py` imports them directly via `sys.path` (added at the top of the file) rather than through a proper package, so no `pip install -e .` is needed and `python __main__.py train|test ...` from inside `training/` still works exactly as before the split.
- **Runtime I/O (raw videos, generated JSON/pose files, checkpoints, the source CSVs) all stay under `training/`**, not `preprocessing/`, because `training/__main__.py` is what you actually invoke, and it resolves all of these paths relative to its own working directory. Moving the *code* into `preprocessing/`/`inference/` didn't change *where things run from*, on purpose (see "Implementation notes and known limitations" below for why touching more than necessary here was avoided).

**License note:** this folder keeps its own [LICENSE.md](LICENSE.md) (MIT, Copyright (c) 2025 Jiayi He) as required by the original Sign-IDD license, separate from the repo root's CLE license which covers `P2V/`.

## Setup

```bash
cd G2P
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

`requirements.txt` pins `torch==1.7.1` / `torchvision==0.8.2` / `torchtext==0.8.1`. This is deliberate, not an oversight: `data.py`/`training.py` use the legacy `torchtext.data.Field`/`BucketIterator` API via `from torchtext import data`. That top-level API was moved under `torchtext.legacy` in torchtext 0.9 and dropped entirely in 0.12+, so there is no combination of a modern torch and a working torchtext for this code as written: it needs an old, matched pair. These exact pins have **not been live-tested** on a GPU box yet; if `torch==1.7.1` doesn't have a wheel for your CUDA version, you'll need to find the closest matching pair from the [torchtext release compatibility table](https://github.com/pytorch/text#installation) rather than just bumping `torch` on its own.

## 1. Place your data

All of this goes inside `training/` (see the structure note above for why).

You need three CSVs (already present as empty templates in `training/`, fill them in) mapping a video/sample name to its text:

```csv
SENTENCE_NAME,SENTENCE
Sister_02,Sister
Brother_01,Brother
```

- `training/how2sign_realigned_train.csv`, `how2sign_realigned_val.csv`, `how2sign_realigned_test.csv`
- The `how2sign_realigned_*` filenames are inherited from the upstream codebase (it originally targeted the How2Sign dataset): they are just the fixed names the code looks for, not an indication this project uses How2Sign or Phoenix2014T data.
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

You don't need to create `raw_dev/`/`raw_test/`/`raw_train/` in advance if you don't have videos for a split yet: a missing or empty raw folder is a safe no-op (skipped, nothing gets generated or overwritten for that split).

If you already have preprocessed pose files (`.skels`/`.gloss`/`.files`, 535 floats per frame: 534 joint coordinates + a frame-index counter) from elsewhere, skip straight to placing them at `training/Data/tmp/{train,dev,test}.skels` / `.gloss` / `.files` and set `data.rawdata: false` and `data.jsons: false` in the config (see below) so the raw-video step is skipped entirely.

## 2. Configure

Edit `training/Configs/Sign-IDD.yaml`:

- `data.rawdata: true`: start from raw videos in `raw_train/raw_dev/raw_test` (runs MediaPipe extraction, then builds `.skels`/`.gloss`/`.files`, then trains). This is the default, for a first run.
- `data.jsons: true` (with `data.rawdata: false`): you already have MediaPipe JSON keypoints (e.g. under `json/training_json/`, `json/dev_json/`, `json/testing_json/`) and just want to (re)build `.skels`/`.gloss`/`.files` from them without re-running MediaPipe.
- Both `false`: use the `Data/tmp/*.skels` files as-is, skip preprocessing entirely. **Use this for every run after the first**, so training doesn't spend time re-running MediaPipe/pose-file generation over data that hasn't changed.
- `training.model_dir`: where checkpoints, logs, and test output land (default `./Models/Base`).
- `training.epochs`, `training.batch_size`, `model.trg_size` (534, don't change unless you change the joint selection in `preprocessing/generate_pose_files.py`): standard training knobs.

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

Note that this also runs from `training/`, not `inference/`, for the reason given in the structure note above. `inference/`'s two scripts (`classify_results.py`, `create_phoenix_csv.py`) get pulled in by `__main__.py` automatically.

Without `--ckpt`, it loads the best checkpoint from `training.model_dir`. Produces, under `Models/Base/`:
- `test_videos/{dev,test}_dtw.txt`: DTW scores
- `test_videos/*.mp4`: predicted-vs-reference comparison videos (test split only)
- `phoenix14t.skels.{dev,test}`: pickled raw predicted skeleton sequences
- `classified_results/{best,average,worst}/`: test videos bucketed by DTW score (thresholds in `classification` in the yaml)

## Implementation notes and known limitations

The upstream Sign-IDD model code in `training/` was left untouched. The notes below concern
the CLE-authored glue code in `preprocessing/` and `inference/`, plus the entry point.

### Issues found and fixed

1. `preprocessing/preprocess_rawdata.py` created its output JSON folder even when a raw
   split contained zero videos. `training/__main__.py` then treated that split as ready and
   ran pose-file generation against an empty folder, silently overwriting any existing
   `Data/tmp/*.skels` with empty files. A missing or empty raw folder is now a genuine
   no-op.
2. `test` mode unconditionally required `Models/Base/csv/{dev,test}_phoenix2014t.csv`, a
   file only produced as a side effect of `train` mode's raw/JSON preprocessing step.
   Training directly from pre-built `Data/tmp` (`rawdata: false`, `jsons: false`, the normal
   steady-state case) therefore left those CSVs absent and `test` crashed on its first
   split. `test` mode now backfills them from the source CSVs when missing.
3. A config/code key mismatch (`save_aligned_pose` in the yaml against `save_aligned_poses`
   in the code) silently disabled aligned-pose saving regardless of the configured value.
   The key now matches.
4. `inference/classify_results.py` had its output paths hardcoded to `Models/Base/...`
   instead of reading `training.model_dir` from the config.

### Known limitation: source vocabulary and gloss targets are built differently

`preprocessing/build_text_src_vocab.py` builds the source vocabulary by uppercasing the raw
`SENTENCE` text and splitting on whitespace. The `.gloss` targets, however, are produced by
`preprocessing/generate_pose_files.py`, which lowercases, applies spaCy lemmatization, and
removes a fixed stopword list. The two do not agree in three cases:

- an entry whose lemma differs from its surface form (for example a plural or an inflected
  verb) appears in the vocabulary in its surface form but in `.gloss` as its lemma, so the
  token resolves to `<unk>`;
- an entry consisting only of stopwords (the list includes common pronouns and
  determiners) is removed entirely, producing an empty `.gloss` target;
- multi-word input is affected by both of the above.

Single-word entries whose surface form is already their lemma and is not a stopword, which
is the common case for a word-level lexicon, are unaffected. **Anyone reusing this code
should check their own word list against both conditions before training.** The
straightforward fix is to build the vocabulary from `preprocess_to_gloss()` output rather
than from the raw text.

### Not live-tested

The dependency pins in `requirements.txt` have not been installed and exercised end to end
on a GPU machine. The fixes listed above were verified by static tracing of the code paths
and by inspecting the generated data files directly, not by a full training run. A smoke
test on the target training machine is advisable before relying on this environment
specification.

### Not included

Standalone one-off scripts that were not wired into `__main__.py`'s flow, each carrying
hardcoded local paths, were excluded rather than shipped in a non-working state:
`keypoint_extraction.py`, `Text2gloss/text2gloss preprocessing.py`,
`missing_keypoints_filling/average_hand_filling.py`, `buckets.py` with its
`buckets*.csv`/`bucket_mapping*.csv` outputs, `test_2.py`, `test_aligned_pose_viz.py`,
`merge_frames.py`, and `preprocess-config.yaml` (never loaded by any code path). The same
exclusion policy was applied to `../P2V/`.

## Citation

Please cite the paper this implementation accompanies:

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

and the Sign-IDD paper this stage adapts:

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

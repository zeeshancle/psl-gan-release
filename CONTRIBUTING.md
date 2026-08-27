# Contributing

This repository is the reference implementation accompanying a published paper. Its main
purpose is reproducibility, so the code is kept close to the state that produced the
published results rather than continuously refactored.

## Reporting a problem

Open an issue at https://github.com/zeeshancle/psl-gan-release/issues and include:

- which stage you were running (`G2P/` or `P2V/`) and the exact command;
- your Python, PyTorch, and CUDA versions, and the output of `pip freeze`;
- the full traceback, and the relevant part of your config
  (`G2P/training/Configs/Sign-IDD.yaml`, or the `config.py` for the `P2V/` stage);
- whether you were using your own data or following the README's data layout.

Known limitations are already documented at the end of each stage README. Please check
those before opening an issue, since some behaviour that looks like a bug is recorded there.

## Files that should not be modified in place

**`G2P/training/` is a mirror of upstream
[Sign-IDD](https://arxiv.org/abs/2412.13609), unmodified**, with one exception: `__main__.py`, the entry point, which was extended to also
drive preprocessing. Keeping the rest byte-identical to upstream is what makes the boundary
between third-party and original work auditable, and it is a condition of the attribution in
`G2P/LICENSE.md`.

If a change to stage 1 is genuinely needed inside a Sign-IDD file, prefer one of these, in
order:

1. add the behaviour in `G2P/preprocessing/` or `G2P/inference/` and call it from
   `__main__.py`;
2. add a configuration option in `Configs/Sign-IDD.yaml`;
3. only if neither works, patch the upstream file and say so explicitly in the pull
   request description and in `G2P/README.md`.

## Pull requests

- Keep stage 1 and stage 2 changes in separate commits; they have separate environments and
  separate licenses.
- Do not commit data, checkpoints, or generated output. The `.gitignore` covers the usual
  paths, but check `git status` before committing.
- Match the surrounding code style rather than reformatting existing files.
- Note in the description whether you were able to run the affected stage, and on what
  hardware.

## Licensing of contributions

Contributions to `P2V/` and the repository root are accepted under the repository's MIT
license (Copyright (c) Center for Language Engineering). Contributions to `G2P/` fall under
that folder's own MIT license, which preserves the upstream Sign-IDD copyright.

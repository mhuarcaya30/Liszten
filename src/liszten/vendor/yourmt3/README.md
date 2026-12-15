# YourMT3+ (vendored)

The part of [YourMT3](https://github.com/mimbres/YourMT3) that Liszten needs to
run the YMT3+ model: it transcribes a recording into notes and names the
instrument playing each one (34 instruments, such as String Ensemble, Oboe,
Trumpet).

Paper: Chang, Benetos, Kirchhoff, Dixon, "YourMT3+: Multi-instrument Music
Transcription with Enhanced Transformer Architectures and Cross-dataset Stem
Augmentation", MLSP 2024 ([arXiv:2407.04822](https://arxiv.org/abs/2407.04822)).

- **Source:** `amt/src` of the authors' Hugging Face Space
  [mimbres/YourMT3](https://huggingface.co/spaces/mimbres/YourMT3), revision
  `5e66c1ea173a8186e0d20432b841d3180cc015b5`. Only the 32 files that inference
  imports are copied, unchanged except as noted below.
- **License:** the GitHub repository is GPL-3.0 (`LICENSE`); most files also
  carry an Apache 2.0 header, and the Space says Apache 2.0. Liszten follows
  the stricter GPL-3.0 when shared.
- **Model weights:** not stored here. Liszten downloads the YMT3+ checkpoint
  (`notask_all_cross_v6_xk2_amp0811_gm_ext_plus_nops_b72`, 540 MB) from the same
  Space on first use, into `~/.cache/liszten/`.

## Changes from the original

- `model/ymt3.py`: `wandb` (used only to log training samples) is imported
  where it is used, inside a `try`, so inference runs without it installed.

The code uses top-level package names (`config`, `model`, `utils`), so Liszten
adds this folder to Python's import path before importing it
(`liszten/instruments.py`).

# From Pixels to Language

One CNN encoder backs three tasks: image classification, colorization and image captioning, all on
CUB-200-2011 with captions (`Multimodal-Fatima/CUB_train`, `Multimodal-Fatima/CUB_test`).

**Status:**
- Milestone 1 (EDA, classification, encoder): Complete.
- Milestone 2 – Image Colorization (Task 2.1): Implemented (see [Task 2.1: Colorization](#task-21-colorization)).
- Milestone 2 – Image Captioning: Implemented and tested using a ResNet-50 encoder and Transformer decoder.

The image captioning task initially used an LSTM decoder. Due to unsatisfactory results, we transitioned to a Transformer-based decoder.

### Milestone 1 results (CUB test split, 5,794 images)

| Model | Top-1 acc. (%) | Macro F1 (%) |
|---|---|---|
| ScratchCNN (from scratch) | 17.31 | 15.47 |
| ResNet-18 (random init) | 37.73 | 36.65 |
| ResNet-18 frozen / fine-tuned | 60.75 / 75.08 | 60.74 / 75.05 |
| ResNet-18 tuned (grid-search best) | 74.34 | 74.09 |
| ResNet-50 frozen / **fine-tuned (final model)** | 63.44 / **80.70** | 63.11 / **80.60** |
| EfficientNet-B0 frozen / fine-tuned | 76.94 / 78.32 | 76.98 / 78.38 |

The final model is `resnet50_finetune`, chosen on validation accuracy (see the report, Section 14).
The Milestone 1 report is `report/Team7_Milestone1_Report.pdf`; the final report covering all three tasks is
`report/Team7_Final_Report.pdf`. Failed experiments are in `outputs/NOTES.md`.

### Trained models

All nine checkpoints are on Google Drive:
<https://drive.google.com/drive/folders/10oDTZjIkUaUYYdQJh_dtkMqeObfuFMyq> (the `checkpoints` folders).
They are also stored as W&B artifacts (`<run>-best`), so they can be restored without Drive:

```
python -m src.cli fetch-checkpoints            # needs wandb login; writes outputs/checkpoints/<run>.pt
python -m src.cli fetch-history                # per-epoch curves from W&B into outputs/history/<run>.json
```

## Task 2.1: Colorization

A U-Net whose encoder is a Milestone 1 encoder. The input is the grayscale image (ITU-R 601 luma, repeated
to 3 channels and ImageNet-normalised); the output is an RGB image in [0, 1] (sigmoid). The encoder's five
feature maps (strides 2 to 32) feed the decoder as skip connections, and the input image is concatenated
before the last conv block for fine detail. Encoder weights come from the Task 1 classification checkpoints
in `outputs/checkpoints/` (restore them with `fetch-checkpoints` or from Drive first).

Data: grayscale/colour pairs are built on the fly from CUB. Augmentation is geometric only (random resized
crop, horizontal flip), applied to the colour image before the gray input is derived, so input and target
always show the same pixels; colour jitter is not used because it would change the ground truth. Train and
validation use Task 1's split (seed 42), so the encoder never saw validation or test images. The 8 images
stored as grayscale/non-RGB files (4 train, 4 test) are dropped because they have no colour target, which
leaves **4,792 train / 1,198 validation / 5,790 test** pairs.

### Runs (`configs/colorization/`)

| Config | Question it answers |
|---|---|
| `color_resnet50_finetune.yaml` | **main run**: Task 1 ResNet-50, fine-tuned end to end, L1 loss |
| `color_resnet50_frozen.yaml` | does fine-tuning the encoder help? |
| `color_resnet50_random.yaml` | does the Task 1 encoder help at all (same architecture, random init)? |
| `color_scratch_cnn.yaml` | the small from-scratch ScratchCNN encoder (scratch vs transfer) |
| `color_resnet50_ssim.yaml` | L1 vs L1 + 0.2 x (1 - SSIM) loss |

### Results (test split, 5,790 RGB images)

| Model | PSNR (dB) ↑ | MAE (0-255) ↓ | SSIM ↑ | Colorfulness (target 38.5) |
|---|---|---|---|---|
| Gray image returned unchanged (baseline) | 22.90 | 14.76 | 0.9326 | 0.0 |
| **color_resnet50_finetune (final model)** | **24.65** | **11.46** | **0.9360** | 24.4 |
| color_resnet50_frozen | 24.51 | 11.55 | 0.9347 | 25.9 |
| color_resnet50_random | 24.00 | 12.50 | 0.9325 | 16.1 |
| color_scratch_cnn | 24.19 | 12.17 | 0.9338 | 17.6 |
| color_resnet50_ssim (best variant) | 24.86 | 11.27 | 0.9410 | 24.2 |
| Zhang et al. ECCV16 (benchmark) | 21.96 | 15.15 | 0.9249 | 39.3 |
| Zhang et al. SIGGRAPH17, no hints (benchmark) | 23.84 | 12.36 | 0.9360 | 29.1 |

The table is produced by `color-figures` (`outputs/figures/color_results.md`) from the runs in
`notebooks/task2_colorization_runner.ipynb`. The L1 + SSIM ablation scored best on validation and test;
the report keeps `color_resnet50_finetune` as the final model because all qualitative results use it, and
recommends the SSIM variant for future use.
Trained colorization checkpoint: team Drive folder `pixels-to-language/final/checkpoints/color_resnet50_finetune.pt`
(<https://drive.google.com/file/d/1PPpQmWFxpHH01f256xkfKS1k2-9_SPQX/view>).

### Commands

```
python -m src.cli train --task colorization --config configs/colorization/color_resnet50_finetune.yaml --smoke   # CPU check
python -m src.cli train --task colorization --config configs/colorization/color_resnet50_finetune.yaml
python -m src.cli evaluate --task colorization --checkpoint outputs/checkpoints/color_resnet50_finetune.pt --name color_resnet50_finetune
python -m src.cli color-benchmark --checkpoint outputs/checkpoints/color_resnet50_finetune.pt --config configs/colorization/color_resnet50_finetune.yaml
python -m src.cli color-figures
python -m src.cli predict --task colorization --image path/to/bird.jpg --checkpoint outputs/checkpoints/color_resnet50_finetune.pt
```

- `train`: W&B run in group `m2-colorization`; best checkpoint chosen on validation PSNR, early stopping on
  validation PSNR (patience 7). `--resume` continues from `<run>.last.pt` and skips finished runs; it never
  deletes results (a finished run with a different config is reported, not overwritten).
- `evaluate`: PSNR, MAE, SSIM and colorfulness on the test split next to the "gray image returned unchanged"
  baseline -> `outputs/eval_color/<name>.json`, plus grids (grayscale | prediction | ground truth) of evenly
  spread, best and worst images -> `outputs/figures/color_<name>_{samples,best,worst}.png`.
- `color-benchmark`: Zhang et al. pretrained colorizers (ECCV16 "Colorful Image Colorization" and SIGGRAPH17,
  code from <https://github.com/richzhang/colorization>, BSD-2) on the same test images, same crop, same
  metrics and the same grayscale input -> `outputs/eval_color/zhang_<model>.json` and the side-by-side grid
  `outputs/figures/color_benchmark_comparison.png`. Weights (~125 MB each) download on first use.
- `color-figures`: training curves of every run (`color_training_curves.png`), metric bar chart
  (`color_comparison.png`) and the table `color_results.md`, from whatever files exist in
  `outputs/history_color` and `outputs/eval_color`.
- `predict`: saves `gray | colorized | original` (the original is left out for gray photos) and the colorized
  image alone. Colour photos are converted to gray first.

Colorization results go to `outputs/history_color/` and `outputs/eval_color/` so Task 1's `figures` command
is not affected.

### Metrics

- **PSNR** (dB) = 10 log10(1 / MSE): +3 dB is half the squared error. It punishes large colour errors, so it
  rewards safe, desaturated guesses.
- **MAE**: mean absolute pixel error (reported in 8-bit levels, 0-255).
- **SSIM**: local structure, contrast and luminance similarity. The gray input already has the right
  luminance and structure, so SSIM is high even for the gray baseline (0.933); read it with PSNR/MAE.
- **Colorfulness** (Hasler & Suesstrunk 2003): not an error; compare with the ground truth's 38.5. Lower
  means washed-out predictions.

## Repository layout

```
src/
  cli.py            command line entry point (eda, train, tune, evaluate, gradcam, predict, figures,
                    fetch-checkpoints, fetch-history, color-benchmark, color-figures)
  colorization_cli.py  Task 2.1 handlers behind `--task colorization`, color-benchmark, color-figures
  config.py         YAML config loading
  data/             CUB loading, caption cleaning, splits, transforms, image statistics
  models/           Encoder interface, registry, ScratchCNN, torchvision encoders, Classifier
  training/         Trainer, tuner, samplers, experiment tracker (W&B), seeding
  evaluation/       metrics, evaluate/predict helpers, benchmark table
  visualization/    EDA plots, Grad-CAM, comparison figures
  train_transformer.py
configs/            one YAML per training run (8 + resnet18_tuned), tune_resnet18.yaml, benchmark.yaml
configs/colorization/  one YAML per Task 2.1 run
notebooks/          colab_runner.ipynb (Milestone 1) and task2_colorization_runner.ipynb (Task 2.1);
                    shell cells only, no logic
outputs/NOTES.md    cleaning steps, findings, failed experiments, M1 coverage and gaps
tests/              pytest suite
```
  

## Setup

Windows (PowerShell):

```
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
wandb login
python -m pytest tests -v
```

Linux / Colab / Kaggle:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
wandb login
```

On Windows keep the venv path short (under about 100 characters): pip fails on long paths unless Windows long-path support is enabled.

`wandb login` is needed for real runs and for `tune` (configs use the W&B tracker). `--smoke` runs and `eda` do not track.
The CUB dataset is downloaded from Hugging Face into the default HF cache on first use.

## Commands

All commands run from the repository root as `python -m src.cli <command> ...`.

EDA: class distribution, image sizes and quality (brightness, contrast, sharpness), sample images with
captions, caption statistics, augmentation examples. It also cleans the captions (lowercase, punctuation
removed, rare typos corrected) into `outputs/data/captions_clean.json` and writes the cleaning steps and
findings block in `outputs/NOTES.md`:

```
python -m src.cli eda --config configs/scratch_cnn.yaml
```

Train, one command per config (the 8 Milestone 1 runs). `--task` defaults to `classification`:

```
python -m src.cli train --task classification --config configs/scratch_cnn.yaml
python -m src.cli train --task classification --config configs/resnet18_random.yaml
python -m src.cli train --task classification --config configs/resnet18_frozen.yaml
python -m src.cli train --task classification --config configs/resnet18_finetune.yaml
python -m src.cli train --task classification --config configs/resnet50_frozen.yaml
python -m src.cli train --task classification --config configs/resnet50_finetune.yaml
python -m src.cli train --task classification --config configs/efficientnet_b0_frozen.yaml
python -m src.cli train --task classification --config configs/efficientnet_b0_finetune.yaml
```

Add `--resume` to `train` or `tune` to skip finished runs and continue an interrupted one (the trainer saves
`<run>.last.pt` after every epoch), for example after a Colab runtime reset.

Smoke test (CPU, 32 images, 1 epoch, no tracker; writes `outputs/smoke/smoke.pt`). It only proves the
pipeline runs; its metrics are meaningless:

```
python -m src.cli train --task classification --config configs/scratch_cnn.yaml --smoke
```

Hyperparameter tuning, Grid Search and Random Search on the same ResNet-18 setup, so they can be
compared (best score, trials, time). Results go to `outputs/tuning/<method>.json`:

```
python -m src.cli tune --method grid   --config configs/tune_resnet18.yaml
python -m src.cli tune --method random --config configs/tune_resnet18.yaml
```

`tune` logs to W&B too: each trial is a run in the group `tune-<method>`, so `wandb login` is needed for it as
well. If a trial crashes, the finished trials are saved to `outputs/tuning/<method>.partial.json`.

After tuning, retrain the best setting at the full budget with `configs/resnet18_tuned.yaml` (it has its own
run name and checkpoint, so `resnet18_finetune` is not overwritten). Copy `lr_backbone` = best lr,
`lr_head` = 10 x best lr, `weight_decay` and `dropout` from `outputs/tuning/<method>.json` into it first:

```
python -m src.cli train --task classification --config configs/resnet18_tuned.yaml
```

Evaluate a checkpoint on the test set (accuracy, precision, recall, F1, confusion matrix, most
confused pairs); `--name` names the result file `outputs/eval/<name>.json`:

```
python -m src.cli evaluate --checkpoint outputs/checkpoints/resnet50_finetune.pt --name resnet50_finetune
```

Grad-CAM on correct and wrong test predictions (grids written to `--out`, default `outputs/figures`):

```
python -m src.cli gradcam --checkpoint outputs/checkpoints/resnet50_finetune.pt --out outputs/figures/gradcam_resnet50_finetune
```

Predict one image (top-k classes; `--gradcam-out` optionally saves a Grad-CAM overlay). `--checkpoint`
defaults to `outputs/checkpoints/resnet50_finetune.pt`, the final model; pass `--checkpoint` to use another
one (for example `resnet18_tuned.pt`; restore them first with `fetch-checkpoints`). A missing image or checkpoint prints an error and exits with code 2:

```
python -m src.cli predict --task classification --image path/to/bird.jpg --checkpoint outputs/checkpoints/resnet50_finetune.pt --topk 5 --gradcam-out outputs/figures/bird_cam.png
```

Comparison figures and the benchmark table, built from whatever result files exist in
`outputs/history`, `outputs/eval`, `outputs/tuning` (plus `configs/benchmark.yaml`):

```
python -m src.cli figures
```

## Colab / Kaggle recipe

Open `notebooks/colab_runner.ipynb` on a free T4 runtime. It contains only shell cells: clone, install,
`wandb login`, mount Drive, `eda`, time one epoch, the 8 training runs, both tuning methods, `evaluate`,
`gradcam`, `figures`, and a copy of `outputs/` to Drive. Checkpoints are git-ignored, so copy them to Drive
before the session ends.

## Reproducibility

- `set_seed(cfg["seed"])` (default 42) seeds Python, NumPy and torch (CPU and CUDA), sets
  `PYTHONHASHSEED`, and forces deterministic cuDNN; DataLoader workers are seeded from torch's worker seed.
- `requirements.txt` pins every dependency, including `torch==2.14.1` and `torchvision==0.29.1`.
- If those exact torch versions are not available for your Python/CUDA (common on Colab), keep the preinstalled
  torch and install the rest, then record the torch version you used in `outputs/NOTES.md`:
  `grep -v -E '^(torch|torchvision)==' requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt`
- GPU runs are not bit-for-bit reproducible across hardware or torch builds; expect small metric differences.

## Outputs

| Path | Content | Git |
|---|---|---|
| `outputs/NOTES.md` | cleaning steps, findings, failed experiments, M1 coverage and gaps | tracked |
| `outputs/checkpoints/` | trained checkpoints (`*.pt`) | ignored |
| `outputs/smoke/`, `outputs/history/`, `outputs/eval/`, `outputs/tuning/` | smoke checkpoint, per-run curves, test metrics, tuning results | ignored |
| `outputs/figures/`, `outputs/eda/`, `outputs/data/` | figures, EDA plots, derived data | ignored |

Because generated outputs are ignored, copy the figures you need into the report yourself.
W&B holds hyperparameters, metrics, curves and checkpoint references for every real run.

## Design patterns

- **Factory / Registry** (`src/models/registry.py`): encoders register under a name with `@register(name)`;
  callers use `build_encoder(name, ...)`, so a new encoder never touches the training loop.
- **Strategy** (`src/training/samplers.py`, `src/training/tracker.py`): the tuner depends only on a sampler's
  `trials()` (Grid or Random), and training depends only on the tracker interface (W&B or null).
- **Template Method** (`src/training/trainer.py`): `Trainer.fit()` fixes the epoch loop, early stopping and
  checkpointing; the model, optimizer, scheduler and tracker are plugged in.


## Image Captioning (Milestone 2)

### Architecture

The final image captioning model combines:

- **Encoder:** Frozen pretrained ResNet-50.
- **Feature Dimension:** 2048.
- **Decoder:** Transformer decoder.
- **Transformer Dimension:** 512.
- **Attention Heads:** 8.
- **Transformer Layers:** 3.
- **Generation:** Autoregressive token-by-token generation.

We initially experimented with an LSTM decoder, but its generated captions were unsatisfactory. We therefore moved to a Transformer decoder to improve caption generation.

### Training

Configuration:

`configs/transformer_captioning.yaml`

Run:

```bash
python -m src.cli train --task caption --config configs/transformer_captioning.yaml
```

Training was configured for 20 epochs but manually stopped after 9 epochs.

The best checkpoint was obtained at epoch 5, with a validation loss of 2.3274.

### Evaluation Results

| Metric | Score |
|---|---:|
| BLEU-1 / BLEU-2 / BLEU-3 / BLEU-4 (corpus, nltk) | 0.9006 / 0.7602 / 0.6203 / 0.4939 |
| ROUGE-L (own implementation = `rouge-score` package) | 0.6107 |
| Generated Captions | 5,794 |

These scores come from `python -m src.cli caption-figures`, which re-scores the saved predictions against
cleaned reference captions. An earlier run scored against raw references (punctuation and capitals kept) and
read BLEU 0.4894 / ROUGE-L 0.5757; that was a scoring bug, recorded in `outputs/NOTES.md`.
No external captioning benchmark was run (agreed with the TA); the report says so.

### Inference

Generate a caption for an image:

```bash
python -m src.cli predict --task caption --image path/to/bird.jpg
```

Example output:

```text
Generated caption: this bird has a long black bill with a brown crown
```

The inference command loads the Transformer checkpoint and the ResNet-50 encoder checkpoint.

Required checkpoints:

- `outputs/checkpoints/resnet50_finetune.pt`
- `outputs/checkpoints/best_transformer_captioner.pt`

Both checkpoint files are excluded from Git and must be available locally before running inference.
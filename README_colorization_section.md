## Task 2.1: Colorization (Milestone 2)

A U-Net whose encoder is a Milestone 1 encoder. The input is a grayscale image (repeated to 3 channels,
ImageNet-normalised) and the output is an RGB image. The encoder's five feature maps (strides 2 to 32) feed the
decoder as skip connections. Weights come from the Task 1 classification checkpoints in `outputs/checkpoints/`
(restore them with `fetch-checkpoints` or from Drive first). Train and validation use the same split as Task 1; images
stored as non-RGB files are dropped because they have no colour target.

Runs (`configs/colorization/`):

| Config | Question it answers |
|---|---|
| `color_resnet50_finetune.yaml` | main run: Task 1 ResNet-50, fine-tuned, L1 loss |
| `color_resnet50_frozen.yaml` | does fine-tuning the encoder help? |
| `color_resnet50_random.yaml` | does the Task 1 encoder help at all (same architecture, random init)? |
| `color_scratch_cnn.yaml` | the small from-scratch ScratchCNN encoder |
| `color_resnet50_ssim.yaml` | L1 vs L1 + SSIM loss |

```
python -m src.cli train --task colorization --config configs/colorization/color_resnet50_finetune.yaml --smoke   # CPU check
python -m src.cli train --task colorization --config configs/colorization/color_resnet50_finetune.yaml
python -m src.cli evaluate --task colorization --checkpoint outputs/checkpoints/color_resnet50_finetune.pt
python -m src.cli color-figures        # training curves + comparison table/figure from all finished runs
python -m src.cli predict --task colorization --image path/to/bird.jpg --checkpoint outputs/checkpoints/color_resnet50_finetune.pt
```

`evaluate` reports PSNR, MAE, SSIM and colorfulness on the 5,794 test images next to a "gray image returned
unchanged" baseline, and saves example grids (grayscale | prediction | ground truth) for evenly spread, best and worst
images in `outputs/figures/`. `predict` saves a panel `gray | colorized | original` (the original is left out for gray
photos) and the colorized image alone. Colorization results go to `outputs/history_color/` and `outputs/eval_color/`
so that Task 1's `figures` command is not affected. `--resume` works as in Task 1.

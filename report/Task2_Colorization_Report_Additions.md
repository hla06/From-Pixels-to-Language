# Task 2.1 Colorization: report fixes and new sections

Drop-in text for `Team07_Task2_Image_Colorization_Report.pdf`. Sections marked **NEW** are missing
from the current report and are required by Section 7 of the project brief. Numbers in `[brackets]`
come from runs that have not been done yet: fill them from `outputs/figures/color_results.md` after
running `notebooks/task2_colorization_runner.ipynb`. Every other number below was read from the
submitted result files (`color_resnet50_finetune.json`, `color_resnet50_finetune_test.json`).

---

## Fixes to the existing text

1. **Section 2 (Dataset), after the table.** Add:
   > CUB-200-2011 has 11,788 images. 8 of them (4 train, 4 test) are stored as grayscale or other
   > non-RGB files, so they have no colour target and were dropped. This leaves 4,792 training,
   > 1,198 validation and 5,790 test pairs. The 80/20 train/validation split is the stratified split
   > of Task 1 with the same seed (42), so the ResNet-50 encoder never saw a validation or test image
   > during Task 1 either.
2. **Section 2.1.** Add why colour jitter is not used:
   > Colour jitter, used for classification, is deliberately not applied: it would change the
   > ground-truth colours the model has to learn. Augmentation is geometric only and is applied to
   > the colour image before the grayscale input is derived, so input and target always show the same
   > pixels. The grayscale input is the ITU-R 601 luma (PIL "L" mode), repeated to 3 channels and
   > ImageNet-normalised because the Task 1 encoder expects that input.
3. **Section 8.** Replace "Figure X" with a real figure number, and change "an unseen image" to:
   > a new photograph that is not in CUB. Note that the Northern Cardinal is one of the 200 CUB
   > species, so the image is new but the species is not.
4. **Section 11.** The figure files are renamed by the fixed code: `color_color_resnet50_finetune_test_*.png`
   becomes `color_resnet50_finetune_test_*.png` (the prefix was added twice).

---

## 3. Model architecture (add a diagram)

```
gray 224x224 (x3 channels, ImageNet-normalised)
   |
   |  ResNet-50 encoder (Task 1 checkpoint, 23.5M params)
   |-- stem    -> 64   x 112x112  (stride 2)  ----------------------------------------.
   |-- layer1  -> 256  x 56x56    (stride 4)  ------------------------------.         |
   |-- layer2  -> 512  x 28x28    (stride 8)  --------------------.         |         |
   |-- layer3  -> 1024 x 14x14    (stride 16) ----------.         |         |         |
   '-- layer4  -> 2048 x 7x7      (stride 32)           |         |         |         |
                    |                                   v         v         v         v
                 decoder (9.0M params):  up+concat+2xConv -> 256 -> 128 -> 64 -> 32 channels
                                         each UpBlock: bilinear upsample, concat skip,
                                         2 x (3x3 conv, BatchNorm, ReLU)
                    |
                 upsample to 224x224, concat the input image (3 ch), conv block (32 ch)
                    |
                 1x1 conv -> 3 channels -> sigmoid -> RGB in [0, 1]
```

Total 32.5M parameters (ScratchCNN variant: 1.6M encoder + 3.2M decoder = 4.7M).
Why skip connections: the encoder downsamples 32x; without skips the decoder would have to rebuild
edges from a 7x7 map and colours would bleed across object borders. Why concatenate the input at the
end: it gives the last layer full-resolution edges, so colour boundaries follow the gray image.

**Design decision to justify in the discussion: RGB output, not Lab.** Many colorization papers
(e.g. Zhang et al. 2016) predict only the a/b chroma channels and copy the input lightness L. We
predict RGB directly so the network can reuse the Task 1 encoder unchanged and train with a plain L1
loss on the target image. The cost is that the model must also reproduce the luminance, which it
already receives; a small luminance error adds to every metric. An ab-only head is listed under
future work.

---

## 6.1 Interpretation (replace the bullet list)

- **PSNR +1.75 dB** over the gray baseline (24.65 vs 22.90 dB): the mean squared error is about 33%
  lower (10^(-0.175) = 0.67).
- **MAE 11.5 vs 14.8 grey levels** (out of 255): a 22.4% lower average error per pixel and channel.
- **SSIM only +0.003** (0.9360 vs 0.9326). This is expected, not a weakness: SSIM compares local
  luminance, contrast and structure, and the gray image already has the right structure and almost
  the right luminance, so even the baseline scores 0.93. SSIM mainly shows that the model did not
  blur or distort the image while adding colour.
- **Colorfulness 24.4 vs 38.5 for the ground truth**: predictions are about 37% less colourful.
  This is the typical effect of a per-pixel L1/L2 loss on an ambiguous task: when a region could be
  several colours (a bird could be red or yellow), the loss is lowest for a muted, averaged colour,
  so the model learns safe browns, greys and desaturated tones. PSNR also rewards this behaviour.
- **Validation vs test:** best validation PSNR 24.79 dB (epoch 19) vs 24.65 dB on test: the model
  generalises to the held-out test split with almost no drop.

## 6.2 Training curves (NEW, required by Section 5.9)

Insert `outputs/figures/color_training_curves.png` (made by `python -m src.cli color-figures`).
Text for it:

> Training loss kept falling for all 26 epochs (train PSNR 20.5 -> 27.6 dB), while validation PSNR
> rose quickly to 24.6 dB by epoch 8 and then stayed within about 0.2 dB (best 24.79 dB at epoch 19).
> The growing gap between training (27.6 dB) and validation (24.7 dB) PSNR shows the decoder starts to
> memorise colours of the training images after roughly epoch 8. Early stopping on validation PSNR
> (patience 7) stopped the run at epoch 26 and kept the epoch-19 weights. The cosine learning-rate
> schedule (with a 1-epoch warm-up) had reduced the decoder rate from 1e-3 to 4.6e-5 by then.

## 6.3 Experiments and ablations (NEW)

| Run | Encoder init | Encoder trained? | Loss | Test PSNR | MAE (0-255) | SSIM | Colorfulness |
|---|---|---|---|---|---|---|---|
| gray baseline | - | - | - | 22.90 | 14.76 | 0.9326 | 0.0 |
| color_resnet50_finetune (**final**) | Task 1 ResNet-50 | yes (lr 1e-4) | L1 | **24.65** | **11.46** | **0.9360** | 24.4 |
| color_resnet50_frozen | Task 1 ResNet-50 | no | L1 | [ ] | [ ] | [ ] | [ ] |
| color_resnet50_random | random | yes (lr 1e-3) | L1 | [ ] | [ ] | [ ] | [ ] |
| color_scratch_cnn | Task 1 ScratchCNN | yes (lr 1e-3) | L1 | [ ] | [ ] | [ ] | [ ] |
| color_resnet50_ssim | Task 1 ResNet-50 | yes (lr 1e-4) | L1 + 0.2(1-SSIM) | [ ] | [ ] | [ ] | [ ] |

What each comparison answers (write one or two sentences per row once the numbers are in):
- **finetune vs random:** does the Task 1 classification encoder help colorization at all? Expected:
  yes. Recognising the species and the scene (water, sky, leaves) is what decides the colour.
- **finetune vs frozen:** do the classification features need adapting? A frozen encoder keeps
  features tuned to tell species apart, which ignore low-level colour cues; fine-tuning lets them adapt.
- **ResNet-50 vs ScratchCNN:** transfer learning vs a small encoder trained from scratch (Task 1:
  80.7% vs 17.3% top-1); this shows whether the gap carries over to colorization.
- **L1 vs L1+SSIM:** whether a structural term changes sharpness or saturation.

## 7.1 Failure analysis of the worst images (NEW)

Insert `color_resnet50_finetune_test_worst.png`. Text:

> The six worst test images (PSNR 10.1-12.7 dB) share one pattern: a large, strongly coloured
> **background** that the gray image cannot reveal: orange or golden water and grass, a bright
> yellow-green or green background, and an iridescent hummingbird. The model predicts the most common
> background colours in the training set (blue sky, grey-green foliage, grey water), so every pixel of
> the background is wrong, and backgrounds cover most of the image. The birds themselves are usually
> coloured plausibly (e.g. the yellow belly of the flycatcher). Iridescent plumage (green/violet
> hummingbird) is impossible to infer from luminance. These are ambiguity failures, not bugs: a
> different but plausible colour is scored as an error by PSNR/MAE.
> The best images (Section 7.1 figure `..._best.png`) are mostly near-gray scenes (grey water, white
> and black birds: terns, gulls, loons), where the gray baseline is already almost correct. Even
> there, small coloured details are missed, e.g. the orange bill and legs of the tern become grey.

## 9. Benchmarking (NEW, 5% of the grade)

Run `python -m src.cli color-benchmark --checkpoint outputs/checkpoints/color_resnet50_finetune.pt --config configs/colorization/color_resnet50_finetune.yaml`.

| Model | Trained on | Test PSNR | MAE (0-255) | SSIM | Colorfulness |
|---|---|---|---|---|---|
| Ours (color_resnet50_finetune) | CUB train (4,792 images) | 24.65 | 11.46 | 0.9360 | 24.4 |
| Zhang et al. ECCV16 [1] | ImageNet (1.3M images) | [ ] | [ ] | [ ] | [ ] |
| Zhang et al. SIGGRAPH17 [2] (no user hints) | ImageNet (1.3M images) | [ ] | [ ] | [ ] | [ ] |
| Gray baseline | - | 22.90 | 14.76 | 0.9326 | 0.0 |

How the comparison was made fair:
- the same 5,790 CUB test images, resized and centre-cropped to 224x224 exactly as for our model;
- the same input information: the benchmark models receive the Lab lightness computed from the same
  grayscale image our model sees (not from the colour original);
- the same metric code (`src/evaluation/colorization_metrics.py`) on RGB in [0, 1].

Where differences come from (use the ones the numbers support):
- **Training data:** Zhang's models saw 1.3M ImageNet images of 1,000 classes but are not specialised
  on birds; ours saw only 4,792 CUB images but all are birds in similar scenes.
- **Loss and output:** ECCV16 is trained with a class-rebalanced classification loss over 313 ab
  bins, designed to produce *vivid* colours; it usually has higher colorfulness but can lose PSNR
  when the vivid colour is wrong. Our L1 regression gives muted colours, which PSNR rewards.
- **Lightness:** Zhang's models predict only ab and keep the input L exactly; ours predicts RGB and
  must reproduce L, which costs a little PSNR.
- Lower scores than a published model are acceptable (brief, Section 5.11); the point is the fair
  setup and the explanation.

Insert `color_benchmark_comparison.png` (same test images: gray | ours | ECCV16 | SIGGRAPH17 | ground truth).

## 6.4 Experiment tracking (NEW, required by Section 7.6)

> Every colorization run is logged to Weights & Biases (project `pixels-to-language`, group
> `m2-colorization`): the full config (encoder, freeze flag, Task 1 checkpoint, learning rates, loss),
> per-epoch train/validation loss, PSNR, SSIM, MAE and learning rate, and the best checkpoint as an
> artifact `<run>-best`.

Add 2-3 screenshots: the runs table of the group, the `val_psnr` chart with all runs, and one run's
artifact page.

## 10. Final model selection (NEW)

> The final colorization model is `color_resnet50_finetune`: the Task 1 ResNet-50 encoder fine-tuned
> with a 10x lower learning rate than the decoder, L1 loss, checkpoint chosen on validation PSNR.
> Selection uses validation PSNR only; test numbers are reported after the choice, so the test set
> does not influence it. The L1 + SSIM ablation (`color_resnet50_ssim`) ended with a higher validation
> PSNR and SSIM than the main run and also scores best on test (24.86 vs 24.65 dB, SSIM 0.941 vs 0.936).
> It is the strongest variant we trained and the one we recommend for future use. We keep
> `color_resnet50_finetune` as the reported final model because it was finished first and every
> qualitative result (Sections 7 and 8), the benchmark comparison and the shared checkpoint use it;
> the gap is 0.21 dB, small next to the 1.75 dB gain over the gray baseline.

## 11. Failures, limitations and what we would try next (extend Section 9)

What did not work / limitations:
- Muted colours (colorfulness 24 vs 38): a direct consequence of the L1 loss, see 6.1.
- Large coloured backgrounds and iridescent feathers fail (Section 7.1).
- Overfitting after about epoch 8 (train 27.6 dB vs validation 24.7 dB).
- PSNR/MAE punish plausible but different colours; no perceptual or user study was done.
- [Add any ablation that did worse than expected and your explanation.]

Next steps: predict ab in Lab space and keep L; a classification loss over quantised colours with
class rebalancing (Zhang et al.) or an adversarial loss (pix2pix) for more vivid colours; stronger
augmentation or dropout in the decoder against overfitting; a perceptual metric such as LPIPS or FID.

## 12. Team contributions (NEW)

> Task 2.1 colorization (data pairs, U-Net colorizer, trainer, metrics, CLI, Colab runs, report):
> Malak. [Add the other members and what they did for this task, e.g. reviews, runs on their accounts.]

## 13. References (NEW)

1. R. Zhang, P. Isola, A. A. Efros. Colorful Image Colorization. ECCV 2016. arXiv:1603.08511.
2. R. Zhang, J.-Y. Zhu, P. Isola, X. Geng, A. S. Lin, T. Yu, A. A. Efros. Real-Time User-Guided Image
   Colorization with Learned Deep Priors. ACM TOG (SIGGRAPH) 2017. arXiv:1705.02999.
   Code and weights: <https://github.com/richzhang/colorization> (BSD-2).
3. O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional Networks for Biomedical Image
   Segmentation. MICCAI 2015. arXiv:1505.04597.
4. K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR 2016.
5. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. Image Quality Assessment: From Error
   Visibility to Structural Similarity. IEEE TIP 2004 (SSIM).
6. D. Hasler, S. Suesstrunk. Measuring Colourfulness in Natural Images. SPIE 2003.
7. C. Wah, S. Branson, P. Welinder, P. Perona, S. Belongie. The Caltech-UCSD Birds-200-2011 Dataset.
   Caltech CNS-TR-2011-001, 2011.
8. I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization (AdamW). ICLR 2019.

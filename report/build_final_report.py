"""Build the final Team 7 report PDF (all three tasks).

The Milestone 1 report (report/Team7_Milestone1_Report.pdf, written and submitted in Milestone 1) is kept
byte-for-byte and placed in the middle. This script writes the cover/roadmap before it and the Milestone 2
chapters (colorization, captioning) plus the cross-cutting sections after it, renders them with headless
Chrome and merges the three PDFs with pypdf.

    .venv/Scripts/python.exe report/build_final_report.py
"""
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
M2 = ROOT / "report_assets" / "m2"
WANDB = ROOT / "report_assets" / "wandb"
M1_PDF = ROOT / "report" / "Team7_Milestone1_Report.pdf"
OUT = ROOT / "report" / "Team7_Final_Report.pdf"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

CSS = """
@page { size: A4; margin: 20mm 18mm; }
body { font-family: Calibri, Arial, sans-serif; font-size: 11pt; line-height: 1.38; color: #111; }
h1 { font-size: 21pt; margin: 0 0 8pt; border-bottom: 2px solid #1f3a5f; padding-bottom: 4pt; color: #1f3a5f; }
h2 { font-size: 15pt; margin: 16pt 0 5pt; color: #1f3a5f; }
h3 { font-size: 12pt; margin: 11pt 0 3pt; }
table { border-collapse: collapse; margin: 6pt 0 10pt; width: 100%; font-size: 10pt; }
th, td { border: 1px solid #999; padding: 3pt 6pt; text-align: left; vertical-align: top; }
th { background: #e6edf5; }
td.n, th.n { text-align: right; }
img { max-width: 100%; display: block; margin: 6pt auto; }
.cap { font-size: 9.5pt; text-align: center; color: #333; margin-bottom: 10pt; }
.box { border: 1px solid #1f3a5f; background: #f3f6fa; padding: 6pt 9pt; margin: 8pt 0; }
code { font-family: Consolas, monospace; font-size: 9.5pt; background: #f1f1f1; padding: 0 2pt; }
pre { font-family: Consolas, monospace; font-size: 9pt; background: #f1f1f1; padding: 6pt; white-space: pre-wrap; }
.pb { page-break-before: always; }
.cover { text-align: center; padding-top: 60mm; }
.cover h1 { font-size: 28pt; border: none; }
"""


def page(body: str) -> str:
    return f"<!doctype html><meta charset='utf-8'><style>{CSS}</style><body>{body}</body>"


def img(path: Path, caption: str, width: str = "100%") -> str:
    return (f"<img src='{path.as_uri()}' style='width:{width}'>"
            f"<div class='cap'>{caption}</div>")


FRONT = page(f"""
<div class='cover'>
<div>AIN SHAMS UNIVERSITY &mdash; FACULTY OF ENGINEERING</div>
<div>CSE 485 / CSE 488: Deep Learning &mdash; Final Project</div>
<h1>From Pixels to Language</h1>
<div style='font-size:15pt'>One CNN encoder for classification, colorization and image captioning<br>
on CUB-200-2011 with captions</div>
<p style='margin-top:30pt;font-size:14pt'><b>Team 7</b><br>Hla Waleed &middot; Malak Khaled &middot; Kenzy Tarek</p>
<p>Final report (Milestone 1 + Milestone 2)<br>Code: https://github.com/hla06/From-Pixels-to-Language</p>
</div>

<div class='pb'></div>
<h1>Report map</h1>
<p>The brief (Section 7) asks for thirteen items. The report is in three parts; the Milestone 1 report is the
part submitted on 1 Nov and is included unchanged.</p>
<table>
<tr><th>Brief section</th><th>Where</th></tr>
<tr><td>1 Introduction, 2 Data (EDA, cleaning, augmentation)</td><td>Part A (Milestone 1 report), plus Section B.1 for the colorization pairs</td></tr>
<tr><td>3 Models, 4 Experiments</td><td>Part A (classification and encoder); Part B Sections B.2 (colorization) and B.3 (captioning)</td></tr>
<tr><td>5 Hyperparameter tuning</td><td>Part A (Grid vs Random Search)</td></tr>
<tr><td>6 Experiment tracking</td><td>Part A (Weights &amp; Biases screenshots); Sections B.2.5 and B.3.5</td></tr>
<tr><td>7 Evaluation (metrics explained)</td><td>Part A; Sections B.2.4 and B.3.4</td></tr>
<tr><td>8 Explainability (Grad-CAM)</td><td>Part A (correct and wrong predictions)</td></tr>
<tr><td>9 Benchmarking</td><td>Part A (classification vs NTS-Net); Section C.1 (colorization vs Zhang et al.; captioning)</td></tr>
<tr><td>10 Final selection</td><td>Section C.2</td></tr>
<tr><td>11 Failures and limitations</td><td>Part A; Sections B.2.6, B.3.6 and C.3</td></tr>
<tr><td>12 Team contributions, 13 References</td><td>Sections C.4 and C.5</td></tr>
</table>

<h2>Results at a glance</h2>
<table>
<tr><th>Task</th><th>Final model</th><th>Test result</th></tr>
<tr><td>Classification (200 species, 5,794 test images)</td><td>ResNet-50 fine-tuned (<code>resnet50_finetune</code>)</td><td>80.70% top-1, 80.60% macro F1</td></tr>
<tr><td>Colorization (5,790 RGB test images)</td><td>U-Net on the Task 1 ResNet-50 (<code>color_resnet50_finetune</code>)</td><td>PSNR 24.65 dB, MAE 11.46/255, SSIM 0.9360 (gray baseline: 22.90 dB)</td></tr>
<tr><td>Captioning (5,794 test images)</td><td>Frozen ResNet-50 + 3-layer Transformer decoder</td><td>BLEU-4 0.4939, ROUGE-L 0.6107</td></tr>
</table>
<p>Commands to reproduce every result are in <code>README.md</code>; the same encoder checkpoint
(<code>resnet50_finetune.pt</code>) backs all three tasks.</p>

<div class='pb'></div>
<h1 style='font-size:26pt;text-align:center;margin-top:90mm'>Part A<br>Milestone 1: EDA, classification and encoder training</h1>
<p style='text-align:center'>The Milestone 1 report follows, unchanged from the 1 Nov submission.</p>
""")


def b_part() -> str:
    cap_loss = M2 / "caption_loss_curves.png"
    return page(f"""
<h1>Part B &mdash; Milestone 2</h1>

<h2>B.1 Data for the two new tasks</h2>
<p><b>Colorization pairs.</b> The dataset ships no grayscale/colour pairs, so they are built on the fly from the
same CUB images: the grayscale input is the ITU-R 601 luma of the image (PIL &ldquo;L&rdquo; mode), repeated to
three channels and ImageNet-normalised because the Task 1 encoder expects that input; the target is the original
colour image. CUB has 11,788 images; 8 (4 train, 4 test) are stored as grayscale files and have no colour target,
so they were dropped, leaving <b>4,792 train, 1,198 validation and 5,790 test</b> pairs. The test set therefore
holds 5,790 images for colorization against 5,794 for classification and captioning. Train and validation use the
stratified split of Task 1 with the same seed (42), so the ResNet-50 encoder never saw a validation or test image
in Task 1 either. Augmentation is geometric only (random resized crop, horizontal flip), applied to the colour
image <i>before</i> the gray input is derived, so input and target always show the same pixels. Colour jitter,
used for classification, is deliberately not applied: it would change the ground-truth colours the model must learn.</p>
<p><b>Captions.</b> The <code>description</code> field is one string of ten captions joined by newlines. Cleaning
(documented in Part A): split on newlines and drop blanks; Unicode NFKC normalisation and lower-casing; punctuation
removed (apostrophes deleted, other symbols to spaces, hyphenated words split); a conservative typo map built from
training captions only (323 corrections of words with six or more letters, roughly 75&ndash;80% precision on the
corrections we inspected); duplicates and very short or long captions kept. The captioning vocabulary has 1,978
tokens (minimum frequency 2); captions are padded or truncated to 60 tokens with start, end and padding tokens.
Reference captions are passed through the same cleaning before scoring (see B.3.6, failure 5).</p>

<h2 class='pb'>B.2 Task 2.1 &mdash; Image colorization</h2>
<h3>B.2.1 Model</h3>
<p>A U-Net whose encoder is a Milestone 1 encoder (ResNet-50 or ScratchCNN). The encoder's five feature maps
(strides 2 to 32) are the skip connections; the decoder upsamples bilinearly, concatenates the skip and applies two
3&times;3 conv + BatchNorm + ReLU blocks per stage (256&rarr;128&rarr;64&rarr;32 channels). The input image is
concatenated again before the last block so colour boundaries follow full-resolution edges, and a 1&times;1 conv with a
sigmoid outputs RGB in [0, 1]. The ResNet-50 variant has 32.5M parameters (23.5M encoder, 9.0M decoder); the
ScratchCNN variant 4.7M.</p>
<pre>gray 224x224 (x3, ImageNet-normalised)
 ResNet-50 encoder (Task 1 checkpoint)
   stem   64 x112x112 --------------------------.
   layer1 256 x56x56  ----------------------.    |
   layer2 512 x28x28  ------------------.   |    |
   layer3 1024x14x14  --------------.   |   |    |
   layer4 2048x7x7                  |   |   |    |
 decoder: up + concat skip + 2xConv  v   v   v    v
 upsample to 224, concat input image, conv block, 1x1 conv, sigmoid  ->  RGB</pre>
<p><b>Why skip connections:</b> the encoder downsamples 32&times;; without skips the decoder would rebuild edges from
a 7&times;7 map and colour would bleed across object borders. <b>Why RGB output instead of Lab:</b> many colorization
papers predict only the a/b chroma channels and copy the input lightness. We predict RGB so the network reuses the
Task 1 encoder unchanged and trains with a plain L1 loss; the cost is that it must also reproduce a luminance it
already receives, which adds a little error to every metric. An ab-only head is listed under future work.
Design pattern: the encoder sits behind the shared <code>Encoder</code> interface and the model registry, so swapping
ResNet-50 for ScratchCNN is a config change (<code>encoder.name</code>), not a code change (Strategy + Registry).</p>

<h3>B.2.2 Training</h3>
<p>L1 loss, AdamW, cosine learning-rate schedule with a one-epoch warm-up, the encoder learning rate ten times lower
than the decoder's for fine-tuned runs, mixed precision on a Colab T4, seed 42, up to 30 epochs with early stopping on
validation PSNR (patience 7); the best checkpoint is the one with the highest validation PSNR. The main run stopped
at epoch 26 and kept the epoch-19 weights (validation PSNR 24.79 dB).</p>
{img(M2 / 'nbimg_cell17_0.png', 'Figure B1. Loss (dashed = train, solid = validation), validation PSNR and validation SSIM of all five colorization runs.')}
<p>Training loss keeps falling while validation PSNR flattens after roughly epoch 8 for the pretrained runs: the
decoder starts to memorise the colours of the training images, which is why early stopping was used.</p>

<h3>B.2.3 Experiments (ablations)</h3>
<table>
<tr><th>Run</th><th>Encoder init</th><th>Encoder trained?</th><th>Loss</th><th class='n'>Test PSNR</th><th class='n'>MAE (0-255)</th><th class='n'>SSIM</th><th class='n'>Colorfulness</th></tr>
<tr><td>gray image unchanged (baseline)</td><td>-</td><td>-</td><td>-</td><td class='n'>22.90</td><td class='n'>14.76</td><td class='n'>0.9326</td><td class='n'>0.0</td></tr>
<tr><td><b>color_resnet50_finetune (reported final)</b></td><td>Task 1 ResNet-50</td><td>yes</td><td>L1</td><td class='n'>24.65</td><td class='n'>11.46</td><td class='n'>0.9360</td><td class='n'>24.4</td></tr>
<tr><td>color_resnet50_frozen</td><td>Task 1 ResNet-50</td><td>no</td><td>L1</td><td class='n'>24.51</td><td class='n'>11.55</td><td class='n'>0.9347</td><td class='n'>25.9</td></tr>
<tr><td>color_resnet50_random</td><td>random</td><td>yes</td><td>L1</td><td class='n'>24.00</td><td class='n'>12.50</td><td class='n'>0.9325</td><td class='n'>16.1</td></tr>
<tr><td>color_scratch_cnn</td><td>Task 1 ScratchCNN</td><td>yes</td><td>L1</td><td class='n'>24.19</td><td class='n'>12.17</td><td class='n'>0.9338</td><td class='n'>17.6</td></tr>
<tr><td>color_resnet50_ssim</td><td>Task 1 ResNet-50</td><td>yes</td><td>L1 + 0.2(1&minus;SSIM)</td><td class='n'><b>24.86</b></td><td class='n'><b>11.27</b></td><td class='n'><b>0.9410</b></td><td class='n'>24.2</td></tr>
</table>
<ul>
<li><b>Task 1 encoder vs random init (24.65 vs 24.00 dB):</b> the classification encoder helps colorization; recognising
the species and the scene is what decides the colour. The random-init model is also the least colourful (16.1).</li>
<li><b>Fine-tuned vs frozen (24.65 vs 24.51 dB):</b> adapting the encoder gives only +0.14 dB, about as large as one
run's noise, so the main benefit comes from the pretrained features themselves, not from adapting them.</li>
<li><b>ResNet-50 vs ScratchCNN (24.65 vs 24.19 dB):</b> the classification gap (80.7% vs 17.3% top-1) shrinks to
0.5 dB here, because colour depends more on low-level cues and the decoder carries much of the work.</li>
<li><b>L1 vs L1 + SSIM (24.65 vs 24.86 dB):</b> the structural term helps on every error metric.</li>
</ul>

<h3>B.2.4 Evaluation and interpretation</h3>
<p><b>PSNR</b> (dB) = 10 log<sub>10</sub>(1/MSE): it punishes large colour errors, so it rewards safe, desaturated guesses.
<b>MAE</b> is the mean absolute pixel error in 8-bit levels. <b>SSIM</b> compares local luminance, contrast and
structure. <b>Colorfulness</b> (Hasler &amp; S&uuml;sstrunk) is not an error; the ground truth scores 38.5 and lower means
washed-out predictions.</p>
<ul>
<li>PSNR +1.75 dB over the gray baseline (24.65 vs 22.90): about 33% lower mean squared error.</li>
<li>MAE 11.5 vs 14.8 grey levels: 22% lower average error per pixel and channel.</li>
<li>SSIM is only +0.003 (0.9360 vs 0.9326). This is expected: the gray image already has the right structure and
almost the right luminance, so even the baseline scores 0.93; SSIM mainly shows the model did not blur the image.</li>
<li>Colorfulness 24.4 vs 38.5: predictions are about 37% less colourful. An L1 loss on an ambiguous task (a bird could
be red or yellow) is minimised by a muted, averaged colour, and PSNR rewards that behaviour.</li>
<li>Best validation PSNR 24.79 dB vs 24.65 dB on test: almost no drop on the held-out split.</li>
</ul>
{img(M2 / 'nbimg_cell20_3.png', 'Figure B2. Inference on a new photograph that is not in CUB (its species may still be one of the 200 CUB species): gray input, colourised output, original.', '85%')}

<h3>B.2.5 Experiment tracking</h3>
<p>Every colorization run is logged to Weights &amp; Biases (project <code>pixels-to-language</code>, group
<code>m2-colorization</code>): the full config (encoder, freeze flag, Task 1 checkpoint, learning rates, loss),
per-epoch train and validation loss, PSNR, SSIM, MAE and learning rate, and the best checkpoint as the artifact
<code>&lt;run&gt;-best</code>. Figure B1 is drawn from the tracked per-epoch history of the five runs; the run
configurations are the YAML files in <code>configs/colorization/</code>. The colorization runs were logged from a
team member's W&amp;B account, separate from the Milestone 1 workspace shown in Part A.</p>
{img(M2 / 'wandb_color_runs.jpg', 'Figure B2a. W&amp;B runs table for the colorization project (team member account). It lists five runs: the from-scratch CNN (still running when the screenshot was taken), the frozen-encoder run, an earlier frozen-encoder run that crashed and was re-run, the random-initialised encoder and the fine-tuned encoder.', '85%')}
{img(M2 / 'wandb_color_val_curves.jpg', 'Figure B2b. W&amp;B validation curves (SSIM, PSNR, MAE per epoch) for the logged runs. The random-initialised encoder (red) stays below the Task 1 encoders in PSNR and above them in MAE.', '85%')}
{img(M2 / 'wandb_color_train_curves.jpg', 'Figure B2c. W&amp;B validation loss, training PSNR and training loss for the same runs.', '85%')}

<h3>B.2.6 Failures and limitations</h3>
<ul>
<li>Muted colours (colorfulness 24 vs 38), a direct consequence of the L1 loss.</li>
<li>The worst test images (PSNR about 10&ndash;13 dB) show large, strongly coloured backgrounds the gray image
cannot reveal (orange or golden water, bright yellow-green foliage) and iridescent plumage such as a hummingbird.
The model predicts the most common training backgrounds (blue sky, grey-green foliage), so every background pixel is
wrong. These are ambiguity failures, not bugs: a plausible but different colour is scored as an error.</li>
<li>The best images are near-gray scenes (grey water, white and black birds) where the baseline is already close.</li>
<li>Overfitting after about epoch 8 (train PSNR 27.6 dB vs validation 24.7 dB for the main run).</li>
<li>PSNR and MAE punish plausible alternatives; no perceptual metric (LPIPS, FID) or user study was run.</li>
<li>An early trial notebook with a first colorization run (test PSNR 22.6 dB, W&amp;B in offline mode, stale configs)
was removed from the repository so that all reported numbers come from the final configs.</li>
</ul>
<p><b>Next steps:</b> predict ab in Lab space and keep L; a classification loss over quantised colours with class
rebalancing (Zhang et al.) or an adversarial loss (pix2pix) for more vivid colours; decoder dropout or stronger
augmentation against overfitting; LPIPS or FID for a perceptual score.</p>

<h2 class='pb'>B.3 Task 2.2 &mdash; Image captioning</h2>
<h3>B.3.1 Model</h3>
<p>The visual encoder is the Task 1 ResNet-50 (<code>resnet50_finetune.pt</code>) with the classification head removed
and all parameters <b>frozen</b>, as the brief requires. Its last feature map is not pooled: the 2048&times;7&times;7 grid
is projected to the decoder width and used as 49 image tokens, so cross-attention can look at different regions.
The decoder is a Transformer with masked self-attention over the tokens generated so far and cross-attention to the
image tokens.</p>
<pre>image -> frozen ResNet-50 -> 2048x7x7 -> linear projection -> 49 image tokens
 &lt;start&gt; w1 w2 ... -> embedding + positions -> [masked self-attn -> cross-attn -> FFN] x3 -> linear -> next word</pre>
<table>
<tr><th>Component</th><th>Setting</th></tr>
<tr><td>Encoder</td><td>frozen ResNet-50, 2048&times;7&times;7 spatial features</td></tr>
<tr><td>Decoder</td><td>Transformer, d_model 512, 8 heads, 3 layers, feed-forward 2048, dropout 0.1</td></tr>
<tr><td>Vocabulary / max length</td><td>1,978 tokens (min frequency 2) / 60 tokens</td></tr>
<tr><td>Training</td><td>AdamW, learning rate 1e-4, weight decay 1e-4, batch 32, gradient clipping 5.0, cross-entropy with padding ignored, teacher forcing, seed 42, 20 epochs maximum, patience 5</td></tr>
<tr><td>Generation</td><td>autoregressive greedy decoding (arg-max token at each step) until the end token or 60 tokens</td></tr>
</table>
<p><b>Masking and teacher forcing.</b> A causal mask stops position <i>t</i> from attending to later words, so training on
whole sentences in parallel matches generation. During training the decoder receives the ground-truth previous word
(teacher forcing); at test time it receives its own previous prediction, so errors can compound. Validation loss
(teacher-forced) therefore does not fully predict how the generated captions read.</p>

<h3>B.3.2 Decoder selection: LSTM first, then Transformer</h3>
<p>An LSTM decoder on the same frozen features was tried first. Over nine epochs its training loss fell from 2.03 to
1.62 while its validation loss bottomed at 2.2818 (epoch 4) and then rose; more importantly, generated captions were
often repeated or near-identical across different images. We moved to a Transformer decoder, whose best validation
loss was 2.3274 (epoch 5). <b>No LSTM checkpoint or test BLEU/ROUGE-L was kept, so the LSTM versus Transformer
comparison rests on the validation-loss history and on qualitative inspection only; we make no numerical claim about
the LSTM's test scores.</b></p>
{img(cap_loss, 'Figure B3. Transformer captioner training and validation loss per epoch (best validation loss at epoch 5).', '75%')}

<h3>B.3.3 Training run and stopping rule</h3>
<p>The reported checkpoint is the epoch-5 checkpoint of a first run configured for 20 epochs with patience 20 and
stopped by hand after nine epochs, because validation loss rose after epoch 5 (mild overfitting). The configuration
now has <code>patience: 5</code> so that early stopping is a documented rule; the test scores below come from the
manually stopped run, not from a patience-based stop.</p>

<h3>B.3.4 Evaluation</h3>
<table>
<tr><th>Metric</th><th class='n'>Score</th><th>What it measures</th></tr>
<tr><td>BLEU-1</td><td class='n'>0.9006</td><td>unigram precision: are the generated words found in the references</td></tr>
<tr><td>BLEU-2</td><td class='n'>0.7602</td><td>unigram + bigram precision</td></tr>
<tr><td>BLEU-3</td><td class='n'>0.6203</td><td>up to trigrams</td></tr>
<tr><td>BLEU-4</td><td class='n'>0.4939</td><td>up to 4-grams: how well word order and phrases match</td></tr>
<tr><td>ROUGE-L</td><td class='n'>0.6107</td><td>longest common subsequence with the references (word-order overlap)</td></tr>
</table>
<p>Scores are corpus-level (nltk <code>corpus_bleu</code>) over the 5,794 test images, each scored against its ten
cleaned reference captions; ROUGE-L from our implementation equals the <code>rouge-score</code> package. BLEU-1 is
high because the captions use a small, repetitive vocabulary (&ldquo;this bird has a &hellip; crown and a &hellip; belly&rdquo;);
BLEU-4 is the more demanding number. High n-gram overlap does not prove every attribute is correct, so we also
inspect examples.</p>
{img(M2 / 'caption_examples.png', 'Figure B4. Generated captions next to reference captions for eight test images.', '62%')}
<p>The model usually gets broad attributes right (crown, belly and body colour, bill colour: the red-headed finch, the
red-and-black flycatcher, the gull) and gets details wrong or generic (the kingfisher is described by crown and throat
but not by its long bill). Generated captions
are descriptions, not species identifications.</p>

<h3>B.3.5 Experiment tracking and reproducibility</h3>
<p>Captioning runs log hyperparameters, per-epoch train and validation loss, test metrics and the best checkpoint
(artifact <code>transformer-captioner-best</code>) through the same tracker used in Task 1 (Weights &amp; Biases,
project <code>pixels-to-language</code>, group <code>m2-captioning</code>); the tracker block is in
<code>configs/transformer_captioning.yaml</code>. Inference:
<code>python -m src.cli predict --task caption --image path/to/bird.jpg</code>, which needs
<code>resnet50_finetune.pt</code> and <code>best_transformer_captioner.pt</code>. Figures and corrected scores are
regenerated with <code>python -m src.cli caption-figures</code>.</p>
{img(M2 / 'wandb_caption_loss.png', 'Figure B4a. W&amp;B training and validation loss of the captioning run over nine epochs. Validation loss is lowest at epoch 5 (about 2.33), which is the reported checkpoint, and rises slowly afterwards while training loss keeps falling (overfitting).', '85%')}

<h3>B.3.6 Failures and limitations</h3>
<ol>
<li><b>LSTM decoder dropped:</b> overfit after epoch 4 and produced repeated captions (B.3.2).</li>
<li><b>First Transformer run stopped by hand</b> with patience 20; fixed by patience 5 (B.3.3).</li>
<li><b>No external benchmark.</b> A published captioning model was downloaded for a same-split comparison but its run
on the 5,794 test images took too long and produced no scores. The teaching staff agreed it is enough to state this;
the captioning scores are therefore reported without an external reference.</li>
<li><b>No LSTM test scores</b> were retained (B.3.2).</li>
<li><b>Scoring bug found and fixed.</b> References were first scored exactly as loaded (punctuation and capitals kept,
e.g. &ldquo;beak,&rdquo;), so whitespace tokens never matched the clean generated words; BLEU and ROUGE-L were
understated (earlier reading: BLEU 0.4894 sentence-level, ROUGE-L 0.5757, while the <code>rouge-score</code> package
gave 0.6106). References now go through the same cleaning as training captions and custom and package ROUGE-L agree
(0.6107). Any earlier figure in the team's notes with BLEU 0.4894 / ROUGE-L 0.5757 is superseded.</li>
<li>Greedy decoding only; beam search was not implemented. Validation loss rises after epoch 5 (mild overfitting).
Some generated attributes differ from the references and some outputs are generic.</li>
</ol>
<p><b>Next steps:</b> beam search, longer training with the patience-5 rule and more regularisation, fine-tuning the
last encoder block, and a same-split comparison with a pretrained captioner such as BLIP.</p>
""")


def c_part() -> str:
    return page(f"""
<h1>Part C &mdash; Benchmarking, selection, failures, contributions, references</h1>

<h2>C.1 Benchmarking</h2>
<p><b>Classification</b> (details in Part A): the ResNet-50 baseline in the NTS-Net paper reaches 84.5% on CUB-200-2011
with 448&times;448 inputs and longer training; our fine-tuned ResNet-50 reaches 80.7% at 224&times;224. The gap comes mainly
from input resolution and training budget (free Colab T4, 30 epochs).</p>
<p><b>Colorization.</b> We ran the open-source pretrained colorizers of Zhang et al. (ECCV 2016 and SIGGRAPH 2017,
code and weights from github.com/richzhang/colorization) on <b>the same 5,790 test images</b>, with the same
224&times;224 centre crop, the same grayscale information (their Lab lightness is computed from the same gray image our
model sees) and the same metric code on RGB in [0, 1] (<code>python -m src.cli color-benchmark</code>).</p>
<table>
<tr><th>Model</th><th>Trained on</th><th class='n'>PSNR</th><th class='n'>MAE (0-255)</th><th class='n'>SSIM</th><th class='n'>Colorfulness</th></tr>
<tr><td>Ours (color_resnet50_finetune)</td><td>CUB train, 4,792 images</td><td class='n'><b>24.65</b></td><td class='n'><b>11.46</b></td><td class='n'><b>0.9360</b></td><td class='n'>24.4</td></tr>
<tr><td>Zhang et al. ECCV16</td><td>ImageNet, 1.3M images</td><td class='n'>21.96</td><td class='n'>15.15</td><td class='n'>0.9249</td><td class='n'>39.3</td></tr>
<tr><td>Zhang et al. SIGGRAPH17 (no hints)</td><td>ImageNet, 1.3M images</td><td class='n'>23.84</td><td class='n'>12.36</td><td class='n'>0.9360</td><td class='n'>29.1</td></tr>
<tr><td>Gray image unchanged</td><td>-</td><td class='n'>22.90</td><td class='n'>14.76</td><td class='n'>0.9326</td><td class='n'>0.0</td></tr>
</table>
{img(M2 / 'nbimg_cell17_2.png', 'Figure C1. Same test images: grayscale input, ours, Zhang ECCV16, Zhang SIGGRAPH17, ground truth.', '88%')}
<p>Our model scores higher on PSNR and MAE, which does not mean it looks better: Figure C1 shows that the ECCV16 model
produces vivid, more realistic-looking colour (colorfulness 39.3 vs 24.4) but is penalised when a vivid colour is
wrong (the brown albatross), while our L1 regression gives muted but &ldquo;safe&rdquo; colours that PSNR rewards. Further
sources of difference: our model was trained on birds only (4,792 images) against 1.3M general images; Zhang's models
predict only ab and keep the input lightness exactly while ours must reproduce it; ECCV16 uses a class-rebalanced
classification loss over 313 colour bins designed for vividness.</p>
<p><b>Captioning.</b> <b>No external benchmark was run.</b> A pretrained captioning model was downloaded but never
completed a run on the 5,794 test images (too slow on the available hardware), and the teaching staff agreed that
stating this is sufficient. We therefore report BLEU-1 to BLEU-4 and ROUGE-L only, without a published reference
for CUB captions on this split, and we do not claim any ranking against other captioners.</p>

<h2>C.2 Final model selection</h2>
<ul>
<li><b>Classification / encoder: ResNet-50 fine-tuned</b> &mdash; chosen on validation accuracy (79.73%), not on test
accuracy; test 80.70%. It also backs the other two tasks.</li>
<li><b>Colorization: <code>color_resnet50_finetune</code></b> &mdash; the Task 1 ResNet-50 fine-tuned with a 10&times; lower
encoder learning rate, L1 loss, checkpoint chosen on validation PSNR. The L1 + SSIM ablation
(<code>color_resnet50_ssim</code>) finished with higher validation and test scores (24.86 vs 24.65 dB; SSIM 0.941 vs
0.936) and is the strongest variant we trained; we recommend it for future use. We report
<code>color_resnet50_finetune</code> as the final model because it was finished and evaluated first and every
qualitative result, the benchmark comparison and the shared checkpoint were produced with it; the 0.21 dB gap is small
next to the 1.75 dB gain over the gray baseline. We state plainly that this choice was not made by picking the
best validation score.</li>
<li><b>Captioning: frozen ResNet-50 + Transformer decoder</b> (epoch-5 checkpoint, best validation loss 2.3274),
preferred over the LSTM on validation behaviour and on the quality of generated captions (B.3.2).</li>
</ul>

<h2>C.3 What did not work (summary)</h2>
<p>Milestone 1 (full list in Part A and <code>outputs/NOTES.md</code>): Colab runs and checkpoints lost twice when the
runtime reset; <code>resnet18_tuned</code> that was not actually tuned; tuning that gave no gain at the full budget;
caption cleaning first too shallow, then too aggressive; the final model first picked on test accuracy and corrected to
validation accuracy. Milestone 2: the items in B.2.6 and B.3.6 &mdash; muted colours and background failures in
colorization; the LSTM decoder, the missing LSTM scores, the manually stopped run, the missing external captioning
benchmark and the raw-reference scoring bug in captioning.</p>

<h2>C.4 Team contributions</h2>
<table>
<tr><th>Member</th><th>Contribution</th></tr>
<tr><td><b>Hla Waleed</b></td><td>Project structure and CLI; Task 1 (EDA, caption cleaning, augmentation, ScratchCNN and transfer-learning
encoders, Grid and Random Search, Grad-CAM, W&amp;B tracking, Milestone 1 report); integration and review of the
Milestone 2 work; corrected caption scoring (cleaned references), the <code>caption-figures</code> command and
captioning figures; final report assembly.</td></tr>
<tr><td><b>Malak Khaled</b></td><td>Task 2.1 colorization: U-Net colorizer on the Task 1 encoder, grayscale/colour pair dataset, trainer
with W&amp;B tracking, PSNR/MAE/SSIM/colorfulness metrics, colorization CLI, the four ablation runs, the benchmark against Zhang et al.,
colorization tests and report text.</td></tr>
<tr><td><b>Kenzy Tarek</b></td><td>Task 2.2 captioning: caption dataset and vocabulary, LSTM baseline, frozen-encoder Transformer decoder, training and
evaluation, W&amp;B logging through the shared tracker, standard corpus BLEU-1 to 4 and ROUGE-L cross-check, captioning report text.</td></tr>
</table>
<p>Individual commits are in the GitHub history, each member committing from their own account.</p>

<h2>C.5 References</h2>
<ol>
<li>C. Wah et al. The Caltech-UCSD Birds-200-2011 Dataset. Caltech CNS-TR-2011-001, 2011.</li>
<li>S. Reed et al. Learning Deep Representations of Fine-Grained Visual Descriptions. CVPR 2016 (CUB captions).</li>
<li>Hugging Face datasets <code>Multimodal-Fatima/CUB_train</code> and <code>Multimodal-Fatima/CUB_test</code>.</li>
<li>K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR 2016.</li>
<li>O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.</li>
<li>R. Zhang, P. Isola, A. A. Efros. Colorful Image Colorization. ECCV 2016.</li>
<li>R. Zhang et al. Real-Time User-Guided Image Colorization with Learned Deep Priors. ACM TOG (SIGGRAPH) 2017.
Code and weights: https://github.com/richzhang/colorization (BSD-2).</li>
<li>Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. Image Quality Assessment: From Error Visibility to Structural
Similarity. IEEE TIP 2004.</li>
<li>D. Hasler, S. S&uuml;sstrunk. Measuring Colourfulness in Natural Images. SPIE 2003.</li>
<li>A. Vaswani et al. Attention Is All You Need. NeurIPS 2017.</li>
<li>K. Papineni et al. BLEU: a Method for Automatic Evaluation of Machine Translation. ACL 2002.</li>
<li>C.-Y. Lin. ROUGE: A Package for Automatic Evaluation of Summaries. ACL Workshop 2004.</li>
<li>I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization (AdamW). ICLR 2019.</li>
<li>R. R. Selvaraju et al. Grad-CAM: Visual Explanations from Deep Networks. ICCV 2017.</li>
<li>Project code: https://github.com/hla06/From-Pixels-to-Language</li>
</ol>
""")


def render(html: str, pdf: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "page.html"
        f.write_text(html, encoding="utf-8")
        subprocess.run([str(CHROME), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--print-to-pdf={pdf}", f.as_uri()],
                       check=True, capture_output=True, timeout=180)


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    parts = []
    for name, html in (("front", FRONT), ("b", b_part()), ("c", c_part())):
        p = tmp / f"{name}.pdf"
        render(html, p)
        parts.append(p)
    writer = PdfWriter()
    for src in (parts[0], M1_PDF, parts[1], parts[2]):
        for pg in PdfReader(str(src)).pages:
            writer.add_page(pg)
    writer.add_metadata({"/Title": "From Pixels to Language - Team 7 final report"})
    with open(OUT, "wb") as fh:
        writer.write(fh)
    print("pages:", len(PdfReader(str(OUT)).pages), "->", OUT)


if __name__ == "__main__":
    main()

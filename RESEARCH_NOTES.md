# Research Notes: Bridge Damage Segmentation Benchmark

**English** | [Bahasa Indonesia](CATATAN_PENELITIAN.md)

Updated: 28 December 2026 (3-seed results: 42, 123, 456)
Repo: `bridge-benchmark-cv`, branch `feat/multilabel-benchmark`

These notes summarize the whole project to date: aims, data, models, test
procedure, results, findings, limitations and remaining work. The manuscript was
submitted to *Automation in Construction* on 28 December 2026 (tag `v1.0-submission`).
The Indonesian version is the original; this file is a translation.

---

## 1. Summary

Four segmentation models were trained with the same protocol on DACL10k to
detect 19 types of bridge damage and components. The models were then tested on
three aspects besides accuracy: robustness to degraded images, generalization to
two other datasets without retraining, and speed.

Each model was trained with 3 seeds (42, 123, 456). The numbers below are means
over the three seeds.

Main results:

- **SegFormer is the most accurate on DACL10k** (mIoU 0.444 ± 0.003), significantly
  ahead of the other three models with the same sign in every seed.
- **That lead disappears on S2DS.** SegFormer, UNet-EffNet and DeepLabV3+ are
  tied (0.38–0.40); only YOLO11 falls behind. This holds for both threshold types.
- **On the corrosion data, SegFormer is significantly ahead of the other three models**
  for both threshold types.
- **DeepLabV3+ is fragile under blur** (0.402 drops to 0.165), consistently in all three seeds.
  SegFormer (0.345) and UNet-EffNet (0.328) hold up much better.
- **The fastest model is not the most accurate.** DeepLabV3+ runs at 127 FPS, SegFormer at 48 FPS
  (NVIDIA L4). All four exceed 30 FPS.
- **Severe corrosion is missed less often** than mild corrosion, in every model.
- **YOLO11 is the least stable across seeds** (mIoU SD 0.016; other models ≤ 0.005).

### Research questions (agreed 22 December 2026)

**Working title:** *Beyond Benchmark Accuracy: Robustness, Cross-Dataset Generalization,
and Efficiency of Segmentation Models for Bridge Damage Inspection*

**Common thread:** is the model that wins the benchmark also the most reliable for
bridge inspection?

| RQ | Question | Answer from the 3-seed results |
|---|---|---|
| **RQ1** Per-class accuracy | How do four model families (Transformer, two encoder-decoder CNNs, an instance segmentation model) compare on 19-class multi-label bridge damage segmentation, especially for small and rare classes? | Order SegFormer > UNet-EffNet > DeepLabV3+ > YOLO11; all six pairs significant and consistent. SegFormer is best in 13 classes, UNet-EffNet in 3 of 6 object classes. Small classes are hard for every model. |
| **RQ2** Robustness | Does the accuracy ranking hold when images suffer typical field corruptions (blur, noise, lighting)? | The top model stays on top, but a middle model can fall sharply: DeepLabV3+ (the fastest) drops to 0.165 under blur, below YOLO11. The noise comparison is limited to the three PyTorch models because YOLO11's augmentation differs. Multi-level test (7.3b): under JPEG the ranking reverses (UNet > SegFormer) and YOLO11 collapses. |
| **RQ3** Cross-dataset generalization | Does the DACL10k advantage hold on independently labelled datasets, without retraining? | It depends on the dataset: SegFormer's lead disappears on S2DS but holds on the corrosion data. Thresholds tuned on DACL10k do not transfer to other datasets and are not stable across seeds. No S2DS–DACL10k overlap (section 7.4b). |
| **RQ4** Practical relevance | How do accuracy, robustness, speed and the ability to catch severe damage trade off for real inspection? | All models exceed 30 FPS (L4); DeepLabV3+ is fastest but fragile under blur; severe corrosion is missed less often in every model. |
| RQ5 (optional) | How do the models behave on the Fisabilillah Bridge drone video? | Only if the video is obtained; qualitative. |

**Methodological contribution (not an RQ):** a single-seed benchmark can mislead. Two
claims from seed 42 fell ("UNet-EffNet is the most blur-robust", "SegFormer leads in 17
classes"), while the small UNet-EffNet vs DeepLabV3+ gap turned out to be consistent.

**Writing rules:**
- Write them as evaluation questions, not hypotheses: the RQs were set after the results came in.
- Claims follow the evidence: do not write "SegFormer is the best" without mentioning S2DS,
  or "YOLO11 is weakest under noise" without mentioning the augmentation difference.
- Only claim differences with `klaim_kuat = True` ("strong claim").

---

## 2. Status

| Stage | Status |
|---|---|
| Data split (manifest, seed 42) | Done |
| Conversion to multi-label | Done |
| Training 4 models × 3 seeds | Done |
| DACL10k evaluation + robustness | Done |
| Multi-level robustness (6 × 5 levels) | Done 23 December 2026 (section 7.3b) |
| External tests S2DS + corrosion | Done |
| FPS on one GPU | Done |
| Combined tables | Done |
| Extra seeds (123, 456): training, external tests, combined tables | Done 22 December 2026 |
| Final research questions (RQ) | Agreed 22 December 2026 (section 1) |
| S2DS–DACL10k overlap check | Done 22 December 2026: none found (section 7.4b) |
| DACL10k test–train neighbouring photo check | Done 23 December 2026: 47/791 test photos, small effect (section 7.4c) |
| Literature review | Done |
| Manuscript | Submitted to *Automation in Construction*, 28 December 2026 |
| Submitted version | Tag `v1.0-submission` (commit `622cbfd`) |

---

## 3. Data

### 3.1 DACL10k (main training and test data)

Concrete bridge inspection photos with polygon annotations, 19 classes:

- **Damage (13, following the official taxonomy):** crack, alligator crack, efflorescence,
  exposed rebars, graffiti, hollowareas, rockpocket, rust, spalling,
  washouts/concrete corrosion, weathering, wetspot, cavity
- **Objects/components (6):** bearing, drainage, expansion joint, protective equipment,
  joint tape, restformwork

**Data split.** The official DACL10k test set has no labels, so the official
train + validation images were re-split 80:10:10 with seed 42:

| Split | Images |
|---|---|
| Train | 6328 |
| Val | 791 |
| Test | 791 |

The image list of each split is stored in manifest files (`data/dacl10k/manifest_*.csv`)
so that every model uses exactly the same split.

**Multi-label.** About 20% of labelled pixels have two or more classes (for example
rust on exposed rebars). The old format stored only one class per pixel, so part of
the labels was lost (exposed rebars lost about 66% of its pixels). The targets were
therefore changed to 19 separate channels, one per class.

### 3.2 S2DS (external test)

- 743 images; the 4 classes that match DACL10k are used:
  crack (crack + alligator crack combined), spalling, rust, efflorescence.
- Only one label per pixel, so a "lenient" IoU is also computed that does not
  penalize predictions on pixels labelled with another class.
- **License: academic use only, no redistribution.** The data is downloaded only
  to the Colab runtime (`/content`), and is not stored on the shared Drive
  or on GitHub.

### 3.3 Corrosion Condition State (external test)

- 440 images; 8 were excluded because their masks are not aligned with the photo. **432 are used.**
- Labels 1 = Fair, 2 = Poor, 3 = Severe, all mapped to the rust class.
- Recall per severity level is also computed.
- The dataset authors deliberately did not label light rust and rust flakes,
  so some "false positives" may actually be rust.

---

## 4. Models

| Model | Architecture | Initial weights | Parameters |
|---|---|---|---|
| SegFormer | MiT-B2 (Transformer) | ADE20K (segmentation) | 27.4 M |
| DeepLabV3+ | ResNet-50 | ImageNet (classification) | 26.7 M |
| UNet-EffNet | EfficientNet-B4 | ImageNet (classification) | 20.2 M |
| YOLO11 | YOLO11m-seg (instance segmentation) | COCO (instance segmentation) | 22.4 M |

Six to seven models were planned at first. This was cut to 4 so that the analysis could go
further. UNet-ResNet101 and YOLOv8 were deferred.

---

## 5. Training protocol

The same for all models except where marked.

| Setting | Value |
|---|---|
| Image size | 512 × 512 |
| Batch | 8 |
| Maximum epochs | 50, early stopping after 10 epochs without improvement |
| Optimizer | AdamW, lr 1e-4 |
| Warmup | 3 epochs |
| lr schedule | Cosine (PyTorch); linear to lrf 0.01 (YOLO11) |
| Loss | 0.5 BCE + 0.5 Dice, per-class sigmoid (PyTorch); Ultralytics default loss (YOLO11) |
| Precision | Mixed precision (AMP) |
| Seeds | 42, 123, 456 (one run per seed) |

**Augmentation differs between the two groups (important for the robustness analysis):**

- **PyTorch (SegFormer, DeepLabV3+, UNet):** flip, 90° rotation, brightness/contrast
  ±0.3, color jitter, and **Gaussian/ISO noise (p = 0.2)**. No blur.
- **YOLO11:** Ultralytics default augmentation (mosaic, HSV, translate, scale, flip),
  **no noise**. Ultralytics' built-in light albumentations augmentation (including
  blur with probability 0.01) is inactive because albumentations is pinned at 1.4.3.

YOLO11 also uses `warmup_bias_lr = 0`, because the default of 0.1 is too large
for AdamW, and `overlap_mask = False` so that overlapping masks are not clipped.

**Training history:**

| Model | Seed | Epochs run | Best epoch | Time | GPU |
|---|---|---|---|---|---|
| SegFormer | 42 | 50 | 43 | 210 min | not recorded |
| SegFormer | 123 | 50 | 50 | 212 min | L4 |
| SegFormer | 456 | 50 | 43 | 212 min | L4 |
| DeepLabV3+ | 42 | 43 (early stop) | 33 | 219 min | not recorded |
| DeepLabV3+ | 123 | 42 (early stop) | 32 | 231 min | T4 |
| DeepLabV3+ | 456 | 50 | 40 | 203 min | T4 (epochs 1–29), then L4 |
| UNet-EffNet | 42 | 50 | 46 | 199 min | not recorded |
| UNet-EffNet | 123 | 50 | 46 | 197 min | L4 |
| UNet-EffNet | 456 | 49 (early stop) | 39 | 194 min | L4 |
| YOLO11 | 42 | 43 (early stop) | 33 | 72 min | L4 |
| YOLO11 | 123 | 42 (early stop) | 32 | 152 min | T4 |
| YOLO11 | 456 | 50 | 42 | 151 min | T4 (epochs 1–32), then L4 |

Training times cannot be compared between models because the GPUs differ. Runs that
were interrupted resumed from the last checkpoint; switching GPU mid-run did not
change the training settings. The GPU column in `benchmark_runs.csv` holds the GPU of
the last session (the evaluation session).

---

## 6. Evaluation protocol

### 6.1 DACL10k (internal)

- Per-class metrics: IoU, F1, precision, recall. All pixels are evaluated.
- **False alarm:** the share of unlabelled pixels marked as any class.
- Thresholds: 0.5 for the PyTorch models, confidence 0.25 for YOLO11.
- YOLO11 (instance) predictions are converted to per-class masks by merging
  all instances of the same class.

### 6.2 Robustness

The same test data is corrupted with a fixed seed, so all models are
tested on identical degraded images:

| Corruption | Setting |
|---|---|
| Blur | Gaussian blur, kernel 7–11 |
| Noise | Gaussian noise, variance 80–150 |
| Brightness | Brightness ±0.5, contrast ±0.4 |

### 6.3 External tests

- Models are tested **without retraining**.
- **Each model's threshold is tuned on DACL10k validation** (not on the test data) and gives
  the main result. The default thresholds (0.5 / 0.25) are reported as a sensitivity analysis.
- Thresholds were tuned per run (seed 42 / 123 / 456): SegFormer 0.30 / 0.15 / 0.25;
  DeepLabV3+ 0.35 / 0.45 / 0.30; UNet-EffNet 0.40 / 0.40 / 0.25; YOLO11
  0.15 / 0.15 / 0.25. The best threshold changes across seeds, although validation mIoU
  around the best threshold is almost flat.
- Statistics: 10,000 bootstrap resamples at image level, pairwise comparisons between
  models, Holm correction. Model score = mean of the three seeds; the bootstrap uses
  the same image samples for all seeds and models.
- **Claim rule:** a difference is claimed only if it is significant after Holm correction
  **and** has the same sign in all three seeds (`klaim_kuat`).
- Because the share of damage differs between datasets, IoU cannot be compared directly
  across datasets. Prevalence, recall and false positive rate (fpr) are also reported.

### 6.4 Speed

- All four models were re-measured on **one GPU (NVIDIA L4)**.
- Batch 1, 512 × 512, float32, timed up to the final mask (YOLO11 includes NMS).
- The same 8 test images for all models, 5 rounds × 200 images, models
  measured in turn. The median is reported.

---

## 7. Results

All numbers in this section are means over 3 seeds (42, 123, 456), ± SD across seeds.

### 7.1 DACL10k summary (test, 791 images)

| Model | mIoU | F1 | Precision | Recall | False alarm | FPS (L4) |
|---|---|---|---|---|---|---|
| SegFormer | **0.444 ± 0.003** | **0.586** | **0.630** | **0.555** | **0.098** | 48 |
| UNet-EffNet | 0.419 ± 0.004 | 0.561 | 0.599 | 0.543 | 0.113 | 50 |
| DeepLabV3+ | 0.402 ± 0.005 | 0.547 | 0.588 | 0.526 | 0.116 | **127** |
| YOLO11 | 0.352 ± 0.016 | 0.490 | 0.551 | 0.467 | 0.160 | 64 |

mIoU per seed: SegFormer 0.441 / 0.444 / 0.448; UNet-EffNet 0.416 / 0.418 / 0.423;
DeepLabV3+ 0.407 / 0.401 / 0.397; YOLO11 0.354 / 0.336 / 0.368.

Pairwise tests (19 classes, both threshold types): **all six pairs differ
significantly with the same sign in all three seeds.** The order is SegFormer >
UNet-EffNet > DeepLabV3+ > YOLO11. The UNet-EffNet vs DeepLabV3+ gap is small
(0.016) but consistent. With one seed, this pair was not yet shown to differ.

### 7.2 Per-class IoU (DACL10k test)

| Class | YOLO11 | SegFormer | DeepLabV3+ | UNet-EffNet |
|---|---|---|---|---|
| crack | 0.211 | **0.282** | 0.250 | 0.246 |
| alligator crack | 0.312 | **0.482** | 0.414 | 0.351 |
| efflorescence | 0.321 | **0.417** | 0.372 | 0.391 |
| exposed rebars | 0.223 | **0.509** | 0.491 | 0.470 |
| graffiti | 0.607 | **0.738** | 0.657 | 0.681 |
| hollowareas | 0.492 | **0.543** | 0.471 | 0.503 |
| joint tape | 0.287 | **0.365** | 0.308 | 0.337 |
| restformwork | 0.291 | **0.354** | 0.300 | 0.321 |
| rockpocket | 0.078 | 0.141 | **0.172** | 0.161 |
| rust | 0.414 | **0.515** | 0.479 | 0.477 |
| spalling | 0.380 | **0.421** | 0.399 | 0.397 |
| washouts/concrete corrosion | 0.076 | 0.073 | **0.111** | 0.085 |
| weathering | 0.318 | **0.383** | 0.334 | 0.343 |
| wetspot | 0.130 | **0.255** | 0.198 | 0.190 |
| cavity | 0.072 | 0.143 | 0.099 | **0.152** |
| bearing | 0.671 | 0.717 | 0.670 | **0.728** |
| drainage | 0.576 | 0.690 | 0.583 | **0.713** |
| expansion joint | 0.591 | 0.660 | 0.648 | **0.672** |
| protective equipment | 0.645 | **0.752** | 0.674 | 0.738 |
| **Mean** | 0.352 | **0.444** | 0.402 | 0.419 |

Mean of 3 seeds. SegFormer is best in 13 of 19 classes, UNet-EffNet in 4
(including 3 of 6 object classes), DeepLabV3+ in 2. With seed 42 alone,
SegFormer was best or tied in 17 classes; part of that per-class lead
turned out to be unstable. Small classes (washouts, cavity, rockpocket, crack) are hard
for every model.

### 7.3 Robustness (mIoU, DACL10k test)

| Model | Clean | Blur | Noise | Brightness |
|---|---|---|---|---|
| SegFormer | **0.444** | **0.345 ± 0.002** | **0.431 ± 0.005** | **0.419 ± 0.003** |
| UNet-EffNet | 0.419 | 0.328 ± 0.026 | 0.405 ± 0.002 | 0.389 ± 0.005 |
| DeepLabV3+ | 0.402 | 0.165 ± 0.012 | 0.377 ± 0.005 | 0.369 ± 0.004 |
| YOLO11 | 0.352 | 0.227 ± 0.017 | 0.205 ± 0.029 | 0.301 ± 0.013 |

- **Correction of the seed-42 result:** with seed 42 alone, UNet-EffNet looked the most
  blur-robust (0.356). The other seeds gave 0.305 and 0.323, so its mean is
  below SegFormer. The claim "UNet-EffNet is the most blur-robust" is **not used**.
- DeepLabV3+ drops to about 0.16 under blur in all three seeds (0.166 / 0.152 / 0.176).
- On blurred images (seed 42), DeepLabV3+'s false alarm drops from 0.124 to 0.019:
  the model almost stops marking anything.
- **YOLO11's drop under noise is most likely affected by augmentation**: only the
  PyTorch models were trained with noise (see section 5). A noise comparison
  between YOLO11 and the other models is not fair and must be written as such.
- This robustness test only has the SD across seeds, with no bootstrap confidence interval
  or significance test, and each corruption is tested at one strength level.

### 7.3b Multi-level robustness (23 December 2026)

6 corruptions × 5 levels + clean, 12 runs (4 models × 3 seeds), 791 test images, L4 GPU.
10,000 per-image bootstrap resamples, pairwise tests + Holm, `klaim_kuat` = significant and same
sign in all three seeds. Results: `outputs/robustness_levels/tables/`.

The clean condition matches the main results: SegFormer 0.444; UNet 0.419; DeepLabV3+ 0.402; YOLO11 0.352.

Retention (mean mIoU over levels 1–5 divided by clean mIoU):

| Corruption | SegFormer | UNet-EffNet | DeepLabV3+ | YOLO11 |
|---|---|---|---|---|
| Gaussian blur | **0.54** | 0.50 | 0.26 | 0.36 |
| Motion blur | 0.49 | **0.54** | 0.30 | 0.32 |
| Noise | **0.87** | 0.84 | 0.68 | 0.34* |
| Low light | **0.97** | 0.95 | 0.86 | 0.96 |
| JPEG | 0.68 | **0.77** | 0.61 | 0.32 |
| Fog | **0.97** | 0.94 | 0.87 | 0.85 |

\* YOLO11 was trained without noise augmentation.

Findings (strong claims unless stated otherwise):
- **JPEG reverses the ranking:** UNet-EffNet is more robust than SegFormer (retention +0.088;
  mean mIoU +0.019). At levels 4–5 UNet leads clearly (0.290 vs 0.258; 0.193 vs 0.132).
- **YOLO11 collapses under JPEG:** 0.277 → 0.173 → 0.078 → 0.028 → 0.008 (quality 50 → 7).
  This cannot be explained by the noise augmentation difference. Important for drone video.
- **Motion blur:** SegFormer and UNet are tied (mIoU not significant; retention significant
  but the sign is not consistent across seeds).
- **Gaussian blur:** SegFormer > UNet in mIoU; retention is not consistent across seeds.
  DeepLabV3+ is the most blur-fragile, below YOLO11 (strong claim).
- **Low light:** YOLO11's retention equals SegFormer and UNet; DeepLabV3+ drops the most.
- **Fog and noise:** SegFormer > UNet > DeepLabV3+ (YOLO11 lowest).
- The earlier single-level results (section 7.3) remain consistent; this section removes
  the limitation "one level only, no CI".

### 7.4 External tests (tuned thresholds)

| Model | DACL10k (4 classes) | S2DS (4 classes) | DACL10k (rust) | Corrosion (rust) |
|---|---|---|---|---|
| SegFormer | **0.450** | 0.383 | **0.516** | **0.612** |
| DeepLabV3+ | 0.412 | 0.384 | 0.482 | 0.567 |
| UNet-EffNet | 0.402 | **0.393** | 0.478 | 0.568 |
| YOLO11 | 0.344 | 0.334 | 0.411 | 0.564 |

With default thresholds: S2DS SegFormer 0.404, UNet-EffNet 0.402, DeepLabV3+ 0.393,
YOLO11 0.357; corrosion SegFormer 0.606, UNet-EffNet 0.568, DeepLabV3+ 0.565,
YOLO11 0.543. Tables: `outputs/external/tables_tuned_3seed/` and
`tables_default_3seed/`.

**S2DS:**
- SegFormer, DeepLabV3+ and UNet-EffNet do not differ significantly (gap ≤ 0.010,
  sign changes across seeds). All three are significantly better than YOLO11, for both
  threshold types and in all three seeds.
- Drop from DACL10k (4 classes) to S2DS: SegFormer 0.067 (95% interval
  0.019–0.111) with tuned thresholds; with default thresholds 0.048 (−0.000–0.094),
  at the edge of significance. The other models do not drop significantly (≤ 0.029).
- All models mark too much area: recall 0.88–0.91, but precision
  only 0.36–0.42. Tuned thresholds even lower S2DS IoU compared with the default
  thresholds (SegFormer 0.383 vs 0.404). Thresholds tuned on DACL10k do not
  transfer to S2DS.

**Corrosion:**
- SegFormer is significantly better than **all three** other models, for both threshold types
  and with the same sign in all three seeds (gap 0.04–0.06).
- DeepLabV3+, UNet-EffNet and YOLO11 do not differ significantly from each other.
- Corrosion IoU is higher than on DACL10k because rust covers about 25% of the image
  (DACL10k about 2%), not because the models are better on that data.

**Recall per corrosion severity level (tuned thresholds):**

| Model | Fair | Poor | Severe |
|---|---|---|---|
| SegFormer | 0.68 | 0.84 | 0.82 |
| DeepLabV3+ | 0.66 | 0.82 | 0.79 |
| UNet-EffNet | 0.64 | 0.80 | 0.83 |
| YOLO11 | 0.63 | 0.85 | 0.84 |

**Threshold sensitivity.** With 3 seeds, the two conclusions that used to change
(YOLO11 vs UNet-EffNet on S2DS; SegFormer vs YOLO11 on corrosion) are now the same for both
threshold types. The only one that still changes is the rust class on DACL10k: SegFormer vs
UNet-EffNet is significant with tuned thresholds (Holm p 0.047) but not with
default thresholds (0.056). This pair is not claimed.

### 7.4b S2DS–DACL10k overlap

`eval/check_overlap.py` (Colab T4, 44 min): 743 S2DS patches compared with 9,920
DACL10k photos (train, validation, testdev/testchallenge). Candidates were found with SIFT +
a visual vocabulary and per-tile CNN features, then verified geometrically (RANSAC similarity model).

| Check | Result |
|---|---|
| Highest inlier count from an S2DS image to any DACL10k photo | **at most 4** (median 3) |
| Positive controls (random crops of train photos, disguised) whose source was detected (≥ 10 inliers) | **37 of 40** (source inliers 17–400, median 132) |
| Controls whose source entered the candidate list | 39 of 40 |
| Non-source pairs, apart from adjacent photos of the same scene | at most 9 |
| S2DS with close dHash but no geometric match | 37 (chance; ≤ 4 inliers) |
| S2DS too plain (< 100 SIFT keypoints) | 3 |

**Conclusion:** no evidence that S2DS patches come from DACL10k photos. With a sensitivity
of about 92% per image, the chance that all overlapping patches were missed is very small,
unless there is only one. The S2DS external test can be considered independent.

Method note: the initial threshold of 30 inliers was too strict (controls found 32/40). The
threshold of 10 was chosen from the distribution of pairs that certainly do not match (≤ 4, apart from
adjacent photos within DACL10k); with thresholds of 5–15 the result is the same: 0 S2DS patches, 37/40 controls.

### 7.4c Neighbouring test–train photos in DACL10k

`eval/check_overlap.py --mode dacl` (Colab, 39 min): 791 test photos compared with
6,328 train photos, same method as 7.4b. The effect was computed with
`eval/leakage_effect.py` (3 seeds, image-level bootstrap).

| Check | Result |
|---|---|
| Test photos with a neighbour in train (≥ 10 inliers) | **47 of 791 (5.9%)**; 37 of them ≥ 30 inliers |
| Adjacent file numbers (difference ≤ 5) | 22 of 47 |
| Positive controls detected | 39 of 40 (source in candidates 40/40) |
| Median inliers of test photos (all) | 3 |

Effect on mIoU (default thresholds; tuned thresholds give the same conclusion):

| Model | mIoU all | mIoU clean (744 photos) | mIoU neighbouring (47 photos) | Drop if clean only |
|---|---|---|---|---|
| SegFormer | 0.444 | 0.437 | 0.592 | 0.007 |
| UNet-EffNet | 0.419 | 0.413 | 0.554 | 0.006 |
| DeepLabV3+ | 0.402 | 0.395 | 0.537 | 0.006 |
| YOLO11 | 0.352 | 0.346 | 0.478 | 0.006 |

**Conclusion:** neighbouring photos are indeed scored much higher (+0.13 to +0.15 mIoU,
CI excludes 0), so there is a small leak. But because they are only 6% of the photos, the overall score
rises by only about 0.006–0.007, **almost the same for every model**, and the model order does not
change. Gaps between models (≥ 0.013) are much larger than this effect. For the paper,
also report the clean-subset mIoU as a robustness check.

Note: this table was corrected (23 Dec 2026). The old version averaged 20 classes (including the helper
class "crack (combined)"), so it differed from the main table; it now uses 19 classes and matches the main table.

### 7.5 Speed (NVIDIA L4)

| Model | FPS | Time per image | Parameters |
|---|---|---|---|
| DeepLabV3+ | 127 | 7.9 ms | 26.7 M |
| YOLO11 | 64 | 15.7 ms | 22.4 M |
| UNet-EffNet | 50 | 19.9 ms | 20.2 M |
| SegFormer | 48 | 20.7 ms | 27.4 M |

The difference between rounds is under 3%. The FPS in `final_summary.json` (from the training
sessions) was measured on different GPUs and is not used.

---

## 8. Findings (3 seeds)

1. **The benchmark ranking does not transfer intact to other data.** SegFormer is clearly
   best on DACL10k and corrosion, but tied with two CNNs on S2DS.
2. **Robustness and accuracy are different things.** DeepLabV3+ ranks third
   in accuracy, but is the most fragile under blur (below YOLO11).
3. **The accuracy–speed trade-off is clear**, but all models are fast enough
   for video, so accuracy and robustness matter more.
4. **A threshold tuned on one dataset does not fit another dataset**
   (over-segmentation on S2DS), and even the best threshold changes across seeds.
5. **The most severe damage is missed least often** on the corrosion data.
6. **One seed can mislead.** The claim "UNet-EffNet is the most blur-robust" and
   SegFormer's lead in 17 classes appeared only in seed 42. Conversely, the small
   UNet-EffNet vs DeepLabV3+ gap on DACL10k turned out to be consistent.
7. **YOLO11 is the most seed-sensitive** (mIoU range 0.336–0.368).

---

## 9. Limitations

1. **Only 3 seeds per model.** Enough to see consistent signs, but
   too few to estimate run-to-run variation precisely.
   Training used different GPUs (L4 and T4; some runs switched GPU on resume).
2. **Different initial weights** (ADE20K, COCO, ImageNet). What is compared is each model
   with its initial weights, not the architecture alone.
3. **YOLO11 is an instance segmentation model** whose output is converted to per-class
   masks, with Ultralytics' default loss and augmentation.
4. **Augmentation is not the same**: noise is only in the training of the PyTorch models.
5. ~~Robustness at one level only, no CI~~ **fixed (23 December 2026,
   section 7.3b):** 6 corruptions × 5 levels with bootstrap and Holm. The corruptions are still
   synthetic and have not been tested on field video.
6. ~~S2DS–DACL10k overlap~~ **checked (22 December 2026): none found**
   (see section 7.4b). But that check found adjacent photos of the same scene
   **within** DACL10k (for example train_2649 and train_2650). A random 80:10:10 split
   can put neighbouring photos in both train and test. **Checked (23 December 2026,
   section 7.4c):** 47 of 791 test photos have a neighbour in train; the internal score is
   optimistic by about 0.006–0.007 mIoU, the same for every model, order unchanged.
7. **S2DS images** are crops from larger photos, so they may be correlated
   and their confidence intervals too narrow.
8. **Labelling rules differ between datasets** (S2DS one label per pixel; the corrosion
   data does not label light rust).
9. **Comparison with the DACL10k paper (mIoU about 0.42) is only a rough reference**,
   because the test data and formulation differ.

---

## 10. Next work

| Priority | Task | Needs GPU? |
|---|---|---|
| 1 | ~~Set the RQs~~ (done, section 1) | – |
| 2 | ~~Paper outline and Methods draft~~ (done) | – |
| 3 | ~~Multi-level robustness~~ (done 23 December 2026, section 7.3b) | – |
| 4 | ~~S2DS–DACL10k overlap and neighbouring test–train photos~~ (done, sections 7.4b–7.4c) | – |
| 5 | ~~Extra seeds~~ (done 22 December 2026) | – |
| 6 | ~~Literature review~~ (done) | – |
| 7 | ~~Accuracy vs speed chart, robustness chart, side-by-side prediction examples~~ (done) | – |
| 8 | ~~Update `README.md`~~ (done) | – |
| 9 | ~~Commit and push~~ (`059d3bd`) | – |

Undecided ideas:
- Case study on drone video of the Fisabilillah Bridge, Batam (video link still being sought).
- UNet with an MiT-B2 encoder for a controlled CNN vs Transformer comparison.

---

## 11. Colab workflow

1. **`notebooks/colab_1_siapkan_data.ipynb`** (CPU runtime, once only): builds the
   512 × 512 image cache on Drive (`data/dacl10k_yolo.zip`, `data/dacl10k_cache/`).
2. **`notebooks/colab_2_training.ipynb`** (GPU): choose `MODEL` and `MODE`.
   `uji` = 1 epoch with a little data; `penuh` = 50 epochs, then evaluation.
   Can be resumed if interrupted. The runtime disconnects automatically when finished.
3. **`notebooks/external_test.ipynb`** (L4 GPU): S2DS and corrosion tests, then statistics.
4. **`notebooks/colab_3_fps.ipynb`** (L4 GPU): FPS of the four models on one GPU.
5. **`python eval/merge_results.py`** (local or CPU): combined tables and charts.

Working rules:
- Do anything that does not need a GPU on a CPU runtime, to save quota.
- One model may run in only one session at a time.
- Collaborators use their own accounts with a folder shortcut at
  `MyDrive/Penelitian/bridge-benchmark-cv`, and keep their own notebook copies.
- Record the GPU type of every training session.

---

## 12. File map

| Location | Contents |
|---|---|
| `train/run.py` | Training + evaluation of one model in one command |
| `train/trainer.py` | Training loop for the PyTorch models |
| `datasets/dacl10k_loader.py` | Multi-label DACL10k dataset, augmentation, corruptions |
| `datasets/build_yolo_dataset.py` | Image cache and YOLO format conversion |
| `datasets/external_data.py` | Download and read S2DS and the corrosion data |
| `eval/evaluate_internal.py` | DACL10k evaluation, robustness, initial FPS |
| `eval/external_test.py`, `eval/external_stats.py` | External tests and their statistics |
| `eval/measure_fps.py` | FPS on one GPU |
| `eval/merge_results.py` | Combined tables and charts |
| `eval/check_overlap.py`, `notebooks/cek_tumpang_tindih.ipynb` | S2DS–DACL10k overlap check (results in `outputs/overlap/`) |
| `eval/robustness_levels.py`, `eval/robustness_stats.py`, `notebooks/uji_ketahanan_multitingkat.ipynb` | Robustness test, 6 corruptions × 5 levels for 12 runs, with statistics (results in `outputs/robustness_levels/`) |
| `eval/check_overlap.py --mode dacl`, `notebooks/cek_bertetangga_dacl.ipynb`, `eval/leakage_effect.py` | Check of DACL10k test photos with a neighbour in train, and the effect on mIoU (results in `outputs/overlap_dacl/`) |
| `outputs/<model>/` | Weights, training log, `final_summary.json` |
| `outputs/results/` | `benchmark_summary.csv`, `benchmark_per_class_iou.csv`, `fps_same_gpu.csv`, per-model results |
| `outputs/external/` | External test results (`tables_tuned_3seed/` = main, `tables_default_3seed/` = sensitivity; without `_3seed` = seed 42 only) |
| `outputs/figures/` | mIoU charts and prediction examples |
| `outputs_archive/` | Old results (multi-class, 1-epoch tests); not used in the paper |
| WandB | Project `bridge-benchmark-cv` |

---

## 13. Extra-seed scenario

**Status: done 22 December 2026.** All eight runs, the 3-seed external tests and the combined
tables have been produced. The results are used in sections 1, 5, 7 and 8.

**Aim:** to separate differences between models from training randomness. Each model was trained
3 times (seeds 42, 123, 456) and reported as mean ± standard deviation.

**What changes between seeds:** image order, random augmentation and the initial weights of layers
trained from scratch (head). **What stays fixed:** the data split (manifest), all
hyperparameters, the pretrained weights and the corruptions in the robustness test (evaluation seed fixed at 42).
External-test thresholds are re-tuned per run on DACL10k validation.

Note: GPU results are not fully deterministic, so even the same seed can
give slightly different numbers. This is part of the variation we want to measure.

### 13.1 Run list

| Run | Output folder | Estimate on L4 |
|---|---|---|
| segformer, seed 123 | `outputs/segformer_s123/` | 3.5 h |
| segformer, seed 456 | `outputs/segformer_s456/` | 3.5 h |
| deeplabv3, seed 123 | `outputs/deeplabv3_s123/` | about 3.5 h (seed 42 on another GPU) |
| deeplabv3, seed 456 | `outputs/deeplabv3_s456/` | about 3.5 h |
| unet_effnet, seed 123 | `outputs/unet_effnet_s123/` | 3.3 h |
| unet_effnet, seed 456 | `outputs/unet_effnet_s456/` | 3.3 h |
| yolov11, seed 123 | `outputs/yolov11_s123/` | 1.2 h |
| yolov11, seed 456 | `outputs/yolov11_s456/` | 1.2 h |
| **Total** | | **about 23 h** |

Proposed split among 4 people (about 4.7–7 h per person):

| Person | Runs |
|---|---|
| A | segformer 123, yolov11 123 |
| B | segformer 456, yolov11 456 |
| C | deeplabv3 123, unet_effnet 456 |
| D | unet_effnet 123, deeplabv3 456 |

**Storage:** one set of 4 models needs about 1.8 GB (best weights + last
checkpoint), so 2 extra seeds take about 3.7 GB. Files are stored in the Drive quota of the person
running them. Do not delete the last checkpoint, because it is used to recognize runs
that have finished.

### 13.2 Steps per run (`colab_2_training.ipynb`)

1. Use a fresh copy of the notebook (the old version has no `SEED` option).
2. **L4 GPU** runtime.
3. Fill in `MODEL`, `SEED` (123 or 456), `MODE = uji`, then Run all. Wait for
   `UJI CEPAT LULUS: <model>_s<seed>` ("quick test passed").
4. Change to `MODE = penuh`, then Run all in the same session.
5. If interrupted: same settings, Run all, check that `LANJUT dari epoch ...` ("resuming from epoch") appears.
6. Do not run the same run (model + seed) in two sessions at once.

### 13.3 After all eight runs finish

1. `external_test.ipynb` (L4 GPU): set `SEEDS = [42, 123, 456]`, then run cells 1–6.
   Seed-42 runs already tested are skipped automatically. Tables are saved in
   `outputs/external/tables_tuned_3seed/` and `tables_default_3seed/`.
2. `python eval/merge_results.py` (local, no GPU): mean ± standard deviation tables
   and charts with error bars.
3. FPS does not need to be re-measured (same architecture).

### 13.4 Rules for reading the results

- Model score = mean across seeds. Standard deviation and range across seeds are reported.
- Claim "model A is better than B" only if **`klaim_kuat = True`** in `pairwise.csv`:
  significant after Holm correction **and** the sign of the gap is the same in all seed pairs.
- The bootstrap confidence interval still covers only image variation for the mean
  model. Variation across seeds is read from the columns `miou_seed_sd`, `miou_seed_min/max`
  and `diff_min/max_antar_seed`.
- With 3 seeds, the standard deviation is still rough. Write this as a limitation.

### 13.5 Code changes (21 December 2026)

- `train/run.py`: `--seed` option; run name `<model>_s<seed>` (seed 42 without suffix).
- `eval/external_test.py`: `run_name`, `arch_of`, `seed_of`; `--seeds` option; runs whose
  results already exist for the same checkpoint are skipped (`--redo` to repeat).
- `eval/evaluate_internal.py`: `final_summary.json` records `arch`, `seed` and `gpu`.
- `eval/external_stats.py`: `--seeds` option; mean across seeds, columns for variation across
  seeds, and `klaim_kuat`. With one seed the result is identical to the previous version
  (checked).
- `eval/merge_results.py`: `benchmark_runs.csv` (per run) and `benchmark_summary.csv`
  (mean ± SD per model).
- Notebooks `colab_2_training.ipynb` and `external_test.ipynb`: `SEED`/`SEEDS` options.

Tested locally on CPU with mini data: training seed 123 (SegFormer) and 456 (YOLO11
nano) through evaluation, external test on mini DACL10k, statistics and combined tables
with synthetic seeds. Then run in full on Colab GPUs (L4 and T4).

Fix of 22 December 2026: `evaluate_internal._history` sums YOLO11 training time
per segment, because the Ultralytics `time` column restarts from zero on every resume.
`outputs/yolov11_s456/final_summary.json` has been corrected (151 min).

## 14. Compound corruption test, threshold curves and critical damage (23 December 2026)

- `eval/robustness_compound.py` (GPU, Colab): motion+jpeg, dark+noise, motion+dark+jpeg
  at levels 1–3. Results in `outputs/robustness_compound/`.
- `eval/threshold_curve.py` (GPU, Colab): IoU at thresholds 0.05–0.90 for DACL10k,
  S2DS and corrosion. Results in `outputs/threshold_curve/`.
- `eval/critical_damage.py` (CPU, local): share of (image, critical class) pairs that
  are not touched by any prediction at all; classes crack, alligator crack, exposed rebars,
  spalling. Reads only clean, single corruptions at level 3, and compound levels 1–3.
- Notebook: `notebooks/uji_gabungan_dan_ambang.ipynb`. Result files are now written atomically,
  and corrupt files are redone, so it is safe if the runtime disconnects.
- Main findings: compound corruptions are worse than the worst component (34 of 36 cases); under
  motion+JPEG level 2, SegFormer mIoU = UNet-EffNet, but UNet-EffNet misses
  less critical damage (0.626 vs 0.679, strong claim); threshold curves are flat on
  DACL10k and corrosion, while on S2DS they keep rising up to 0.90.
- Manuscript: Table 7 (critical damage), Table 11 (scenarios), Table 12 (proposed pre-deployment
  test protocol); Figures 5 (compound) and 7 (thresholds). `paper/manuscript_AiC_rev2.docx`.

## 15. Manuscript revision 3 (23 December 2026): responses to the ChatGPT rev2 and Gemini rev2 reviews

New analyses (no GPU):
- `eval/critical_damage.py --coverage 0.1` / `0.25`: strict versions of the miss metric
  (missed if < 10% / 25% of label pixels are caught). Results `critical_*_cov0.1.csv`, `_cov0.25.csv`.
  - SegFormer still misses the least on clean images (all criteria, strong claim);
    SegFormer's lead under dark + noise levels 1–2 also holds.
  - UNet-EffNet's lead under motion blur + JPEG WEAKENS: level 2 is significant but one seed
    reverses (10% and 25%); level 3 is a strong claim only at 10%. So its lead is in
    "finding it at all", not in coverage. The manuscript has been toned down.
- `eval/lenient_pairwise.py`: pairwise test of lenient IoU on S2DS. Tuned thresholds: UNet-EffNet > SegFormer
  (0.028; CI 0.011–0.046) and > DeepLabV3+ (0.019), strong claim. Default thresholds: no difference among
  the top three models.
- The Table 4 vs Table 9 difference turned out to be a BUG: `eval/leakage_effect.py` averaged 20 classes (including the helper
  class "crack (combined)" for S2DS). Fixed to 19 classes and re-run; Table 9 now matches
  Table 4 (SF 0.444 / UNet 0.419 / DLV 0.402 / YOLO 0.352). The leakage gain stays at
  0.006–0.007, order unchanged; neighbouring photos 0.13–0.15 higher.
- S2DS file names are only sequence numbers, so bootstrap clustering by parent photo is not possible.

Manuscript changes -> `paper/manuscript_AiC_rev3.docx`: "Speed" removed from the title; metric replaced by
"zero-overlap miss rate" + strict criteria; the protocol is called "proposed"; three evaluation levels and
claim limits (not new bridges); S2DS sentence toned down; "random split" -> "stratified image-level
split"; paragraph on error costs (misses vs false alarms); image-capture quality message in
the abstract and conclusion; Tables 10–12 tidied; tuned thresholds for all four models; Ref Bouthillier -> MLSys 2021.

Claim vs number audit (23 December 2026, still rev3): about 150 numbers checked against outputs/.
Fixed: Table 9 (bug above); "no model found a third" only for the three-corruption
compound; the abstract/highlights no longer conclude "image quality > model" from the previous sentence;
SegFormer vs UNet Gaussian blur retention is not consistent across seeds (now stated as mean mIoU); FPS variation
"within 3% of the median"; highlight 2 "SegFormer's lead vanished on S2DS".

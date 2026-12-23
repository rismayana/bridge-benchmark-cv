# Does the Benchmark Ranking Transfer? A Multi-Seed Audit of Robustness, Cross-Dataset Generalization, Speed and Leakage for Bridge Damage Segmentation on DACL10k

## Abstract

Bridge damage segmentation models are ranked by benchmark accuracy, yet inspection needs models that stay reliable under degradation and on new data. Four off-the-shelf models (SegFormer-B2, UNet-EfficientNet-B4, DeepLabV3+ and YOLO11-seg) were each trained with three seeds on DACL10k and tested under six corruptions at five severities and, without retraining, on two independently labelled datasets. Differences were claimed only if significant after Holm correction and consistent across seeds. SegFormer led on DACL10k (mean intersection-over-union 0.444) and on corrosion images, but tied with two convolutional models on S2DS. Robustness did not follow accuracy: under JPEG compression UNet-EfficientNet outranked SegFormer and YOLO11 fell to 0.008, and blur removed most DeepLabV3+ predictions. Tuned thresholds did not transfer, and a single seed produced two reversed conclusions. A geometric leakage audit found training neighbours for 5.9% of test images, inflating scores by under 0.01. Benchmark scores should shortlist, not select, inspection models.

## Highlights

- Four segmentation models, three seeds each, tested on DACL10k and two independently labelled datasets
- The DACL10k ranking held on corrosion images but became a statistical tie on S2DS
- Robustness did not follow accuracy: under JPEG, UNet-EffNet outlasted SegFormer and YOLO11 fell to 0.008 mIoU
- Thresholds tuned on DACL10k changed across seeds and lowered accuracy on new data
- Geometric leakage audit: 5.9% of test images had training neighbours; mIoU inflated by <0.01

## Keywords

Bridge inspection; Semantic segmentation; Robustness; Domain shift; Data leakage; Benchmarking; Deep learning

## 1. Introduction

Visual inspection is the main source of condition data for concrete bridges, and image segmentation can turn inspection photos and drone video into maps of damage. DACL10k made this task measurable: 9,920 inspection images from more than 100 bridges, labelled with 19 overlapping classes [1]. Since its release, work on DACL10k has mostly pushed the single test mIoU upward, through ensembles [2], synthetic data [3], large pretrained backbones [4] and new modules [5, 6].

A higher benchmark score does not tell an asset owner which model to deploy. Three questions matter in the field. Does the ranking survive blur, noise, compression and poor lighting? Does it survive images labelled by another team? Is a difference between two models real, or an artefact of one training run? Recent DACL10k studies have started to report seeds, calibration and corruption tests [6, 7, 8], but none tests trained models on independently labelled external data, and none checks whether external test images were drawn from the training source.

This study audits four off-the-shelf model families that a practitioner could train on one GPU. We ask four questions:

- **RQ1 (accuracy).** How do a Transformer, two CNN encoder–decoders and an instance segmentation model compare on 19-class multi-label segmentation, especially on small and rare classes?
- **RQ2 (robustness).** Does the accuracy ranking hold under six common image corruptions of increasing severity?
- **RQ3 (cross-dataset generalization).** Does the DACL10k ranking hold on independently labelled datasets without retraining, and do thresholds tuned on DACL10k transfer?
- **RQ4 (reliability of claims).** Which single-seed conclusions survive three seeds, and how much does train–test scene overlap inflate the scores?

Our contributions are:

1. A controlled multi-label benchmark of four model families with three seeds, tested under six corruptions at five severities, with a paired image-level bootstrap with Holm correction, and a claim rule that also requires the same direction in every seed.
2. A zero-shot test on two independently labelled datasets, S2DS and a corrosion condition-state dataset, showing that the DACL10k ranking transfers only partly and that tuned thresholds do not transfer.
3. A leakage audit by local-feature retrieval and geometric verification with positive controls, applied both between datasets and within the DACL10k split, with the effect of overlap on mIoU quantified.
4. Speed measured for all models on one GPU, end to end to the class masks.

We do not propose a new architecture and do not compete with challenge-winning ensembles. The aim is to show what a benchmark score does and does not tell a user who must choose a model.

## 2. Related work

### 2.1 DACL10k and the push for higher mIoU

DACL10k [1] defines 19 classes (13 damage, 6 objects) whose masks may overlap, and its best baseline reached 0.42 mIoU on the official test set. The dacl-challenge at WACV 2024 [2] raised the best score to about 0.51 on a hidden test set, mostly with ensembles. synth-dacl [3] added physics-based synthetic defects and reported about 2 points more mIoU on a perturbed test set. Khan and Kromanis [4] compared pretraining paradigms over ten configurations on four A100 GPUs and found that pretraining matters more than architecture: DINOv2-L reached 49.16% validation mIoU and a three-model ensemble 51.08%.

### 2.2 Multi-label modules and repartitioned splits

Because the official test labels are hidden, recent journal studies repartition the official train and validation images. DKG-Net [5] adds knowledge-guided presence reasoning to SegFormer MiT-B2 and reports 41.25% test mIoU against 39.41% for plain SegFormer, from one run per model. Ma et al. [6] proposed an overlap-preserving refinement module and, unusually, reported three seeds with a bootstrap interval: the gain over SegFormer was +0.06 points with a 95% CI that included zero. Their result is a warning that single-run gains of one or two points on DACL10k may not be real.

### 2.3 Reliability studies on DACL10k

Two recent works move beyond accuracy. Yusupov et al. [7] combine a ViT-S adapter with conformal calibration, five seeds and 17 perturbations, and state that external-domain transfer remains unvalidated. Ali and Nasir [8] release code for a manuscript on calibrated uncertainty, explanations and robustness, with three seeds, four corruptions at three severities, and a near-duplicate filter based on perceptual hashing. Their SegFormer-B2 result (0.410 ± 0.002 on the official validation split) is close to ours.

### 2.4 Position of this study

Table: Table 1. Evaluation practice in recent DACL10k studies.

| Study | Seeds and tests | Corruptions | External datasets | Leakage check | Speed on one GPU |
| --- | --- | --- | --- | --- | --- |
| DACL10k [1] | 1 run | No | No | No | No |
| Khan and Kromanis [4] | Not reported | Not reported | No | No | No |
| DKG-Net [5] | 1 run | No | No | No | Yes (RTX 4070 Ti S) |
| Ma et al. [6] | 3 seeds, bootstrap CI | No | No | No | No (params, GFLOPs) |
| Yusupov et al. [7] | 5 seeds | 17 types | No | Group-disjoint split | Not stated |
| Ali and Nasir [8] | 3 seeds, bootstrap + Holm | 4 types, 3 levels | No | Perceptual hash | Not stated |
| This study | 3 seeds, bootstrap + Holm + seed-consistency rule | 6 types, 5 levels | S2DS, corrosion | Geometric verification with positive controls | Yes (L4, to masks) |

The gap this study fills is the external test. No DACL10k study we found evaluates trained models on independently labelled data, and none audits whether external images overlap the training source. Our corruption test covers fewer types than [7] but more severities than [8], and adds compression and haze, which matter for drone footage.

## 3. Methods

Fig. 1 summarises the study design.

![Fig. 1. Study design. Four model families were trained with three seeds each on a fixed DACL10k split and evaluated on the same images in every test; differences were claimed only under the seed-consistency rule.](figures/fig1_workflow.png)

### 3.1 Data

**DACL10k.** We used the 19 official classes: 13 damage classes (crack, alligator crack, efflorescence, rust, exposed rebars, spalling, rockpocket, washouts/concrete corrosion, hollowareas, wetspot, weathering, graffiti, cavity) and 6 objects (bearing, expansion joint, drainage, protective equipment, joint tape, restformwork). The official test labels are not public, so the 7,910 labelled train and validation images were split 80:10:10 with seed 42 into 6,328 train, 791 validation and 791 test images. The split is fixed in manifest files shared by all models.

About 20% of labelled pixels carry two or more classes, for example rust on exposed rebars. A single-label mask would drop about 66% of exposed-rebar pixels, so each image has 19 binary target channels.

**S2DS** [9]. 743 images with one label per pixel. Four classes match DACL10k: crack (crack and alligator crack merged), spalling, rust and efflorescence. Because S2DS cannot mark overlaps, we also report a lenient IoU that does not penalise predictions on pixels labelled with another class.

**Corrosion condition state** [10]. 440 images, of which 8 were excluded because the masks were misaligned, leaving 432. Labels Fair, Poor and Severe all map to rust, and recall is reported per severity. Light rust is not labelled in this dataset, so some false positives may be real rust.

### 3.2 Models

Table: Table 2. Models compared.

| Model | Backbone | Pretrained on | Parameters |
| --- | --- | --- | --- |
| SegFormer [11] | MiT-B2 | ADE20K (segmentation) | 27.4 M |
| DeepLabV3+ [12] | ResNet-50 | ImageNet (classification) | 26.7 M |
| UNet [13] | EfficientNet-B4 | ImageNet (classification) | 20.2 M |
| YOLO11m-seg [14] | YOLO11m | COCO (instance segmentation) | 22.4 M |

The four models cover one Transformer, two CNN encoder–decoders and one instance segmentation model, all small enough for one consumer GPU. Each keeps its standard pretrained weights, as a practitioner would use it; we treat the pretraining source as part of each off-the-shelf package (see Limitations).

### 3.3 Training

Table: Table 3. Training settings.

| Setting | Value |
| --- | --- |
| Input size | 512 × 512 |
| Batch size | 8 |
| Epochs | at most 50; early stop after 10 epochs without improvement |
| Optimizer | AdamW, learning rate 1e-4, 3 warm-up epochs |
| Schedule | cosine (PyTorch models); linear to 0.01 (YOLO11) |
| Loss | 0.5 BCE + 0.5 Dice, per-class sigmoid (PyTorch models); Ultralytics default (YOLO11) |
| Precision | mixed (AMP) |
| Seeds | 42, 123, 456 |

The PyTorch models used flips, 90° rotation, brightness and contrast (±0.3), colour jitter and Gaussian/ISO noise (p = 0.2), without blur. YOLO11 used the Ultralytics defaults (mosaic, HSV, translation, scaling, flips) without noise. YOLO11 masks were trained with overlap_mask = False so that overlapping instances are kept; at test time instances of the same class are merged into one class mask. The model with the best validation mIoU was kept.

### 3.4 Evaluation

**Accuracy.** Per-class IoU, F1, precision and recall on all test pixels, and a false-alarm rate: the share of unlabelled pixels predicted as any class. Default thresholds are 0.5 (PyTorch) and 0.25 confidence (YOLO11).

**Robustness.** Test images were degraded by six corruptions at five severities each, chosen to mimic field capture (Fig. 2): Gaussian blur (σ = 1, 2, 3, 4, 6 px; defocus), motion blur (line kernel of 5–31 px at a random angle; camera or drone motion), Gaussian noise (σ = 8–38 on the 0–255 scale; sensor noise), low light (intensity scaled by 0.65–0.20; shade under the deck), JPEG compression (quality 50, 30, 20, 12, 7; video and transmission) and haze (transmission 0.8–0.3 with a vertical gradient). Corruptions were applied after resizing to 512 px. The random part of each corruption (noise pattern, motion angle, haze direction) was fixed per image, keyed on the image content, so every model saw identical inputs and severity increased monotonically. Each corruption is summarised by the mean mIoU over its five severities and by retention, the mean over severities of mIoU divided by clean mIoU. An earlier single-severity test (blur kernel 7–11, noise variance 80–150, brightness ±0.5 with contrast ±0.4) is reported as a consistency check.

![Fig. 2. The six corruptions at five severities, applied to one DACL10k test image after resizing to 512 px.](figures/fig2_corruptions.png)

**External test.** Models were applied without retraining. One global threshold per run was tuned on the DACL10k validation split and is the main setting; the default thresholds are reported as a sensitivity analysis.

**Statistics.** Model scores are means over the three seeds. Pairs of models were compared with a paired bootstrap over images (10,000 resamples, the same resampled images for all seeds and models), and p-values were Holm-corrected. A difference is claimed only if it is significant after correction and has the same sign in all three seeds. The same test and rule were applied at every corruption severity and to the per-corruption mean mIoU and retention.

### 3.5 Leakage audit

We checked two kinds of overlap: S2DS images cut from DACL10k photos, and DACL10k test images showing the same scene as a training image. Each query image was compared with every candidate image in three stages:

1. **Retrieval.** SIFT features (2,000 per image) were quantised with a two-level vocabulary tree (16k words). Candidates were the union of the top 50 images by three scores: tf-idf cosine over image tiles at 1×1, 2×2 and 3×3 grids, the idf-weighted share of query words found in the candidate, and a ResNet-18 GeM embedding per tile.
2. **Geometric verification.** Mutual nearest-neighbour SIFT matches (ratio 0.8) were fitted with a RANSAC similarity transform (4 px). A pair counted as overlapping at 10 or more unique inliers with plausible scale (0.05–5) and spread.
3. **Positive controls.** Random textured crops of training images were brightened and JPEG-compressed (quality 75) and fed in as queries. The share of controls whose source was found estimates the audit's sensitivity.

The 10-inlier threshold was set from the distribution of pairs that cannot match (at most 4 inliers apart from adjacent photos of the same scene). For the within-DACL10k check, mIoU was recomputed on the test images without a training neighbour, with a bootstrap interval for the difference between neighbour and clean images.

### 3.6 Speed

All four models were timed on one NVIDIA L4 GPU at batch size 1, 512 × 512, float32, from input tensor to class masks (YOLO11 including non-maximum suppression). The same eight test images were used, five rounds of 200 inferences per model, models interleaved; the median is reported.

## 4. Results

### 4.1 Accuracy on DACL10k (RQ1)

SegFormer was the most accurate model, and all six pairwise differences were significant with the same sign in every seed (Table 4).

Table: Table 4. Accuracy on the DACL10k test split (791 images, mean of three seeds, default thresholds). Best value per column in bold.

| Model | mIoU (mean ± SD) | F1 | Precision | Recall | False alarm | FPS (L4) |
| --- | --- | --- | --- | --- | --- | --- |
| SegFormer | **0.444 ± 0.003** | **0.586** | **0.630** | **0.555** | **0.098** | 48 |
| UNet-EffNet | 0.419 ± 0.004 | 0.561 | 0.599 | 0.543 | 0.113 | 50 |
| DeepLabV3+ | 0.402 ± 0.005 | 0.547 | 0.588 | 0.526 | 0.116 | **127** |
| YOLO11 | 0.352 ± 0.016 | 0.490 | 0.551 | 0.467 | 0.160 | 64 |

The UNet-EffNet vs DeepLabV3+ gap was small (0.016) but consistent; with one seed it was not significant. SegFormer was best in 13 of 19 classes, UNet-EffNet in 4 (bearing, drainage, expansion joint and cavity) and DeepLabV3+ in 2 (rockpocket and washouts) (Table 5). Small or rare classes were hard for every model: washouts/concrete corrosion (0.07–0.11), cavity (0.07–0.15), rockpocket (0.08–0.17) and crack (0.21–0.28). YOLO11 varied most across seeds (0.336–0.368). Fig. 3 shows predictions on the first four test images.

[[TABLE_PER_CLASS]]

![Fig. 3. Predictions of the four models (seed 42, default thresholds) on the first four DACL10k test images, not selected by the authors. Colours follow the legend; where classes overlap, one colour is shown.](figures/fig3_qualitative.png)

### 4.2 Robustness (RQ2)

Robustness did not follow accuracy, and its ranking depended on the corruption (Table 6, Fig. 4). SegFormer retained the most accuracy under Gaussian blur, noise, low light and haze, but UNet-EffNet retained more under JPEG compression and matched it under motion blur.

Table: Table 6. Retention per corruption: mean over severities 1–5 of mIoU divided by clean mIoU, mean of three seeds, 95% bootstrap interval in brackets. Best per row in bold.

| Corruption | SegFormer | UNet-EffNet | DeepLabV3+ | YOLO11 |
| --- | --- | --- | --- | --- |
| Clean mIoU | **0.444** | 0.419 | 0.402 | 0.352 |
| Gaussian blur | **0.54** [0.52, 0.57] | 0.50 [0.48, 0.52] | 0.26 [0.24, 0.27] | 0.36 [0.34, 0.38] |
| Motion blur | 0.49 [0.47, 0.51] | **0.54** [0.52, 0.56] | 0.30 [0.29, 0.32] | 0.32 [0.30, 0.34] |
| Gaussian noise | **0.87** [0.85, 0.89] | 0.84 [0.82, 0.86] | 0.68 [0.66, 0.70] | 0.34 [0.31, 0.36]† |
| Low light | **0.97** [0.96, 0.98] | 0.95 [0.94, 0.96] | 0.86 [0.84, 0.88] | 0.96 [0.94, 0.98] |
| JPEG compression | 0.68 [0.66, 0.71] | **0.77** [0.75, 0.79] | 0.61 [0.59, 0.63] | 0.32 [0.30, 0.34] |
| Haze | **0.97** [0.96, 0.98] | 0.94 [0.93, 0.95] | 0.87 [0.84, 0.89] | 0.85 [0.82, 0.88] |

† YOLO11 was trained without noise augmentation.

![Fig. 4. mIoU against corruption severity (mean of three seeds; bands are 95% bootstrap intervals over images).](figures/fig4_robustness_curves.png)

Three results meet the claim rule and change how the clean ranking should be read. First, under JPEG compression UNet-EffNet retained 0.77 of its clean mIoU against 0.68 for SegFormer (difference 0.088, 95% CI 0.069–0.105), and its mean mIoU over severities was higher (0.323 vs 0.303); at quality 7 the gap was 0.193 vs 0.132. Second, YOLO11 collapsed under compression, from 0.277 mIoU at quality 50 to 0.008 at quality 7; this cannot be explained by its missing noise augmentation. Third, DeepLabV3+, third in clean accuracy, had the lowest retention under Gaussian blur (0.26, below YOLO11 at 0.36) and lost 69% of its mIoU already at σ = 2.

Other differences did not meet the rule. Under motion blur SegFormer and UNet-EffNet were tied (mean mIoU difference −0.007, 95% CI −0.015 to 0.001). Their retention under both blurs differed in the pooled test but changed sign between seeds, so no claim is made. Under low light, YOLO11 retained as much as SegFormer and UNet-EffNet, while DeepLabV3+ lost the most.

The single-severity test agreed. Under blur (kernel 7–11) DeepLabV3+ fell from 0.402 to 0.165, and its false-alarm rate dropped from 0.124 to 0.019 (seed 42): the model almost stopped predicting damage rather than predicting it wrongly. The large YOLO11 drop under noise is confounded by training augmentation, since only the PyTorch models saw noise during training, so we do not compare noise robustness across the two groups.

### 4.3 Cross-dataset generalization (RQ3)

The DACL10k ranking transferred to the corrosion dataset but not to S2DS (Table 7, Fig. 5).

Table: Table 7. IoU on matched classes, with thresholds tuned on the DACL10k validation split (mean of three seeds). Best per column in bold.

| Model | DACL10k, 4 classes | S2DS, 4 classes | DACL10k, rust | Corrosion, rust |
| --- | --- | --- | --- | --- |
| SegFormer | **0.450** | 0.383 | **0.516** | **0.612** |
| DeepLabV3+ | 0.412 | 0.384 | 0.482 | 0.567 |
| UNet-EffNet | 0.402 | **0.393** | 0.478 | 0.568 |
| YOLO11 | 0.344 | 0.334 | 0.411 | 0.564 |

![Fig. 5. IoU on DACL10k and on the external datasets for the matched classes (tuned thresholds, mean of three seeds, 95% bootstrap intervals).](figures/fig5_external.png)

On S2DS, SegFormer, DeepLabV3+ and UNet-EffNet were statistically tied, and only YOLO11 was significantly lower, under both threshold settings. On corrosion, SegFormer was significantly better than all three others under both settings. SegFormer's drop from DACL10k to S2DS (0.067) was significant with tuned thresholds; with default thresholds it was 0.048 (95% CI −0.000 to 0.094). IoU across datasets is not directly comparable because damage prevalence differs.

Tuned thresholds did not transfer. They changed across seeds (SegFormer 0.30, 0.15 and 0.25; DeepLabV3+ 0.35, 0.45 and 0.30) although validation mIoU was nearly flat around the optimum, and they lowered S2DS IoU (SegFormer 0.383 tuned vs 0.404 default). On the corrosion data, recall rose with severity: 0.63–0.68 for Fair, 0.80–0.85 for Poor and 0.79–0.84 for Severe.

### 4.4 Reliability of claims (RQ4)

Two conclusions from seed 42 alone were reversed by the extra seeds. UNet-EffNet looked most robust to blur (0.356), but its other seeds gave 0.305 and 0.323, placing it below SegFormer. SegFormer was best or tied in 17 classes with seed 42 but in 13 over three seeds. Conversely, the small UNet-EffNet vs DeepLabV3+ gap became a consistent difference only with three seeds.

**Leakage audit.** No S2DS image was derived from DACL10k. The best match of any of the 743 S2DS images had 4 inliers (median 3), while 37 of 40 positive controls were found (source inliers 17–400). Within DACL10k, 47 of 791 test images (5.9%) had a training neighbour of the same scene (11–582 inliers, median 99), and 39 of 40 controls were found (Table 8).

Table: Table 8. Effect of train–test scene overlap on DACL10k test mIoU (default thresholds).

| Model | mIoU, all 791 | mIoU, 744 clean | mIoU, 47 with neighbour | Change if clean only |
| --- | --- | --- | --- | --- |
| SegFormer | 0.445 | 0.438 | 0.596 | −0.007 |
| UNet-EffNet | 0.415 | 0.409 | 0.549 | −0.006 |
| DeepLabV3+ | 0.402 | 0.395 | 0.531 | −0.006 |
| YOLO11 | 0.350 | 0.344 | 0.473 | −0.006 |

Images with a training neighbour scored 0.13–0.16 mIoU higher (95% CIs excluding zero), so leakage exists, but it raised the overall score by only 0.006–0.007, almost equally for all models, and the ranking was unchanged. Values come from the external-test pipeline and differ slightly from Section 4.1 for UNet-EffNet and YOLO11.

### 4.5 Speed

All models exceeded 30 frames per second on one L4 GPU: DeepLabV3+ 127 (7.9 ms), YOLO11 64 (15.7 ms), UNet-EffNet 50 (19.9 ms) and SegFormer 48 (20.7 ms) (Fig. 6). Run-to-run variation was under 3%.

![Fig. 6. Accuracy against speed. Error bars are the standard deviation over three seeds; the dashed line marks 30 frames per second.](figures/fig6_accuracy_speed.png)

## 5. Discussion

### 5.1 What a benchmark score does and does not tell a user

On DACL10k the ranking was clear and stable, but it held fully on only one of two external datasets. On S2DS, SegFormer's lead of 0.04–0.05 over the two CNNs on the same four classes vanished. One plausible reason is labelling convention: S2DS assigns one class per pixel and draws crack boundaries differently, so part of what DACL10k rewards may be agreement with its own annotators rather than better damage recognition. Corrosion is a single, visually distinct class whose labelling is closer to DACL10k rust, and there the ranking held.

The practical reading is that the benchmark identifies models that are clearly weaker (YOLO11 here) but does not separate the stronger models reliably once the data source changes. A user should test the shortlisted models on a sample of their own images.

### 5.2 Robustness is a separate property

Robustness is not one property, and it is not ranked like accuracy. DeepLabV3+ is the fastest model and third in accuracy, yet under blur its predictions almost disappear. That failure is a loss of recall, not a rise in false alarms, so a deployment that monitors only false positives would miss it. Compression matters as much for drone inspection, because video is always compressed and streamed or archived footage is often compressed hard. Under JPEG the clean order of SegFormer and UNet-EffNet reversed, and YOLO11, only 0.09 mIoU below SegFormer on clean images, became unusable at low quality. A single robustness score would hide both results, so models should be checked against the degradations of the planned capture and transmission chain.

### 5.3 Thresholds and seeds

Threshold tuning on the source validation split is common practice, but here the optimum moved by up to 0.15 between seeds of the same model while validation mIoU stayed flat, and the tuned values hurt S2DS. We therefore recommend reporting results at a default threshold alongside tuned ones, and not carrying tuned thresholds to new data without re-validation.

Three seeds were enough to reverse two conclusions and to confirm one small difference. Ma et al. [6] found the same pattern for a proposed module. Single-run differences of one or two mIoU points on DACL10k should be treated as unconfirmed.

### 5.4 Leakage

Scene-level overlap inside DACL10k is real but small for random splits, and it inflated all models by nearly the same amount. Perceptual hashes, as used in [8], detect near-identical images; our geometric check also finds crops and different views of the same scene, and its positive controls give a measured sensitivity (93–98%). We recommend that future DACL10k splits group images by scene.

### 5.5 Comparison with published scores

Our SegFormer score (0.444) is not directly comparable with the official baseline (0.42) [1], the challenge winner (0.51) [2] or DINOv2-L (49.16%) [4], because the test images, resolution and label formulation differ. It is close to the SegFormer-B2 results of other repartitioned studies (0.394–0.410) [5, 6, 8].

### 5.6 Practical implications for bridge inspection

For an asset owner or inspection contractor choosing a segmentation model, the results suggest five rules:

1. **Use the benchmark to shortlist, not to select.** DACL10k reliably exposed the weakest model, but the top three were tied on S2DS.
2. **Test robustness to the capture and transmission conditions expected in the field.** Drone video is prone to motion blur and compression. Under compression the clean ranking reversed and YOLO11 lost almost all output; under blur the fastest model lost most of its output.
3. **Monitor missed damage, not only false alarms.** Under blur, DeepLabV3+ failed by predicting almost nothing, a failure that false-alarm monitoring would not reveal.
4. **Re-validate thresholds on a sample of local images.** Thresholds tuned on the source dataset changed between training runs and reduced accuracy elsewhere.
5. **Speed is not the bottleneck.** All four models exceeded 48 frames per second on one mid-range data-centre GPU, so accuracy and robustness should drive the choice.

### 5.7 Limitations

1. Three seeds per model; the claim rule is conservative but the seed variance is estimated from three values.
2. Pretraining differs across models (ADE20K, ImageNet, COCO). Khan and Kromanis [4] show pretraining strongly affects DACL10k results, so model-family differences cannot be separated from pretraining.
3. YOLO11 uses the Ultralytics loss and augmentation and is trained as instance segmentation; noise augmentation was used only for the PyTorch models.
4. Corruptions were synthetic and applied one at a time after resizing; real footage combines blur, compression and poor light.
5. S2DS images are patches cut from larger photos and may be correlated, so its intervals may be too narrow.
6. Label conventions differ across datasets (single label in S2DS, no light rust in the corrosion data).
7. The random split leaves 5.9% of test images with a training neighbour; Section 4.4 quantifies the effect.
8. No field video was evaluated.

## 6. Conclusion

Four off-the-shelf models were trained three times each on DACL10k and tested on corrupted images and two independently labelled datasets. The DACL10k ranking was stable within the benchmark but only partly transferable: SegFormer stayed best on corrosion but was tied with two CNNs on S2DS. Robustness did not follow accuracy: under JPEG compression UNet-EffNet outranked SegFormer and YOLO11 failed, and under blur DeepLabV3+ lost most of its output. Tuned thresholds did not transfer, and one seed was enough to produce two wrong conclusions. Scene overlap inside the random DACL10k split inflated scores by under 0.01 mIoU without changing the ranking. For bridge inspection, we recommend shortlisting models on the benchmark, then choosing among them by robustness and by a test on the owner's own images, with at least three seeds and scene-grouped splits.

## CRediT authorship contribution statement

*To fill: one line per author with CRediT roles (Conceptualization, Methodology, Software, Investigation, Formal analysis, Writing – original draft, Writing – review and editing, Supervision).*

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors. *Replace if a grant applies.*

## Data availability

Code, data split manifests, trained-model metrics and leakage-audit outputs are available at *[repository link, to add]*. DACL10k and the corrosion condition-state dataset are publicly available from their authors. S2DS is available from its authors for academic use and is not redistributed.

## Acknowledgements

*To fill: collaborators who ran training sessions, if not listed as authors.*

## Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the authors used Claude (Anthropic) to draft and edit text and analysis code. After using this tool, the authors reviewed and edited the content as needed and take full responsibility for the content of the published article.

## References

1. Flotzinger, J., Rösch, P. J., Braml, T. dacl10k: Benchmark for semantic bridge damage segmentation. WACV 2024, pp. 8626–8635.
2. Flotzinger, J., et al. Dacl-Challenge: Semantic segmentation during visual bridge inspections. WACV Workshops 2024, pp. 716–725.
3. Flotzinger, J., et al. synth-dacl: Does synthetic defect data enhance segmentation accuracy and robustness for real-world bridge inspections? arXiv:2506.14255, 2025.
4. Khan, R. U., Kromanis, R. Automated visual inspection of bridge defect segmentation using large-scale pretrained models. EWSHM 2026, e-Journal of Nondestructive Testing. doi:10.58286/33926.
5. Chai, C., Liu, Q., Gao, Y., Li, Y., Li, H. Domain-knowledge-guided multi-label semantic segmentation for bridge defect inspection. Sensors 26(23):7481, 2026. doi:10.3390/s26237481.
6. Ma, S., Qiao, L., Li, Q. Study of overlap-preserving multi-label semantic segmentation for visual bridge inspection. Applied Sciences 16(21):10630, 2026. doi:10.3390/app162110630.
7. Yusupov, Y., et al. Multi-label bridge damage segmentation with topology supervision and conformal calibration. Scientific Reports, 2026. doi:10.1038/s41598-026-81581-z. *Read from the abstract only.*
8. Ali, M., Nasir, U. Code for "Beyond accuracy – calibrated uncertainty, faithful explanations and robustness for multi-label bridge damage segmentation on dacl10k". Software v1.0.0, Zenodo, 24 November 2026. doi:10.5281/zenodo.24501005 (code only; no paper DOI or venue as of 23 December 2026).
9. Benz, C., Rodehorst, V. Image-based detection of structural defects using hierarchical multi-scale attention (S2DS). GCPR 2022. *To verify.*
10. Bianchi, E., Hebdon, M. Corrosion condition state semantic segmentation dataset. Virginia Tech University Libraries, 2021. *To verify.*
11. Xie, E., et al. SegFormer: Simple and efficient design for semantic segmentation with transformers. NeurIPS 2021. *To verify.*
12. Chen, L.-C., et al. Encoder-decoder with atrous separable convolution for semantic image segmentation (DeepLabV3+). ECCV 2018. *To verify.*
13. Ronneberger, O., Fischer, P., Brox, T. U-Net. MICCAI 2015; Tan, M., Le, Q. EfficientNet. ICML 2019. *To verify.*
14. Jocher, G., Qiu, J. Ultralytics YOLO11, 2024. *To verify.*

*Still to add: SIFT (Lowe 2004), vocabulary tree (Nistér and Stewénius 2006), GeM pooling (Radenović et al. 2018), Holm (1979), and corruption benchmarks (Hendrycks and Dietterich 2019).*

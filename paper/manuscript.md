# Does the Benchmark Ranking Transfer? A Multi-Seed Audit of Robustness, Cross-Dataset Generalization and Leakage for Bridge Damage Segmentation on DACL10k

## Abstract

Bridge damage segmentation models are ranked by benchmark accuracy, but inspection needs reliability under degraded capture and on new data. Four off-the-shelf models (SegFormer-B2, UNet-EfficientNet-B4, DeepLabV3+, YOLO11-seg) were trained with three seeds each on DACL10k, tested under six single and three compound synthetic corruptions, scored for critical damage missed entirely and, without retraining, tested on two independently labeled datasets. Differences were claimed only if Holm-significant and consistent across seeds. SegFormer led on DACL10k (mean IoU 0.444) and corrosion images but not S2DS. Robustness did not follow accuracy: under motion blur plus JPEG, UNet-EfficientNet matched SegFormer in mean IoU yet missed fewer critical defects, and blur removed most DeepLabV3+ predictions. Compound corruptions hurt more than their worst component; with all three at severity 2–3, no model found a third of critical damage. Tuned thresholds did not transfer, and one seed reversed two conclusions. The results form a proposed pre-deployment acceptance protocol.

## Highlights

- Four segmentation models, three seeds each, tested on DACL10k and two independently labeled datasets
- The DACL10k ranking held on corrosion images, but SegFormer's lead vanished on S2DS
- Under motion blur plus JPEG, UNet-EffNet matched SegFormer in mIoU but missed fewer critical defects
- Combined corruptions hurt more than any one alone; with all three at severity 2–3, no model found a third of critical damage
- A proposed pre-deployment acceptance protocol turns benchmark results into model choices

## Keywords

Bridge inspection; Semantic segmentation; Robustness; Domain shift; Data leakage; Benchmarking; Deep learning

## 1. Introduction

Visual inspection is the main source of condition data for concrete bridges [@koch2015; @spencer2019], and image segmentation can turn inspection photos and drone video into maps of damage [@hoskere2020; @rahman2026]. DACL10k made this task measurable: 9,920 inspection images from more than 100 bridges, labeled with 19 overlapping classes [@flotzinger2024]. Since its release, work on DACL10k has mostly pushed the single test mIoU upward, through ensembles [@flotzinger2024w], synthetic data [@synthdacl2025], large pretrained backbones [@khan2026] and new modules [@chai2026; @ma2026].

A higher benchmark score does not tell an asset owner which model to deploy. Three questions matter in the field. Does the ranking survive blur, noise, compression and poor lighting? Does it survive images labeled by another team? Is a difference between two models real, or an artifact of one training run [@bouthillier2021]? Recent DACL10k studies have started to report seeds, calibration and corruption tests [@ma2026; @rafiei2026; @ali2026], but none tests trained models on independently labeled external data, and none checks whether external test images were drawn from the training source.

This study audits four off-the-shelf model families that a practitioner could train on one GPU. We ask four questions:

- **RQ1 (accuracy).** How do a Transformer, two CNN encoder–decoders and an instance segmentation model compare on 19-class multi-label segmentation, especially on small and rare classes, and at what inference speed?
- **RQ2 (robustness).** Does the accuracy ranking hold under six common image corruptions of increasing severity, alone and in combination, and how much critical damage do the models miss?
- **RQ3 (cross-dataset generalization).** Does the DACL10k ranking hold on independently labeled datasets without retraining, how sensitive is accuracy to the decision threshold, and do thresholds tuned on DACL10k transfer?
- **RQ4 (reliability of claims).** Which single-seed conclusions survive three seeds, and how much does train–test scene overlap inflate the scores?

Our contributions are:

1. A controlled multi-label benchmark of four model families with three seeds, tested under six corruptions at five severities and three compound corruptions, with a paired image-level bootstrap with Holm correction, and a claim rule that also requires the same direction in every seed.
2. A test without retraining on two independently labeled datasets, S2DS and a corrosion condition-state dataset: the DACL10k ranking transferred only partly, and tuned thresholds did not transfer.
3. A leakage audit by local-feature retrieval and geometric verification with positive controls, applied both between datasets and within the DACL10k split, with the effect of overlap on mIoU quantified.
4. Model throughput measured for all models on one GPU, from input tensor to the class masks.
5. A zero-overlap miss rate for critical damage (cracks, exposed rebars, spalling) next to mIoU, and a proposed pre-deployment acceptance protocol that turns the results into model choices for inspection scenarios, with the evaluation code released for reuse.

We do not propose a new architecture and do not compete with challenge-winning ensembles. Seeds, corruption tests and leakage checks have each been used before on DACL10k [@ma2026; @rafiei2026; @ali2026]; the contribution here is to combine them with an external test in one audit of whether the benchmark ranking transfers, and to translate the result into a model profile, scenario guidance and a proposed acceptance protocol that an inspection team can apply to its own models and images (Section 5.6). The evaluation has three levels: the DACL10k test split measures accuracy within the source distribution, the corruptions measure sensitivity to capture quality, and the two external datasets, from other bridges, cameras and annotators, test transfer to new data. A bridge-disjoint split of DACL10k, which would lie between the first and the third level, was not possible because the dataset does not identify bridges.

## 2. Related work

### 2.1 Vision-based damage recognition for bridges

Computer vision for civil infrastructure inspection has been reviewed by Koch et al. [@koch2015] and Spencer et al. [@spencer2019]. Early deep learning work classified image patches as cracked or intact [@cha2017; @dorafshan2018], and fully convolutional networks then produced pixel-level crack maps [@dung2019; @zhang2019; @liu2019]. Later work segmented several damage types and materials in one model [@rubio2019; @hoskere2020] and classified multiple co-occurring defects of reinforced concrete bridges [@huthwohl2019; @mundt2019]. Bianchi and Hebdon [@bianchi2022] surveyed the public inspection datasets behind this progress and noted their small size and differing label definitions. Recent studies in this journal embed segmentation in complete inspection workflows: lightweight crack networks for several bridge materials [@mohammed2026], drone-based element-level condition rating [@rahman2026], crack measurement from drone images [@zhang2026], free-form interpretation of inspection images [@wang2026] and mixed-reality inspection tools [@pantoja2025]. Drone data collection near bridges is itself an active topic [@kang2018]. These systems inherit the reliability of the segmentation model they contain, which motivates testing that model beyond its training benchmark.

### 2.2 DACL10k and the push for higher mIoU

DACL10k [@flotzinger2024] defines 19 classes (13 damage, 6 objects) whose masks may overlap, and its best baseline reached 0.42 mIoU on the official test set. The dacl-challenge at WACV 2024 [@flotzinger2024w] raised the best score to about 0.51 on a hidden test set, mostly with ensembles. synth-dacl [@synthdacl2025] added training images built on synthetic concrete textures and reported a 2% increase in mIoU across 15 perturbed test sets. Khan and Kromanis [@khan2026] compared pretraining paradigms over ten configurations on four A100 GPUs and found that pretraining matters more than architecture: DINOv2-L reached 49.16% validation mIoU and a three-model ensemble 51.08%.

### 2.3 Multi-label modules and repartitioned splits

Because the official test labels are hidden, recent journal studies repartition the official train and validation images. DKG-Net [@chai2026] adds knowledge-guided presence reasoning to SegFormer MiT-B2 and reports 41.25% test mIoU against 39.41% for plain SegFormer, from one run per model. Ma et al. [@ma2026] proposed an overlap-preserving refinement module and, unusually, reported three seeds with a bootstrap interval: the gain over SegFormer was +0.06 points with a 95% CI that included zero. Their result is a warning that single-run gains of one or two points on DACL10k may not be real.

### 2.4 Reliability studies on DACL10k

Two recent works move beyond accuracy. Rafiei et al. [@rafiei2026] combine a ViT-S adapter with conformal calibration, five seeds and 17 perturbations, and state that external-domain transfer remains unvalidated. Ali and Nasir [@ali2026] release code for a manuscript on calibrated uncertainty, explanations and robustness, with three seeds, four corruptions at three severities, and a near-duplicate filter based on perceptual hashing. Their SegFormer-B2 baseline reached 0.410 ± 0.002 on the official validation split.

### 2.5 Robustness, dataset shift and evaluation practice

Image degradation lowers the accuracy of deep networks: blur and noise harm image classifiers more than contrast changes [@dodge2016], and standard corruption benchmarks now test classification [@hendrycks2019] and semantic segmentation [@kamann2020] at several severities. In inspection, motion blur from moving scanners measurably lowers crack detection performance [@lee2025]. A second risk is dataset shift. Datasets carry their own capture and labeling biases, so models trained on one often lose accuracy on another [@torralba2011], and accuracy can drop even on a carefully replicated test set [@recht2019]. Domain generalization is therefore an explicit goal in recent crack and bridge-component segmentation work [@tao2024; @xu2026].

A third risk lies in the evaluation itself. Rankings of image analysis methods can change with the test sample, the metric and the aggregation [@maierhein2018], and metric choice should follow the task [@maierhein2024]. Training variance from seeds and data order can exceed the gains that papers report [@bouthillier2021]. Near-duplicate images shared between training and test sets inflate scores [@barz2020], and leakage of this kind is a common cause of irreproducible results in machine-learning-based science [@kapoor2023].

### 2.6 Position of this study

Table 1 summarizes how recent DACL10k studies evaluated their models.

Table: Table 1. Evaluation practice in recent DACL10k studies.

| Study | Seeds and tests | Corruptions | External datasets | Leakage check | Speed on one GPU |
| --- | --- | --- | --- | --- | --- |
| DACL10k [@flotzinger2024] | 1 run | No | No | No | No |
| Khan and Kromanis [@khan2026] | Not reported | Not reported | No | No | No |
| DKG-Net [@chai2026] | 1 run | No | No | No | Yes (RTX 4070 Ti S) |
| Ma et al. [@ma2026] | 3 seeds, bootstrap CI | No | No | No | No (params, GFLOPs) |
| Rafiei et al. [@rafiei2026] | 5 seeds | 17 types | No | Group-disjoint split | Not stated |
| Ali and Nasir [@ali2026] | 3 seeds, bootstrap + Holm | 4 types, 3 levels | No | Perceptual hash | Not stated |
| This study | 3 seeds, bootstrap + Holm + seed-consistency rule | 6 types, 5 levels; 3 compound | S2DS, corrosion | Geometric verification with positive controls | Yes (L4, to masks) |

The gap this study fills is the external test. No DACL10k study we found evaluates trained models on independently labeled data, and none audits whether external images overlap the training source. Our corruption test covers fewer types than [@rafiei2026] but more severities than [@ali2026], and adds compression and haze, which matter for drone footage, as well as compound corruptions and a zero-overlap miss rate for critical damage.

## 3. Methods

Fig. 1 summarizes the study design.

![Fig. 1. Study design. Four model families were trained with three seeds each on a fixed DACL10k split and evaluated on the same images in every test; differences were claimed only under the seed-consistency rule.](figures/fig1_workflow.png)

### 3.1 Data

**DACL10k.** We used the 19 official classes: 13 damage classes (crack, alligator crack, efflorescence, rust, exposed rebars, spalling, rockpocket, washouts/concrete corrosion, hollowareas, wetspot, weathering, graffiti, cavity) and 6 objects (bearing, expansion joint, drainage, protective equipment, joint tape, restformwork). The official test labels are not public, so the 7,910 labeled train and validation images were split 80:10:10 by iterative multi-label stratification (seed 42) into 6,328 train, 791 validation and 791 test images. The split is fixed in manifest files shared by all models.

About 20% of labeled pixels carry two or more classes, for example rust on exposed rebars. A single-label mask would drop about 66% of exposed-rebar pixels, so each image has 19 binary target channels.

**S2DS** [@benz2022]. 743 images with one label per pixel. Four classes match DACL10k: crack (crack and alligator crack merged), spalling, rust and efflorescence. Because S2DS cannot mark overlaps, we also report a lenient IoU: for each class, predicted pixels whose S2DS label is another matched class are not counted as false positives, while false positives on unlabeled pixels still count.

**Corrosion condition state** [@bianchi2021]. 440 images, of which 8 were excluded because the masks were misaligned, leaving 432. Labels Fair, Poor and Severe all map to rust, and recall is reported per severity. Light rust is not labeled in this dataset, so some false positives may be real rust.

### 3.2 Models

Table 2 lists the four models compared.

Table: Table 2. Models compared.

| Model | Backbone | Pretrained on | Parameters |
| --- | --- | --- | --- |
| SegFormer [@xie2021] | MiT-B2 | ADE20K (segmentation) [@zhou2017] | 27.4 M |
| DeepLabV3+ [@chen2018] | ResNet-50 [@he2016] | ImageNet (classification) [@deng2009] | 26.7 M |
| UNet [@ronneberger2015] | EfficientNet-B4 [@tan2019] | ImageNet (classification) | 20.2 M |
| YOLO11m-seg [@jocher2024] | YOLO11m | COCO (instance segmentation) [@lin2014] | 22.4 M |

The four models cover one Transformer, two CNN encoder–decoders and one instance segmentation model, all small enough for one consumer GPU. Each keeps its standard pretrained weights, as a practitioner would use it; we treat the pretraining source as part of each off-the-shelf package (see Section 5.7).

### 3.3 Training

Table 3 lists the training settings.

Table: Table 3. Training settings.

| Setting | Value |
| --- | --- |
| Input size | 512 × 512 |
| Batch size | 8 |
| Epochs | at most 50; early stop after 10 epochs without improvement |
| Optimizer | AdamW [@loshchilov2019], learning rate 1e-4, 3 warm-up epochs |
| Schedule | cosine (PyTorch models); linear to 0.01 (YOLO11) |
| Loss | 0.5 BCE + 0.5 Dice [@milletari2016], per-class sigmoid (PyTorch models); Ultralytics default (YOLO11) |
| Precision | mixed (AMP) |
| Seeds | 42, 123, 456 |

The PyTorch models used Albumentations [@buslaev2020] with flips, 90° rotation, brightness and contrast (±0.3), color jitter and Gaussian/ISO noise (*p* = 0.2), without blur. YOLO11 used the Ultralytics defaults (mosaic, HSV, translation, scaling, flips) without noise. YOLO11 masks were trained with overlap_mask = False so that overlapping instances are kept; at test time instances of the same class are merged into one class mask. The model with the best validation mIoU was kept. Training ran on single NVIDIA T4 or L4 GPUs in Google Colab.

### 3.4 Evaluation

**Accuracy.** Per-class IoU, F1, precision and recall, computed from true positives, false positives and false negatives accumulated over all test pixels (dataset level) and then averaged over the 19 classes, and a false-alarm rate: the share of unlabeled pixels predicted as any class. Default thresholds are 0.5 (PyTorch) and 0.25 confidence (YOLO11).

**Robustness.** Following corruption benchmarks for classification and segmentation [@hendrycks2019; @kamann2020], test images were degraded by six corruptions at five severities each, chosen to mimic field capture (Fig. 2): Gaussian blur (*σ* = 1, 2, 3, 4, 6 px; defocus), motion blur (line kernel of 5, 9, 15, 21, 31 px at a random angle; camera or drone motion), Gaussian noise (*σ* = 8, 12, 18, 26, 38 on the 0–255 scale; sensor noise), low light (intensity scaled by 0.65, 0.50, 0.38, 0.28, 0.20; shade under the deck), JPEG compression (quality 50, 30, 20, 12, 7; a proxy for video and transmission compression) and haze (transmission 0.8, 0.65, 0.5, 0.4, 0.3 with a vertical gradient). Corruptions were applied after resizing to 512 px. The random part of each corruption (noise pattern, motion angle, haze direction) was fixed per image, keyed on the image content, so every model saw identical inputs and severity increased monotonically. Each corruption is summarized by the mean mIoU over its five severities and by retention, the mean over severities of mIoU divided by clean mIoU. An earlier single-severity test (blur kernel 7–11, noise variance 80–150, brightness ±0.5 with contrast ±0.4) is reported as a consistency check.

**Compound corruptions.** Field images often suffer several degradations at once. Three combinations were tested at severities 1–3: motion blur + JPEG (a moving camera with compressed video), low light + Gaussian noise (shade under the deck, where the sensor raises gain) and motion blur + low light + JPEG. The components were applied in that order, each at the same severity and with the same random pattern as in the single-corruption test, so that a compound result can be compared directly with its worst component applied alone.

**Zero-overlap miss rate.** mIoU averages over 19 classes, including objects such as drainage whose omission carries little risk, and it rewards pixel overlap rather than finding each damage. We therefore also measured how often damage that indicates cracking or loss of concrete section was missed entirely. For crack, alligator crack, exposed rebars and spalling, each image–class pair present in the test labels (696 pairs in 791 images: 198, 37, 87 and 374) counts as missed if no predicted pixel of that class overlaps it, and the zero-overlap miss rate is the share of missed pairs. Because a single overlapping pixel counts as found, the rate is a lower bound on what an inspector would call missed; it does not assess coverage, crack continuity or crack width. As a stricter check, a pair was also counted as missed if less than 10% or 25% of its labeled pixels were predicted. The rates were computed on clean images, at severity 3 of each single corruption and at every compound severity, with the same bootstrap and claim rule as mIoU.

![Fig. 2. The six corruptions at five severities, applied to one DACL10k test image after resizing to 512 px.](figures/fig2_corruptions.png)

**External test.** Models were applied without retraining. One global threshold per run (the tuned threshold) was chosen on the DACL10k validation split from a grid of 0.05 to 0.90 in steps of 0.05 and is the main setting; the default thresholds are reported as a sensitivity analysis. To see how sensitive each result is to this choice, IoU was also computed at every threshold of the grid on the DACL10k test split, S2DS and the corrosion data. The best threshold on a test set uses its own labels, so it is an optimistic reference rather than a usable setting.

**Statistics.** Model scores are means over the three seeds. Pairs of models were compared with a paired bootstrap over images [@efron1993] (10,000 resamples, the same resampled images for all seeds and models), and two-sided p-values were Holm-corrected [@holm1979]. A difference is claimed only if it is significant after correction and has the same sign in all three seeds. The seed standard deviation describes training variation and the bootstrap interval describes variation over test images; neither captures variation between bridges. The same test and rule were applied at every corruption severity and to the per-corruption mean mIoU and retention.

### 3.5 Leakage audit

We checked two kinds of overlap: S2DS images cut from DACL10k photos, and DACL10k test images showing the same scene as a training image. Each query image was compared with every candidate image in three stages:

1. **Retrieval.** SIFT features [@lowe2004] (2,000 per image) were quantized with a two-level vocabulary tree [@nister2006] (16k words). Candidates were the union of the top 50 images by three scores: tf-idf cosine over image tiles at 1×1, 2×2 and 3×3 grids, the idf-weighted share of query words found in the candidate, and a ResNet-18 [@he2016] embedding with generalized-mean (GeM) pooling [@radenovic2019] per tile.
2. **Geometric verification.** Mutual nearest-neighbor SIFT matches (ratio 0.8) were fitted with a RANSAC [@fischler1981] similarity transform (4 px), as in large-scale object retrieval [@philbin2007]. A pair counted as overlapping at 10 or more unique inliers with plausible scale (0.05–5) and spread.
3. **Positive controls.** Random textured crops of training images were brightened and JPEG-compressed (quality 75) and fed in as queries. The share of controls whose source was found estimates the audit's sensitivity.

The 10-inlier threshold was set from the distribution of pairs that cannot match (at most 4 inliers apart from adjacent photos of the same scene). For the within-DACL10k check, mIoU was recomputed on the test images without a training neighbor, with a bootstrap interval for the difference between neighbor and clean images.

### 3.6 Speed

All four models were timed on one NVIDIA L4 GPU at batch size 1, 512 × 512, float32, from input tensor to class masks (YOLO11 including non-maximum suppression). The same eight test images were used, with 30 warm-up passes and five rounds of 200 inferences per model, models interleaved, timed with CUDA synchronization; the median is reported. Image decoding, resizing and host-to-device transfer are excluded, so the figures are model throughput, not end-to-end system throughput.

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

The UNet-EffNet vs DeepLabV3+ gap was small (0.017) but consistent; with one seed it was not significant. SegFormer was best in 13 of 19 classes, UNet-EffNet in 4 (bearing, drainage, expansion joint and cavity) and DeepLabV3+ in 2 (rockpocket and washouts) (Table 5). Small or rare classes were hard for every model: washouts/concrete corrosion (0.07–0.11), cavity (0.07–0.15), rockpocket (0.08–0.17) and crack (0.21–0.28). YOLO11 varied most across seeds (0.336–0.368). Fig. 3 shows predictions on the first four test images.

[[TABLE_PER_CLASS]]

![Fig. 3. Predictions of the four models (seed 42, default thresholds) on the first four DACL10k test images, not selected by the authors. Colors follow the legend; where classes overlap, one color is shown.](figures/fig3_qualitative.png)

### 4.2 Robustness (RQ2)

Robustness did not follow accuracy, and its ranking depended on the corruption (Table 6, Fig. 4). SegFormer had the highest mean mIoU under Gaussian blur, noise, low light and haze and the highest retention under noise and haze, but UNet-EffNet retained more under JPEG compression and matched it under motion blur.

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

Three results meet the claim rule and change how the clean ranking should be read. First, under JPEG compression UNet-EffNet retained 0.77 of its clean mIoU against 0.68 for SegFormer (difference 0.088, 95% CI 0.069–0.105), and its mean mIoU over severities was higher (0.323 vs 0.303); at quality 7 the gap was 0.193 vs 0.132. Second, YOLO11 collapsed under compression, from 0.277 mIoU at quality 50 to 0.008 at quality 7; this cannot be explained by its missing noise augmentation. Third, DeepLabV3+, third in clean accuracy, had the lowest retention under Gaussian blur (0.26, below YOLO11 at 0.36) and lost 69% of its mIoU already at *σ* = 2.

Other differences did not meet the rule. Under motion blur SegFormer and UNet-EffNet were tied (mean mIoU difference −0.007, 95% CI −0.015 to 0.001). Their retention under both blurs differed in the pooled test but changed sign between seeds, so no claim is made. Under low light, YOLO11 retained as much as SegFormer and UNet-EffNet, while DeepLabV3+ lost the most.

The loss under blur was a loss of output. Averaged over three seeds, the false-alarm rate of DeepLabV3+ fell from 0.116 on clean images to 0.024 at *σ* = 2 and 0.007 at *σ* = 3, while SegFormer and UNet-EffNet stayed between 0.07 and 0.11: DeepLabV3+ almost stopped predicting damage rather than predicting it wrongly. The earlier single-severity test agreed (blur kernel 7–11: DeepLabV3+ 0.402 to 0.165). The large YOLO11 drop under noise is confounded by training augmentation, since only the PyTorch models saw noise during training, so we do not compare noise robustness across the two groups.

**Compound corruptions.** Combined corruptions were worse than their worst component alone in 34 of 36 model–condition cases (Fig. 5). Under low light + noise at severity 3, SegFormer fell to 0.247 mIoU, while its worse component alone left 0.408; with all three corruptions at severity 3 no model kept more than 0.057. The two exceptions were DeepLabV3+ under motion blur + JPEG at severities 1–2, where blur alone had already removed most of its predictions. SegFormer and UNet-EffNet stayed ahead of DeepLabV3+ and YOLO11 in every compound condition. Between the two, SegFormer was higher under low light + noise (0.040 at severity 2, 95% CI 0.028–0.052), while under the two combinations with motion blur they were tied (difference at most 0.019 and not consistent across seeds). YOLO11 lost half its mIoU already at low light + noise severity 1 (0.175), which again reflects its missing noise augmentation.

![Fig. 5. Compound corruptions. Top: mIoU (solid) and the mIoU of the worst component applied alone at the same severity (dotted). Bottom: zero-overlap miss rate of critical damage (crack, alligator crack, exposed rebars, spalling). Mean of three seeds; bands are 95% bootstrap intervals over images.](figures/fig5_compound.png)

**Zero-overlap miss rate.** Even on clean images, a large share of critical damage was not touched by any prediction (Table 7). SegFormer missed 0.299 of the image–class pairs (95% CI 0.268–0.332), fewer than every other model under the claim rule, against 0.354 for UNet-EffNet, 0.372 for DeepLabV3+ and 0.542 for YOLO11. Cracks and spalling were missed most often (0.33–0.43 for the three PyTorch models) and exposed rebars least (0.15–0.18), while YOLO11 missed 0.63 of the exposed-rebar images. Low light and haze raised the miss rates by at most 0.07, but blur raised them sharply: at severity 3 of Gaussian blur DeepLabV3+ missed 0.93 of the pairs. With the stricter criteria the rates rose (clean SegFormer 0.38 at 10% coverage and 0.45 at 25%), and SegFormer still missed fewer pairs than every other model under the claim rule.

Table: Table 7. Zero-overlap miss rate: share of critical-damage image–class pairs not touched by any prediction (lower is better), on clean images and at severity 3 of each corruption. Mean of three seeds; best per row in bold.

| Condition | SegFormer | UNet-EffNet | DeepLabV3+ | YOLO11 |
| --- | --- | --- | --- | --- |
| Clean | **0.30** | 0.35 | 0.37 | 0.54 |
| Gaussian blur (*σ* = 3 px) | **0.73** | 0.76 | 0.93 | 0.96 |
| Motion blur (15 px) | 0.79 | **0.73** | 0.92 | 0.99 |
| Gaussian noise (*σ* = 18) | **0.37** | 0.41 | 0.48 | 0.76† |
| Low light (× 0.38) | **0.31** | 0.36 | 0.42 | 0.57 |
| JPEG (quality 20) | 0.50 | **0.46** | 0.53 | 0.94 |
| Haze (*t* = 0.5) | **0.32** | 0.37 | 0.44 | 0.60 |

† YOLO11 was trained without noise augmentation.

The miss rate separated models that mIoU did not. Under motion blur + JPEG at severity 2, SegFormer and UNet-EffNet had the same mIoU (0.283 and 0.287; difference −0.005, 95% CI −0.017 to 0.009), but UNet-EffNet missed fewer critical pairs (0.626 vs 0.679; difference 0.053, 95% CI 0.030–0.076, same sign in all seeds although small in one). At severity 3 the gap grew to 0.106 (0.785 vs 0.891). Single motion blur and JPEG pointed the same way (0.058 and 0.043 at severity 3), but not consistently across seeds. The advantage is mainly in finding a defect at all, not in covering it: with the 10% coverage criterion it remained significant at severity 2 (0.707 vs 0.735) but one seed reversed, and it met the claim rule only at severity 3 (0.855 vs 0.923); with the 25% criterion it was significant at severities 2 and 3 but not consistent across seeds. Under low light + noise the order was reversed: SegFormer missed fewer pairs than UNet-EffNet at severities 1 and 2 (0.324 vs 0.389, 0.402 vs 0.462), and this held under both stricter criteria.

### 4.3 Cross-dataset generalization (RQ3)

The DACL10k ranking transferred to the corrosion dataset but not to S2DS (Table 8, Fig. 6).

Table: Table 8. IoU on matched classes, with thresholds tuned on the DACL10k validation split (mean of three seeds). Best per column in bold.

| Model | DACL10k, 4 classes | S2DS, 4 classes | DACL10k, rust | Corrosion, rust |
| --- | --- | --- | --- | --- |
| SegFormer | **0.450** | 0.383 | **0.516** | **0.612** |
| DeepLabV3+ | 0.412 | 0.384 | 0.482 | 0.567 |
| UNet-EffNet | 0.402 | **0.393** | 0.478 | 0.568 |
| YOLO11 | 0.344 | 0.334 | 0.411 | 0.564 |

![Fig. 6. IoU on DACL10k and on the external datasets for the matched classes (tuned thresholds, mean of three seeds, 95% bootstrap intervals).](figures/fig6_external.png)

On S2DS, SegFormer, DeepLabV3+ and UNet-EffNet were statistically tied, and only YOLO11 was significantly lower, under both threshold settings. On corrosion, SegFormer was significantly better than all three others under both settings. SegFormer's drop from DACL10k to S2DS (0.067) was significant with tuned thresholds; with default thresholds it was 0.048 (95% CI −0.000 to 0.094). On S2DS all models predicted more damage than was labeled: recall was 0.88–0.91 but precision 0.36–0.42 (tuned thresholds). Under the lenient IoU the order was the same as under the standard IoU (UNet-EffNet 0.452, DeepLabV3+ 0.433, SegFormer 0.424, YOLO11 0.375), but the gaps widened: with tuned thresholds UNet-EffNet was ahead of SegFormer (0.028, 95% CI 0.011–0.046) and of DeepLabV3+ (0.019, 95% CI 0.004–0.034) under the claim rule, while with default thresholds no difference among the three met it. SegFormer's DACL10k lead was therefore not recovered by either scoring of S2DS. IoU across datasets is not directly comparable because damage prevalence differs: rust covers 25% of pixels in the corrosion images but 2% in DACL10k, which partly explains the higher corrosion IoU.

Tuned thresholds did not transfer. They changed across seeds (SegFormer 0.30, 0.15 and 0.25; DeepLabV3+ 0.35, 0.45 and 0.30; UNet-EffNet 0.40, 0.40 and 0.25; YOLO11 0.15, 0.15 and 0.25) although validation mIoU was nearly flat around the optimum, and they lowered S2DS IoU (SegFormer 0.383 tuned vs 0.404 default). On the corrosion data, recall rose sharply from Fair (0.63–0.68) to Poor (0.80–0.85) and stayed at that level for Severe (0.79–0.84).

**Threshold sensitivity.** On DACL10k and on the corrosion data, the IoU of the three PyTorch models changed little with the threshold (Fig. 7): the default of 0.5 lost at most 0.002 IoU on DACL10k and 0.008 on corrosion against the best threshold chosen on the test labels. YOLO11 peaked at lower confidence on these two datasets (0.05–0.20) and lost 0.010 on DACL10k and 0.035 on corrosion at its default of 0.25. On S2DS the curves of the PyTorch models rose steadily up to 0.90, the end of the grid: IoU was 0.422–0.436 at 0.90 against 0.394–0.404 at 0.5, and the thresholds tuned on DACL10k lost 0.033–0.053. Only very confident pixels matched the S2DS labels, consistent with the over-prediction noted above. The three models stayed within 0.025 of each other at every threshold, so the S2DS tie in standard IoU does not depend on the threshold.

![Fig. 7. IoU against decision threshold on DACL10k, S2DS and the corrosion data (mean of three seeds; bands show the range over seeds).](figures/fig7_thresholds.png)

### 4.4 Reliability of claims (RQ4)

Two conclusions from seed 42 alone were reversed by the extra seeds. In the single-severity blur test, UNet-EffNet looked most robust to blur (0.356), but its other seeds gave 0.305 and 0.323, placing it below SegFormer. SegFormer was best or tied in 17 classes with seed 42 but in 13 over three seeds. Conversely, the small UNet-EffNet vs DeepLabV3+ gap became a consistent difference only with three seeds.

**Leakage audit.** No geometric overlap between S2DS and DACL10k was detected under our procedure. The best match of any of the 743 S2DS images had 4 inliers (median 3), while 37 of 40 positive controls were found (source inliers 17–400). Within DACL10k, 47 of 791 test images (5.9%) had a training neighbor of the same scene (11–582 inliers, median 99), and 39 of 40 controls were found (Table 9).

Table: Table 9. Effect of train–test scene overlap on DACL10k test mIoU (default thresholds).

| Model | mIoU, all 791 | mIoU, 744 clean | mIoU, 47 with neighbor | Change if clean only |
| --- | --- | --- | --- | --- |
| SegFormer | 0.444 | 0.437 | 0.592 | −0.007 |
| UNet-EffNet | 0.419 | 0.413 | 0.554 | −0.006 |
| DeepLabV3+ | 0.402 | 0.395 | 0.537 | −0.006 |
| YOLO11 | 0.352 | 0.346 | 0.478 | −0.006 |

Images with a training neighbor scored 0.13–0.15 mIoU higher (95% CIs excluding zero), so leakage exists, but it raised the overall score by only 0.006–0.007, almost equally for all models, and the ranking was unchanged. Changes were computed before rounding; tuned thresholds gave the same conclusion.

### 4.5 Speed

All models exceeded 30 frames per second of model throughput on one L4 GPU: DeepLabV3+ 127 (7.9 ms), YOLO11 64 (15.7 ms), UNet-EffNet 50 (19.9 ms) and SegFormer 48 (20.7 ms) (Fig. 8). Every round was within 3% of the median. The L4 is a data-center GPU, matching processing on a ground station or in the cloud; on-board processing on embedded hardware would be slower, although the relative order may still be informative.

![Fig. 8. Accuracy against speed. Error bars are the standard deviation over three seeds; the dashed line marks 30 frames per second.](figures/fig8_accuracy_speed.png)

## 5. Discussion

### 5.1 What a benchmark score does and does not tell a user

On DACL10k the ranking was clear and stable, but it held fully on only one of two external datasets. On S2DS, SegFormer's lead of 0.04–0.05 over the two CNNs on the same four classes vanished, and under lenient scoring with tuned thresholds UNet-EffNet was ahead. One plausible reason is labeling convention: S2DS assigns one class per pixel and draws crack boundaries differently, so part of what DACL10k rewards may be agreement with its own annotators rather than better damage recognition, a form of dataset bias [@torralba2011]. Corrosion is a single, visually distinct class whose labeling is closer to DACL10k rust, and there the ranking held.

The practical reading is that the benchmark identifies models that are clearly weaker (YOLO11 here) but does not separate the stronger models reliably once the data source changes. The DACL10k results describe accuracy within one data distribution; only the external tests speak to new bridges, cameras and annotators, and two datasets are a small sample of those. This agrees with the observation that small ranking differences are fragile to the choice of test data [@maierhein2018; @recht2019]. A user should test the shortlisted models on a sample of their own images.

### 5.2 Robustness is a separate property

Robustness is not one property, and it is not ranked like accuracy, consistent with corruption benchmarks in general segmentation [@kamann2020]. DeepLabV3+ is the fastest model and third in accuracy, yet under blur its predictions almost disappear. That failure is a loss of recall, not a rise in false alarms, so a deployment that monitors only false positives would miss it. Image-quality studies already show that blur and compression harm deep networks [@dodge2016; @lee2025]; our results add that the harm differs sharply between models of similar clean accuracy. Compression matters as much for drone inspection, because video is always compressed and streamed or archived footage is often compressed hard. Our test used still-image JPEG, so it shows sensitivity to compression rather than performance on a particular video codec or drone pipeline. Under JPEG the clean order of SegFormer and UNet-EffNet reversed, and YOLO11, only 0.09 mIoU below SegFormer on clean images, became unusable at low quality. A single robustness score would hide both results, so models should be checked against the degradations of the planned capture and transmission chain.

Two further results show that single-corruption mIoU understates the field risk. First, corruptions combined: in almost every case a combination was worse than its worst component, so a model that passes each test separately may still fail on footage that is dark, noisy and compressed at once. Second, mIoU and missed damage can disagree. Under motion blur with compression SegFormer and UNet-EffNet had the same mIoU, yet UNet-EffNet left fewer cracks, rebars and spalls untouched; the difference was smaller and less consistent once partial coverage was required. The two errors have different costs in an inspection. A missed defect does not enter the follow-up list and may stay unrepaired until the next cycle, whereas a false alarm adds manual review time. mIoU mixes both and weighs boundary accuracy, so the miss rate for the classes the owner cares about should be reported next to it, together with the false-alarm rate as a proxy for review workload.

### 5.3 Thresholds and seeds

Threshold tuning on the source validation split is common practice, but here the optimum moved by up to 0.15 between seeds of the same model while validation mIoU stayed flat, and the tuned values hurt S2DS. The threshold curves explain this: on the source data IoU is flat over a wide range, so the tuned optimum is poorly determined, while on S2DS the best threshold lay at the end of the grid, far from every tuned value. A threshold is a property of the data as much as of the model. We therefore recommend reporting results at a default threshold alongside tuned ones, and setting the threshold on a labeled sample of the target images rather than carrying it over from the source.

Three seeds were enough to reverse two conclusions and to confirm one small difference. Ma et al. [@ma2026] found the same pattern for a proposed module, and Bouthillier et al. [@bouthillier2021] show that such seed variance is common across machine learning benchmarks. On DACL10k, a single-run difference of one or two mIoU points is not enough to rank two models.

### 5.4 Leakage

Near-duplicate overlap between training and test sets is a known source of inflated scores [@barz2020; @kapoor2023]. Scene-level overlap inside DACL10k is real but small for a stratified image-level split, and it inflated all models by nearly the same amount. Perceptual hashes, as used in [@ali2026], detect near-identical images; our geometric check also finds crops and different views of the same scene, and its positive controls give a measured sensitivity (92.5–97.5%). The audit only finds overlapping views; images of the same bridge that show different elements can still fall on both sides of the split. We recommend that future DACL10k splits group images by scene and, where the metadata allow, by bridge.

### 5.5 Comparison with published scores

Our SegFormer score (0.444) is not directly comparable with the official baseline (0.42) [@flotzinger2024], the challenge winner (0.51) [@flotzinger2024w] or DINOv2-L (49.16%) [@khan2026], because the test images, resolution and label formulation differ. SegFormer-B2 results of other recent DACL10k studies lie between 0.394 and 0.410 [@chai2026; @ma2026; @ali2026]; these come from different repartitioned or official validation splits, resolutions and losses, so the gap of 3–5 points to our score should not be read as a gain.

### 5.6 Practical implications for bridge inspection

The tests give each model a profile rather than a rank (Table 10). No model was best on every dimension, and each failure mode points to a different risk in the field.

Table: Table 10. Profile of the four models across the evaluation dimensions (mean of three seeds; claims follow the seed-consistency rule).

| Dimension | SegFormer | UNet-EffNet | DeepLabV3+ | YOLO11 |
| --- | --- | --- | --- | --- |
| Accuracy, DACL10k mIoU | 0.444 (best) | 0.419 | 0.402 | 0.352 (lowest) |
| Zero-overlap miss rate, clean | 0.30 (fewest) | 0.35 | 0.37 | 0.54 |
| Weakest corruption (retention) | Motion blur (0.49) | Gaussian blur (0.50) | Gaussian blur (0.26) | JPEG and motion blur (0.32) |
| Ranked first under | Gaussian blur, noise, low light, haze; low light + noise | JPEG; fewest zero-overlap misses under motion blur + JPEG | None | None; tied in retention under low light |
| External, S2DS | Tied with top three | Tied with top three; ahead in lenient IoU (tuned) | Tied with top three | Lower |
| External, corrosion | Best | Below SegFormer | Below SegFormer | Below SegFormer |
| Threshold sensitivity | Low on source; high across datasets | Low on source; high across datasets | Low on source; high across datasets | High |
| Seed spread of mIoU (SD) | 0.003 | 0.004 | 0.005 | 0.016 |
| Speed, L4 (FPS) | 48 | 50 | 127 | 64 |
| Main risk | More zero-overlap misses than UNet-EffNet under blur plus compression | Lower clean accuracy | Missed damage on blurred images | Collapse under compression; variable training |

Table 11 translates the profile into typical inspection scenarios. Each scenario is matched to the test condition that best represents its expected degradations, at severity 2 (motion blur 9 px, JPEG quality 30, intensity × 0.5, noise *σ* = 12). The mapping is an assumption: the actual severities depend on the camera, platform and transmission chain, and should be measured for a given project.

Table: Table 11. Inspection scenarios, the test condition used to represent them, and the results (mean of three seeds). Model favored: lowest zero-overlap miss rate or highest mIoU under the claim rule.

| Scenario | Expected degradations | Test condition | mIoU (SF / UNet / DLV / YOLO) | Critical missed (SF / UNet / DLV / YOLO) | Model favored |
| --- | --- | --- | --- | --- | --- |
| Close-range still photos in good light | Little | Clean | 0.44 / 0.42 / 0.40 / 0.35 | 0.30 / 0.35 / 0.37 / 0.54 | SegFormer |
| Drone or pole camera under the deck | Shade, sensor noise | Low light + noise | 0.38 / 0.34 / 0.27 / 0.06† | 0.40 / 0.46 / 0.52 / 0.82† | SegFormer |
| Vehicle-mounted camera or moving drone, streamed video | Motion blur, compression | Motion blur + JPEG | 0.28 / 0.29 / 0.17 / 0.09 | 0.68 / 0.63 / 0.76 / 0.95 | UNet-EffNet, weakly (equal mIoU, fewer zero-overlap misses; not consistent under coverage criteria) |
| Moving drone video under the deck | Motion blur, shade, compression | Motion blur + low light + JPEG | 0.21 / 0.19 / 0.11 / 0.05 | 0.76 / 0.73 / 0.83 / 0.97 | None adequate; SegFormer and UNet-EffNet tied; improve capture |

SF = SegFormer, UNet = UNet-EffNet, DLV = DeepLabV3+, YOLO = YOLO11. † YOLO11 was trained without noise augmentation.

The last row is the most important for practice: when motion blur, low light and compression combine at severity 2 or 3, no model in this study found even a third of the critical damage, so the remedy lies in the capture (slower flight, lighting, lower compression), not in the choice of model.

Table 12 condenses the study into a proposed protocol that an asset owner or inspection contractor can apply before deploying any segmentation model, including models not tested here. The protocol fixes what to measure and how to decide; the tolerances, such as the acceptable miss rate, are for the owner to set, because they depend on the inspection purpose and the cost of a missed defect.

Table: Table 12. Proposed pre-deployment acceptance protocol for damage segmentation models, with the evidence from this study for each step.

| Step | What to measure | Decision | Evidence in this study |
| --- | --- | --- | --- |
| 1. Shortlist | Benchmark accuracy with at least three seeds; paired bootstrap with the seed-consistency rule | Drop models that are clearly lower; treat small gaps as ties | YOLO11 was lower on DACL10k and S2DS; the top three were tied on S2DS |
| 2. Capture-chain stress test | mIoU and critical-damage miss rate under the corruptions expected in the field, combined, at measured severities | Reject models whose miss rate exceeds the owner's tolerance; prefer fewer misses over higher mIoU | Combinations were worse than any component; SegFormer and UNet-EffNet swapped order between scenarios |
| 3. Silent failure check | False-alarm rate together with miss rate under degradation | A falling false-alarm rate with rising misses signals that the model stops predicting | DeepLabV3+ under blur: false alarms 0.116 to 0.007, misses 0.37 to 0.93 |
| 4. Local threshold calibration | IoU against threshold on a labeled sample of the owner's images | Set the threshold on the local sample; do not carry it over from the source | The S2DS optimum lay at 0.90; DACL10k-tuned thresholds lost 0.033–0.053 |
| 5. Split and leakage audit | Scene- or bridge-grouped split; geometric overlap check with positive controls | Report scores on non-overlapping images | 5.9% of test images had training neighbors; inflation under 0.01 |
| 6. Throughput on target hardware | Frame rate end to end on the deployment hardware | Must meet the capture rate | All models exceeded 48 FPS on an L4; embedded hardware not tested |

All steps can be run with the released code on the owner's images, given a small labeled sample; grouping the split by bridge in step 5 needs bridge metadata, and step 6 must be run on the deployment hardware. The protocol has been derived from, and illustrated on, the four models in this study; it has not been validated in a field deployment.

### 5.7 Limitations

1. Three seeds per model; the claim rule is conservative but the seed variance is estimated from three values, and the results should not be generalized to other seeds or training budgets.
2. Pretraining differs across models (ADE20K, ImageNet, COCO). Khan and Kromanis [@khan2026] show pretraining strongly affects DACL10k results, so the results describe model configurations as packaged, not architecture families in isolation.
3. YOLO11 uses the Ultralytics loss and augmentation and is trained as instance segmentation; noise augmentation was used only for the PyTorch models.
4. Corruptions were synthetic and applied after resizing. Three combinations were tested, but real footage mixes degradations at severities that vary within a flight, and video codecs differ from still-image JPEG. The mapping of scenarios to test conditions in Table 11 is an assumption.
5. S2DS images are patches cut from larger photos and may be correlated, so its intervals may be too narrow; the released file names do not identify the parent photo, so a cluster bootstrap was not possible.
6. Label conventions differ across datasets (single label in S2DS, no light rust in the corrosion data).
7. The stratified image-level split leaves 5.9% of test images with a training neighbor; Section 4.4 quantifies the effect. The split is not grouped by bridge, because DACL10k does not identify bridges, so the DACL10k results do not measure performance on unseen bridges, and the bootstrap treats images as independent.
8. The zero-overlap miss rate counts any overlap as found and weighs all four classes equally; the coverage criteria are a partial check, and none of the measures assesses crack continuity, width or damage extent, which condition rating needs.
9. No field video was evaluated, and the acceptance protocol has not been tested in a deployment.

## 6. Conclusion

Four off-the-shelf models were trained three times each on DACL10k and tested on corrupted images and two independently labeled datasets. The DACL10k ranking was stable within the benchmark but only partly transferable: SegFormer stayed best on corrosion but was tied with two CNNs on S2DS. Robustness did not follow accuracy: under JPEG compression UNet-EffNet outranked SegFormer and YOLO11 failed, and under blur DeepLabV3+ lost most of its output. Compound corruptions were worse than any single one, and with motion blur, low light and compression combined at severity 2 or 3 no model found even a third of the critical damage, so better capture, not another model, is the remedy there. Under motion blur with compression, UNet-EffNet and SegFormer had the same mIoU, but UNet-EffNet left less critical damage untouched. Tuned thresholds did not transfer, because accuracy was flat over thresholds on the source data and peaked elsewhere on S2DS, and one seed was enough to produce two wrong conclusions. Scene overlap inside the stratified image-level DACL10k split inflated scores by under 0.01 mIoU without changing the ranking. For bridge inspection, we propose the acceptance protocol of Table 12: shortlist models on the benchmark with at least three seeds, test them under the combined degradations of the planned capture chain with the critical-damage miss rate as the main measure, set the threshold on a labeled local sample, and audit the split for scene overlap.

## CRediT authorship contribution statement

**Aris Haris Rismayana:** Conceptualization, Methodology, Software, Investigation, Formal analysis, Writing – original draft. **Ari Sudrajat:** Validation, Writing – review and editing. **Ade Yuliana:** Data curation, Visualization. **Novita Lestari Anggreini:** Supervision, Writing – review and editing.

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

## Data availability

Code (including the scripts for compound corruptions, missed critical damage and threshold curves needed to run the acceptance protocol), data split manifests, trained-model metrics and leakage-audit outputs are available at https://github.com/rismayana/bridge-benchmark-cv. DACL10k and the corrosion condition-state dataset are publicly available from their authors. S2DS is available from its authors for academic use and is not redistributed.

## Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the authors used Claude (Anthropic) to draft and edit text and analysis code. After using this tool, the authors reviewed and edited the content as needed and take full responsibility for the content of the published article.

## Acknowledgments

*To fill: collaborators who ran training sessions, if not listed as authors.*

## References

<!-- generated from references.json by build_docx.py -->

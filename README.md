# Bridge Benchmark CV

**English** | [Bahasa Indonesia](README.id.md)

Code and results for the manuscript *Does the Benchmark Ranking Transfer? A Multi-Seed Audit of Robustness, Cross-Dataset Generalization and Leakage for Bridge Damage Segmentation on DACL10k* (submitted to *Automation in Construction* on 28 December 2026; the submitted version is tagged `v1.0-submission`).

Four segmentation models were trained with the same protocol on DACL10k (19 classes, multi-label), each with three seeds (42, 123, 456). The models were then tested beyond benchmark accuracy:

- robustness to 6 single corruptions × 5 levels and 3 compound corruptions × 3 levels;
- zero-overlap miss rate for critical damage (crack, alligator crack, exposed rebars, spalling);
- testing without retraining on two independently labelled datasets (S2DS and Corrosion Condition State);
- threshold sensitivity and the effect of the seed;
- leakage audit: scene overlap between the test and training data;
- inference speed on one NVIDIA L4 GPU.

A difference between models is claimed only if it is significant after a paired per-image bootstrap (10,000 resamples) with Holm correction, and has the same sign in all three seeds.

## Main results

Mean of three seeds on the DACL10k test split (791 images, default thresholds):

| Model | Backbone, initial weights | mIoU (± seed SD) | FPS (L4, batch 1) |
|---|---|---|---|
| SegFormer-B2 | MiT-B2, ADE20K | **0.444 ± 0.003** | 48 |
| UNet-EfficientNet-B4 | EfficientNet-B4, ImageNet | 0.419 ± 0.004 | 50 |
| DeepLabV3+ | ResNet-50, ImageNet | 0.402 ± 0.005 | **127** |
| YOLO11m-seg | COCO | 0.352 ± 0.016 | 64 |

- The DACL10k ranking is stable across the three seeds. On the corrosion data SegFormer is still best, but on S2DS SegFormer, UNet-EffNet and DeepLabV3+ are statistically tied.
- Robustness does not follow accuracy. Under JPEG compression UNet-EffNet beats SegFormer, and under blur DeepLabV3+ loses most of its predictions.
- Compound corruptions do more damage than their worst component (34 of 36 cases). With motion blur, low light and compression at levels 2–3, no model found a third of the critical damage.
- Thresholds tuned on DACL10k validation data do not carry over to S2DS. A single seed reversed two conclusions.
- Scene overlap inside the DACL10k split raises mIoU by less than 0.01 and does not change the ranking.

Full numbers are in `outputs/` and in the manuscript (`paper/manuscript.md`).

## Data

| Dataset | Role | Access |
|---|---|---|
| DACL10k | Training, validation, test | Public from its authors. The official test set has no labels, so the official train + validation images were re-split 80:10:10, stratified at image level (6328 / 791 / 791). The image list for each split is in `data/dacl10k/manifest_*.csv`. |
| S2DS | External test (4 classes) | Academic use only and **not redistributed** in this repository. Request it from its authors. |
| Corrosion Condition State | External test (rust) | Public, https://doi.org/10.7294/16624663. 432 of 440 images are used; 8 were excluded because their masks are misaligned. |

About 20% of labelled pixels in DACL10k have more than one class, so targets are stored as 19 binary channels (one per class) instead of one label per pixel.

For S2DS, this repository keeps only per-image TP/FP/FN counts and the list of matched image pairs, with no images.

## Training protocol

| Setting | Value |
|---|---|
| Input size | 512 × 512 |
| Batch, epochs | 8; at most 50, early stopping after 10 epochs without improvement |
| Optimizer | AdamW, lr 1e-4, 3-epoch warmup, cosine (PyTorch) / linear (YOLO11) |
| Loss | 0.5 BCE + 0.5 Dice per class (PyTorch); Ultralytics default loss (YOLO11) |
| Augmentation | PyTorch: flip, 90° rotation, brightness/contrast, color jitter, Gaussian/ISO noise (p = 0.2), no blur. YOLO11: Ultralytics default augmentation |
| Precision | Mixed precision (AMP) |
| Seeds | 42, 123, 456 |

## Reproducing

Training and testing were run on Google Colab. The notebooks install their own dependencies; `requirements.txt` lists them for a local environment.

1. `notebooks/colab_1_siapkan_data.ipynb` (CPU, once): 512 × 512 image cache and YOLO format.
2. `notebooks/colab_2_training.ipynb` (GPU): choose `MODEL`, `SEED` and `MODE` (`uji` = quick test, `penuh` = full run). Training resumes from the checkpoint if the runtime disconnects, then the DACL10k evaluation runs.
3. `notebooks/uji_ketahanan_multitingkat.ipynb` (GPU): single corruptions, 6 × 5 levels.
4. `notebooks/uji_gabungan_dan_ambang.ipynb` (GPU): compound corruptions and threshold curves.
5. `notebooks/external_test.ipynb` (GPU): S2DS and corrosion tests with statistics.
6. `notebooks/colab_3_fps.ipynb` (L4 GPU): speed of the four models on one GPU.
7. `notebooks/cek_tumpang_tindih.ipynb` and `notebooks/cek_bertetangga_dacl.ipynb`: S2DS–DACL10k and DACL10k test–train overlap audits.
8. Locally, no GPU:
   - `python eval/merge_results.py` for the combined tables;
   - `python eval/critical_damage.py` for the critical-damage miss rate;
   - `python eval/leakage_effect.py` for the leakage effect;
   - `python eval/lenient_pairwise.py` for lenient IoU on S2DS.
9. Manuscript: `python paper/make_figures.py` (figures), `python paper/build_docx.py` (English docx), `python paper/build_docx.py id` (Indonesian docx).

Notebook and folder names are in Indonesian; code comments are mostly in Indonesian.

## Repository layout

| Location | Contents |
|---|---|
| `datasets/` | Multi-label DACL10k loader, split creation, YOLO conversion, S2DS and corrosion loaders, image corruptions |
| `models/` | Wrappers for SegFormer, DeepLabV3+, UNet-EffNet, YOLO11 (plus deferred models: Swin-UNet, YOLOv8) |
| `train/` | `run.py` (training + evaluation of one model), trainer, losses, scheduler, WandB logger |
| `eval/` | Metrics, internal evaluation, robustness, external tests, statistics, critical damage, threshold curves, leakage audit, FPS |
| `notebooks/` | The Colab notebooks above (other notebooks are early experiments) |
| `outputs/` | Result tables, per-image numbers, per-run summaries. Model weights are not stored in the repository |
| `paper/` | Manuscript (Markdown and docx), figure and docx scripts, references, Zotero import files |
| `RESEARCH_NOTES.md`, `CATATAN_PENELITIAN.md` | Full project notes (English, Indonesian): decisions, results, limitations |

Experiments were logged to Weights & Biases (project `bridge-benchmark-cv`).

## Notes

- The original plan compared six models (including Swin-UNet and YOLOv8). The scope was narrowed to four models with three seeds so that every comparison could be tested statistically.
- Old results (one class per pixel, 1-epoch tests) are not used in the manuscript.

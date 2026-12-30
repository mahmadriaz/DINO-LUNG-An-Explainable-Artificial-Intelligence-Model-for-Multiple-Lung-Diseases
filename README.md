# DINO-LUNG

DINO-LUNG is a research framework for classifying chest X-rays into four categories: **Pneumonia, COVID-19, Normal, and Tuberculosis**. It combines a self-supervised DINO ViT-S/16 backbone with multi-scale coordinate attention and global–local cross-attention.

This repository accompanies the study *DINO-LUNG: An Explainable Artificial Intelligence Model for Multiple Lung Diseases Classification from Chest X-Ray Images using Foundation Model*. It provides a Google Colab notebook and image-level split manifests for the internal evaluation.

## Repository guide

| File | Purpose |
|---|---|
| [Dino-lung.ipynb](Dino-lung.ipynb) | Train DINO-LUNG, compare four loss configurations and calculate diagnostic metrics |
| [train.csv](train.csv) | 8,748 training images |
| [validation.csv](validation.csv) | 972 validation images used for checkpoint selection |
| [test.csv](test.csv) | 2,431 held-out test images |

## How the model works

1. **Feature extraction.** DINO ViT-S/16 encodes each 224 × 224 radiograph into a global classification token and spatial patch tokens.
2. **Spatial refinement.** The Lung Multi-Scale Coordinate Attention (L-MSCA) module processes patches through 3 × 3 and 5 × 5 convolutional branches. Coordinate attention refines the combined features along the horizontal and vertical axes.
3. **Global–local interaction.** Six-head cross-attention uses the global token as the query and the refined spatial features as keys and values.
4. **Classification.** The classifier combines the normalized global and local representations to predict one of four classes.

The full training objective combines inverse-frequency class weights, focal modulation (γ = 2) and label smoothing (ε = 0.05).

## Dataset and partitions

The internal collection contained 12,205 radiographs before duplicate screening. After removing 54 MD5-confirmed exact duplicates, 12,151 images remained. The table reports the actual partition counts before training augmentation.

| Diagnostic category | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Pneumonia | 4,955 | 550 | 1,377 | 6,882 |
| COVID-19 | 549 | 61 | 153 | 763 |
| Normal | 2,742 | 305 | 762 | 3,809 |
| Tuberculosis | 502 | 56 | 139 | 697 |
| **Total** | **8,748** | **972** | **2,431** | **12,151** |

Each manifest records the partition, relative image path, diagnostic class, class index and MD5 digest. The pooled **Pneumonia** label includes bacterial and viral pneumonia. The original folder name `BacterialPneumonia` and the source spelling `TUBERCOLOSIS` are retained in file paths for compatibility.

### Source collections

Obtain the radiographs from their original repositories under the applicable access and reuse terms.

- [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- [COVID19 Detection X-Ray Dataset](https://www.kaggle.com/datasets/darshan1504/covid19-detection-xray-dataset)
- [Lungs Dataset](https://www.kaggle.com/datasets/muhammadrizkyperdana/lungs-dataset)
- [Chest X-ray (COVID-19 & Pneumonia)](https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia)

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and upload `Dino-lung.ipynb`.
2. Select a GPU runtime. The first run requires internet access to load the pretrained DINO backbone through PyTorch Hub.
3. Place the screened images under `/content/my dataset/NonAugmentedTrain`, with one subfolder per class, or change `dataset_dir` in the configuration cell.
4. Choose the training schedule below and run the notebook cells in order.
5. Save the generated results ZIP before ending the Colab session.

The notebook uses Python, PyTorch, torchvision, NumPy, scikit-learn, Matplotlib and Pillow.

### Reproducing the reported experiment

**The supplied notebook defaults to 15 epochs. The archived internal results below were obtained with 9 epochs.** Set `epochs: int = 9` in the configuration cell to follow the reported schedule.

The notebook generates stratified partitions from the input folder. It does not automatically load the three CSV manifests. The order of files can change across systems, even with a fixed seed. For exact partition reuse, construct the training, validation and test sample lists from the corresponding manifests instead of regenerating the split. Check the exported `split.csv` against the archived assignments before comparing results.

| Setting | Value |
|---|---|
| Backbone | DINO ViT-S/16 |
| Image size | 224 × 224 |
| Batch size | 32 |
| Random seed | 42 |
| Backbone frozen | First 3 epochs |
| Optimizer | AdamW |
| Backbone learning rate | 0.00001 |
| Classification head learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Learning rate schedule | Cosine annealing |
| Checkpoint selection | Highest validation accuracy |

## Internal evaluation

DINO-LUNG correctly classified **2,392 of 2,431** held-out images. The following estimates describe the archived internal evaluation.

| Metric | Estimate | 95% confidence interval |
|---|---:|---:|
| Accuracy | 98.40% | 97.81%–98.82% |
| Macro F1 | 0.9844 | 0.9779–0.9901 |
| Support-weighted one-vs-rest ROC AUC | 0.9962 | 0.9937–0.9982 |

The evaluation reports class-specific precision, sensitivity, specificity, F1 and ROC AUC. Wilson score intervals are used for proportions. Percentile bootstrap intervals for F1 and ROC AUC use 2,000 resamples of paired labels and predictions.

### Loss ablation

The four configurations use the same architecture and partitions. Class weighting and focal modulation are evaluated together.

| Loss | Label smoothing | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Cross-entropy | 0 | 98.11% | 0.9775 |
| Cross-entropy | 0.05 | 98.31% | 0.9831 |
| Class-weighted focal loss | 0 | 98.40% | 0.9821 |
| **Class-weighted focal loss** | **0.05** | **98.40%** | **0.9844** |

With class-weighted focal loss, label smoothing increased macro F1 from 0.9821 to 0.9844 while accuracy remained unchanged. These comparisons reflect a single training seed.

## Outputs

The notebook writes results to `DINO_LUNG_Table6_Results/` and creates a ZIP archive. Outputs include split assignments, predictions, confusion matrices, diagnostic confidence intervals, loss comparisons and a summary plot. The notebook removes temporary checkpoints after evaluation. Retain the best checkpoint before deletion if you plan to explain predictions from that exact run.

## Interpretability and limitations

The study uses Grad-CAM, Grad-CAM++ and LIME to examine correct and incorrect predictions. The linked notebook focuses on training and evaluation. The visual explanations in the manuscript are qualitative and do not establish lesion localization or exclude shortcut learning.

The partitions are image-level. Consistent patient identifiers were unavailable across sources, so patient-level independence could not be verified. Source-specific features and residual near-duplicates may influence performance. This implementation is intended for research and requires further clinical validation before use in patient care.

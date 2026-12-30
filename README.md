# DermaBalance

Improving rare-class skin lesion classification with transfer learning.

![Python](https://img.shields.io/badge/Python-3.12-blue) ![Streamlit](https://img.shields.io/badge/App-Streamlit-red)

**Live demo:** (https://dl-project-derma-balance-production.up.railway.app)

> This is a student project, not a diagnostic tool.

## Problem
Skin lesion datasets are highly imbalanced: most HAM10000 images are ordinary moles (nv), while some classes have very few examples. A model can then look accurate while missing rare but important classes such as melanoma. We classify dermoscopic images into 7 classes and judge the model mainly by macro F1.

## Dataset
[HAM10000](https://doi.org/10.7910/DVN/DBW86T): dermoscopic images, 7 classes, licence CC BY-NC 4.0.
10,015 images; 2 exact duplicates removed. Split by lesion (seed 42): 6,980 train, 1,507 validation, 1,526 test.
The dataset is not stored in this repo.

| Code | Class |
|---|---|
| nv | Melanocytic nevus |
| mel | Melanoma |
| bkl | Benign keratosis-like lesion |
| bcc | Basal cell carcinoma |
| akiec | Actinic keratosis / intraepithelial carcinoma |
| vasc | Vascular lesion |
| df | Dermatofibroma |

## Method
EfficientNet-B0 pretrained on ImageNet and fine-tuned, with augmentation (flips, rotation, brightness), dropout, class-weighted loss with extra weight on melanoma, label smoothing, AdamW, learning-rate scheduling, early stopping and Optuna tuning.

```mermaid
flowchart LR
  A[Image 224x224] --> B[Augmentation and normalisation] --> C[EfficientNet-B0] --> D[Dropout + 7-class layer] --> E[Class and confidence]
```

## Results (test set)
| Model | Accuracy | Precision | Recall | F1 (macro) |
|---|---|---|---|---|
| Random Forest (baseline) | 0.7149 | 0.4231 | 0.3244 | 0.3284 |
| Simple CNN (baseline) | 0.6048 | 0.4057 | 0.5553 | 0.4387 |
| **Proposed, mean of 3 seeds** | **0.814 ± 0.053** | **0.724 ± 0.047** | **0.700 ± 0.041** | **0.703 ± 0.045** |

![Week 2 vs Week 3](reports/comparison.png)

### Ablation (mean of 3 seeds)
| Configuration | F1 (macro) | Melanoma recall |
|---|---|---|
| A. From scratch | 0.398 | 0.672 |
| B. + Transfer learning | 0.624 | 0.757 |
| C. + Augmentation | 0.678 | 0.715 |
| D. Full model (+ dropout) | 0.703 | 0.688 |
| E. Full without class weights | 0.717 | 0.632 |

Class weighting gave higher melanoma recall (0.688 vs 0.632) but slightly lower macro F1.

## Limitations
- Melanomas are still missed (recall 0.688).
- Tested on one dataset only.
- Training changes were motivated by low melanoma recall seen on the test set in an earlier run, so test scores may be slightly optimistic.

## How to run
```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```
To train: open `notebooks/02_proposed_model.ipynb` in Google Colab, select **Runtime > Change runtime type > T4 GPU**, then **Run all**. The dataset downloads automatically.
Baselines: `notebooks/01_eda_baseline.ipynb`.

## Folders
`app/` `data/` `notebooks/` `src/` `models/` `reports/`

## Team
| Name | Roll number | GitHub | Contribution |
|---|---|---|---|
| Saman Imran | F2024CS018 | samanimran944-beep | ADD |
| Hafiza Aiman Mudassar | F2024CS030 | CodeByAiman | ADD |
| Hafsa Mudassar | TF2024CS052 | mahamudassar08-cmyk | ADD |
| Maryam Nauman | TF2024CS054 | MaryamNauman3112 | ADD |

## References
[1] P. Tschandl, C. Rosendahl, and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Sci. Data*, vol. 5, Art. no. 180161, 2018.

[2] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. ICML*, 2019, pp. 6105-6114.

[3] R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE ICCV*, 2017, pp. 618-626.

# DermaBalance
Skin lesion classification (7 classes) on HAM10000.

## Dataset
HAM10000, 10,015 images, CC BY-NC 4.0: https://doi.org/10.7910/DVN/DBW86T
Images are not stored in this repo; the notebook downloads them.

## How to run
Open 01_eda_baseline.ipynb in Google Colab, select T4 GPU, Run all.

## Baseline results (test set)
| Model | Accuracy | Precision | Recall | F1-score (macro) | Balanced acc. | Training time |
|---|---|---|---|---|---|---|
| Baseline 1: Random Forest | 0.7149 | 0.4231 | 0.3244 | 0.3284 | 0.3244 | 1.4 min |
| Baseline 2: Simple CNN | 0.5767 | 0.4043 | 0.5035 | 0.4264 | 0.5035 | 1.7 min |
| Baseline 3: EfficientNet-B0 | 0.8034 | 0.6841 | 0.6853 | 0.677 | 0.6853 | 15.4 min |

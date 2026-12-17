# DermaBalance
Improving rare-class skin lesion classification with uncertainty flagging.
This is a student project, not a diagnostic tool.

## Team
- Saman Imran (F2024CS018), GitHub: samanimran944-beep
- Hafiza Aiman Mudassar (F2024CS030), GitHub: CodeByAiman
- Hafsa Mudassar (TF2024CS052), GitHub: mahamudassar08-cmyk
- Maryam Nauman (TF2024CS053), GitHub: MaryamNauman3112

## Dataset
HAM10000: 10,015 images, 7 classes, CC BY-NC 4.0: https://doi.org/10.7910/DVN/DBW86T
2 exact duplicates removed. Split by lesion, about 70/15/15, seed 42.
The dataset is not stored in this repo.

## How to run
1. Open `notebooks/01_eda_baseline.ipynb` in Google Colab.
2. Select Runtime > Change runtime type > T4 GPU.
3. Click Runtime > Run all (the dataset downloads automatically).

## Baseline results (test set)
| Model | Accuracy | Precision | Recall | F1-score (macro) | Balanced acc. | Training time |
|---|---|---|---|---|---|---|
| Baseline 1: Random Forest | 0.7149 | 0.4231 | 0.3244 | 0.3284 | 0.3244 | 1.4 min |
| Baseline 2: Simple CNN | 0.6048 | 0.4057 | 0.5553 | 0.4387 | 0.5553 | 2.0 min |

## Folders
data/ notebooks/ src/ models/ reports/ app/

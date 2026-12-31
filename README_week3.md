## Week 3 results

| Model | Accuracy | Precision | Recall | F1 | Params | Time |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest (Week 2) | 0.7149 | 0.4231 | 0.3244 | 0.3284 | [email protected] | 1.4 min |
| Simple CNN (Week 2) | 0.6048 | 0.4057 | 0.5553 | 0.4387 | 4.3 M | 2.0 min |
| Proposed (mean of 3) | 0.8137 ± 0.0526 | 0.7241 ± 0.0469 | 0.6995 ± 0.0407 | 0.7033 ± 0.0455 | 4.0 M | 4.9 min |

### Tuning

| lr | bs | dropout | mel_boost | optimizer | epochs | val_score |
| --- | --- | --- | --- | --- | --- | --- |
| 0.001 | 32 | 0.3 | 1.0 | AdamW | 8 | 0.7435 |
| 0.0003 | 32 | 0.3 | 1.5 | AdamW | 8 | 0.7007 |
| 0.0003 | 64 | 0.5 | 2.0 | AdamW | 8 | 0.6847 |
| 0.0001 | 32 | 0.3 | 1.5 | AdamW | 8 | 0.6756 |
| 0.0003 | 32 | 0.5 | 2.0 | AdamW | 8 | 0.7091 |
| 0.0001 | 64 | 0.4 | 1.0 | AdamW | 8 | 0.6696 |

### Ablation

| Configuration | Accuracy | Precision | Recall | F1 | Mel_recall |
| --- | --- | --- | --- | --- | --- |
| A. From scratch | 0.6553 | 0.4042 | 0.4667 | 0.3984 | 0.6724 |
| B. + Transfer learning | 0.7446 | 0.6587 | 0.6386 | 0.6244 | 0.7567 |
| C. + Augmentation | 0.8152 | 0.6831 | 0.7075 | 0.6784 | 0.7146 |
| D. Full model | 0.8137 | 0.7241 | 0.6995 | 0.7033 | 0.6877 |
| E. Full without class weights | 0.8375 | 0.7554 | 0.6951 | 0.7174 | 0.6322 |
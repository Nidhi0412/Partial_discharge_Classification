# Manuscript tables

## Table 1. development oof image performance

| Model | Accuracy (%) | 95% CI (%) | Balanced accuracy (%) | Macro F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Small CNN | 62.51 | 58.89-66.05 | 60.46 | 0.6028 | 0.6828 |
| MobileNet (frozen) | 69.08 | 67.01-71.22 | 69.76 | 0.6904 | 0.7958 |
| MobileNet (fine-tuned) | 73.06 | 70.92-75.28 | 74.13 | 0.7306 | 0.8297 |
| VGG16 | 89.82 | 88.12-91.37 | 89.74 | 0.8966 | 0.9647 |
| ResNet50 | 90.63 | 89.00-92.18 | 90.54 | 0.9048 | 0.9697 |

## Table 2. development oof waveform performance

| Model | Accuracy (%) | 95% CI (%) | Balanced accuracy (%) | Macro F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Small CNN | 70.11 | 64.58-75.65 | 65.77 | 0.6368 | 0.8680 |
| MobileNet (frozen) | 92.99 | 89.67-95.94 | 93.31 | 0.9292 | 0.9832 |
| MobileNet (fine-tuned) | 92.25 | 88.93-95.20 | 92.94 | 0.9222 | 0.9924 |
| VGG16 | 99.26 | 98.15-100.00 | 99.25 | 0.9925 | 0.9999 |
| ResNet50 | 99.63 | 98.89-100.00 | 99.67 | 0.9963 | 0.9999 |

## Table 3. holdout image performance

| Model | Accuracy (%) | 95% CI (%) | Balanced accuracy (%) | Macro F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Small CNN | 69.55 | 64.78-74.33 | 69.73 | 0.6935 | 0.7134 |
| MobileNet (frozen) | 73.13 | 69.25-77.01 | 73.38 | 0.7296 | 0.8370 |
| MobileNet (fine-tuned) | 80.90 | 77.01-84.78 | 80.79 | 0.8063 | 0.8755 |
| VGG16 | 87.46 | 82.99-91.34 | 87.48 | 0.8729 | 0.9523 |
| ResNet50 | 87.16 | 83.58-90.45 | 87.21 | 0.8700 | 0.9492 |

## Table 4. holdout waveform performance

| Model | Accuracy (%) | 95% CI (%) | Balanced accuracy (%) | Macro F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Small CNN | 79.10 | 68.66-88.06 | 75.86 | 0.7631 | 0.9510 |
| MobileNet (frozen) | 100.00 | 100.00-100.00 | 100.00 | 1.0000 | 1.0000 |
| MobileNet (fine-tuned) | 100.00 | 100.00-100.00 | 100.00 | 1.0000 | 1.0000 |
| VGG16 | 97.01 | 92.54-100.00 | 96.96 | 0.9696 | 0.9991 |
| ResNet50 | 100.00 | 100.00-100.00 | 100.00 | 1.0000 | 1.0000 |

## Table 5. holdout calibration

| Model | Image AP | Image Brier | Image ECE | Waveform AP | Waveform Brier | Waveform ECE |
| --- | --- | --- | --- | --- | --- | --- |
| Small CNN | 0.7704 | 0.2053 | 0.0693 | 0.9403 | 0.1826 | 0.1942 |
| MobileNet (frozen) | 0.8752 | 0.1660 | 0.0639 | 1.0000 | 0.1184 | 0.3356 |
| MobileNet (fine-tuned) | 0.9048 | 0.1470 | 0.0674 | 1.0000 | 0.0923 | 0.2920 |
| VGG16 | 0.9607 | 0.0845 | 0.0450 | 0.9993 | 0.0362 | 0.1466 |
| ResNet50 | 0.9602 | 0.0916 | 0.0336 | 1.0000 | 0.0394 | 0.1651 |

All confidence intervals are 95% waveform-group bootstrap intervals (5,000 draws). For 67/67 decisions the empirical interval collapses to 100%-100%; the Wilson reference interval is 94.58%-100% under independent Bernoulli captures. These intervals do not establish independent specimens or sessions. AP denotes average precision; Brier and ECE are probability metrics, not accuracy. Single-column table images show a subset of the editable full tables.

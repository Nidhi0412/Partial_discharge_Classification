# Embedding head comparison

The replacement classifiers used the saved fine-tuned VGG16 and corrected ResNet50 checkpoints. The locked evaluation comprised 320 Nomex and Teflon recordings. Model inputs, split hashes, and original CNN predictions were verified against the recorded artifacts.

## Clean holdout macro-F1 (%)

| Head | VGG16 | ResNet50 |
|---|---:|---:|
| Original CNN | 100.00% | 99.37% |
| Gnostic centroid | 100.00% | 97.81% |
| Mean centroid | 100.00% | 98.44% |
| Geometric median | 100.00% | 98.12% |
| Logistic regression | 100.00% | 99.37% |
| SVM | 100.00% | 99.69% |
| Random forest | 100.00% | 99.69% |

## Synthetic label noise

Each cell gives mean recording-level macro-F1 across 5, 10, and 25 training recordings per class with 10 draws per budget. See the CSV and figures for individual budgets.

| Backbone | Head | 0% flipped | 20% flipped | 40% flipped |
|---|---|---:|---:|---:|
| VGG16 | Gnostic centroid | 100.00% | 100.00% | 100.00% |
| VGG16 | Mean centroid | 100.00% | 100.00% | 100.00% |
| VGG16 | Geometric median | 100.00% | 100.00% | 100.00% |
| VGG16 | Logistic regression | 100.00% | 100.00% | 100.00% |
| VGG16 | SVM | 100.00% | 100.00% | 99.97% |
| VGG16 | Random forest | 100.00% | 95.06% | 69.33% |
| ResNet50 | Gnostic centroid | 86.50% | 87.87% | 79.32% |
| ResNet50 | Mean centroid | 93.49% | 92.53% | 75.03% |
| ResNet50 | Geometric median | 91.32% | 91.33% | 77.87% |
| ResNet50 | Logistic regression | 94.77% | 92.70% | 72.50% |
| ResNet50 | SVM | 95.19% | 91.92% | 71.61% |
| ResNet50 | Random forest | 98.08% | 90.75% | 66.15% |

The label-noise experiment corrupts only labels provided to the replacement head. The original CNN is included in the clean comparison. The frozen encoders were fine-tuned on the original development data, so the scarcity results apply to fitting a new head given those embeddings.

The gnostic centroid is a custom classifier using the MAGNET fidelity equation for residual weights. SVM and centroid scores are uncalibrated. The ResNet50 embeddings were extracted with ONNX Runtime DirectML and checked against the native TensorFlow output on the first batch of each partition. VGG16 used native TensorFlow.

- [Clean holdout metrics](holdout_summary.csv)
- [Label-noise summaries](robustness_summary.csv)
- [VGG16 comparison](VGG16/head_comparison.pdf) and [label-noise curves](VGG16/label_noise.pdf)
- [ResNet50 comparison](ResNet50/head_comparison.pdf) and [label-noise curves](ResNet50/label_noise.pdf)
- Original VGG16 [ROC curve](VGG16/original_cnn_figures/roc.png) and [confusion matrix](VGG16/original_cnn_figures/confusion_matrix.png)
- Original ResNet50 [ROC curve](ResNet50/original_cnn_figures/roc.png) and [confusion matrix](ResNet50/original_cnn_figures/confusion_matrix.png)

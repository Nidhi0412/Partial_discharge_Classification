# ResNet50 adaptation on mixed original and noisy waveforms

**Final-block adaptation helped the gnostic centroid at 20 and 10 dB and left its mean 0 dB macro-F1 unchanged at 53.48%.** SVM and random forest were the strongest heads at 0 dB after adaptation. The gnostic-minus-mean-centroid difference was −3.02 percentage points (conditional paired parent-bootstrap 95% interval −9.97 to +2.84).

| Mixed head training | Frozen 20 dB | Adapted 20 dB | Frozen 10 dB | Adapted 10 dB | Frozen 0 dB | Adapted 0 dB |
|---|---:|---:|---:|---:|---:|---:|
| Gnostic centroid | 89.68% | 91.44% | 81.26% | 84.10% | 53.48% | 53.48% |
| Mean centroid | 89.68% | 89.68% | 78.33% | 79.31% | 56.50% | 56.50% |
| Geometric median | 89.68% | 89.68% | 81.26% | 81.26% | 55.13% | 55.13% |
| Logistic regression | 88.80% | 89.68% | 87.77% | 88.67% | 72.10% | 78.33% |
| SVM | 92.29% | 92.29% | 87.77% | 88.67% | 83.13% | 85.93% |
| Random forest | 92.29% | 92.29% | 90.50% | 91.40% | 84.20% | 85.12% |

All values are mean recording-level macro-F1 across three noise seeds on the same 39 original flat-electrode holdout recordings. The gnostic centroid trained with original views alone scored 92.29% with either encoder. On the 31-recording validation partition at 0 dB, adapted mixed-training macro-F1 was 61.37% for the gnostic head, 62.98% for the mean centroid, 78.93% for random forest and 81.22% for SVM.

The adaptation arm initialized from the saved pilot encoder. A new binary layer was fitted on a 1:1 mixture of original and 0 dB training views using seed 43, followed by fine-tuning the three convolutions in the final residual unit. Checkpoint comparison verified that only these three kernels and biases changed. Selection used original validation loss, and every replacement head was refitted after the encoder was frozen. The same selected encoder is used for all three head-training seeds. This is an exploratory comparison on an already inspected holdout. The adaptation arm combines additional training and exposure to noisy views.

[Frozen comparison](../mixed_training/RESULTS.md) · [Adapted comparison figure](mixed_training_comparison.pdf) · [Per-arm scores](head_scores.csv) · [Paired contrasts](paired_contrasts.csv) · [Adaptation history](adaptation_history.json)

# Mixing original and noisy training scalograms

**Adding original views partly recovered performance at 0 dB.** The frozen-encoder gnostic centroid rose from 33.90% with noisy-only training to 53.48% macro-F1 with mixed training. The paired difference was +19.58 percentage points (conditional parent-bootstrap 95% interval +6.62 to +32.36). The ordinary centroid scored 56.50% with the same mixed views and random forest scored 84.20%.

| Frozen encoder, mixed training | 20 dB | 10 dB | 0 dB |
|---|---:|---:|---:|
| Gnostic centroid | 89.68% | 81.26% | 53.48% |
| Mean centroid | 89.68% | 78.33% | 56.50% |
| Geometric median | 89.68% | 81.26% | 55.13% |
| Logistic regression | 88.80% | 87.77% | 72.10% |
| SVM | 92.29% | 87.77% | 83.13% |
| Random forest | 92.29% | 90.50% | 84.20% |

On the original 31-recording validation partition at 0 dB, mixed-training macro-F1 was 59.87% for the gnostic centroid and 62.98% for the mean centroid. On the 39-recording original holdout, the paired gnostic-minus-mean difference was −3.02 points (95% interval −9.97 to +2.84). At 10 dB the gnostic head matched the geometric median and exceeded the mean centroid by 2.93 points.

## What the weights show

At 0 dB, the noisy view received lower weight than its paired original view in 68.75% of Nomex pairs and 36.78% of Teflon pairs, pooling the three repeated training seeds. Median Nomex weights were 0.311 for original views and 0.221 for noisy views. Median Teflon weights were 0.231 and 0.287, respectively. Larger original-to-noisy embedding displacement was associated with lower noisy-view weights within each material (descriptive pooled Spearman correlations −0.62 and −0.36). The weighting responds differently across the two materials, which is relevant when interpreting a single aggregate robustness score.

## Design and scope

The fixed mixture gives each of the 122 training parents one original view and one noisy view for each severity and seed. Every head saw the same features and labels. The encoder was frozen at the saved original-waveform checkpoint. All comparisons use the original validation and previously inspected holdout recordings. These are exploratory internal results. Bootstrap draws move all seed predictions together for each sampled holdout parent and are conditional on the fitted models and this fixed split.

[PNG figure](mixed_training_comparison.png) · [PDF figure](mixed_training_comparison.pdf) · [Per-arm scores](head_scores.csv) · [Paired contrasts](paired_contrasts.csv)

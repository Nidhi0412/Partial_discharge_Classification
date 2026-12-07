# ResNet50 head comparison under synthetic waveform noise

**The pilot found no gnostic advantage at the primary 0 dB condition.** All six heads predicted Nomex for all 39 original held-out recordings in each of the three severe-noise training runs. The gnostic and ordinary centroids therefore both scored 33.90% macro-F1. Their paired difference was 0.00 percentage points, with a degenerate conditional bootstrap interval of [0.00, 0.00] because the predicted labels were identical.

## Holdout macro-F1 (%)

| Head | Original training | 20 dB | 10 dB | 0 dB |
|---|---:|---:|---:|---:|
| Gnostic centroid | 92.29 | 87.08 | 71.04 | 33.90 |
| Ordinary centroid | 89.68 | 87.04 | 68.85 | 33.90 |
| Geometric median | 89.68 | 87.04 | 68.85 | 33.90 |
| Logistic regression | 87.04 | 87.04 | 68.85 | 33.90 |
| SVM | 89.68 | 88.80 | 68.85 | 33.90 |
| Random forest | 92.29 | 90.55 | 74.25 | 33.90 |

Noisy conditions show the mean across three simulated training-noise seeds. Every head uses the same fine-tuned ResNet50 encoder and held-out recordings. The gnostic centroid exceeded the ordinary centroid by 2.19 percentage points at 10 dB, while random forest achieved the highest mean at that level. These are descriptive secondary comparisons.

The earlier label-flip experiment changed the labels given to the head. This pilot used unchanged labels and corrupted the waveforms before generating the training images. It tests whether a head fitted on noisy features transfers to original inputs, conditional on an encoder adapted to original waveforms. The all-Nomex predictions at 0 dB show failure in that setting. The data cover flat electrodes and one split with 39 test captures.

[Protocol](PROTOCOL.md) · [PNG figure](noise_comparison.png) · [PDF figure](noise_comparison.pdf) · [Per-seed scores](head_scores.csv) · [Primary contrast](primary_contrast.json)

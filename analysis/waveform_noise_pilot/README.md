# Does Machine Gnostics help when PD training waveforms are noisy?

In this flat-electrode pilot, mixing original and noisy training views helped the gnostic centroid, especially at 0 dB. Adapting ResNet50's last residual unit improved its results at 10 and 20 dB. SVM and random forest were stronger under the most severe noise.

## What we changed

The pilot used 192 audited CH1 recordings of Nomex and Teflon under flat electrodes. The waveform-level split had 122 training, 31 validation and 39 holdout parents. We added Gaussian noise to the training voltage waveforms before rendering scalograms. The material labels were retained, and evaluation used the original recordings. The injected-noise levels were 20, 10 and 0 dB relative to observed event power. The original recordings may already contain measurement noise.

1. **Baseline.** Initialize ResNet50 from ImageNet and fine-tune it on original development images. Freeze it and compare heads fitted on original-only or noisy-only views.
2. **Mixed training.** Give every training parent one original and one noisy view per run. Keep the same frozen encoder, noise realizations and evaluation recordings across classifiers.
3. **Encoder adaptation.** Starting from the pilot checkpoint, adapt only the convolutions in the final residual unit using a fixed original/0 dB training mixture. Freeze the updated encoder and refit all heads. Checkpoint inspection verified that the changes were confined to those three convolutions.

## What we found

| Mean holdout macro-F1 | 20 dB | 10 dB | 0 dB |
|---|---:|---:|---:|
| Gnostic centroid, noisy-only training | 87.08% | 71.04% | 33.90% |
| Gnostic centroid, mixed training | 89.68% | 81.26% | 53.48% |
| Gnostic centroid, mixed training and adapted encoder | 91.44% | 84.10% | 53.48% |
| Ordinary centroid, mixed training and adapted encoder | 89.68% | 79.31% | 56.50% |
| Best adapted benchmark | 92.29% (SVM and RF) | 91.40% (RF) | 85.93% (SVM) |

At 0 dB, all noisy-only heads in the baseline predicted Nomex for every holdout recording. Adding original views raised gnostic macro-F1 by **19.58 percentage points** with the frozen encoder (paired 95% interval +6.62 to +32.36). Under the same mixed training, the adapted gnostic head scored **3.02 points below** the ordinary centroid at 0 dB (paired 95% interval −9.97 to +2.84). At 10 dB it scored **4.79 points above** that control, a descriptive secondary result.

The gnostic head weights samples by distance from the assigned class prototype. The frozen-encoder weight audit at 0 dB showed that it downweighted the noisy view relative to its paired original in 69% of Nomex pairs and 37% of Teflon pairs. The rule responded differently across materials. The audit alone cannot establish why the scores differed.

## Scope and reproducibility

These are exploratory results from one flat-electrode cohort and an already inspected 39-recording holdout. The noise seeds reuse those recordings. The paired bootstrap intervals are conditional on the fitted encoders, heads and seeds. The adaptation arm evaluates additional training with noisy views together. A matched original-only adaptation would be needed to isolate the effect of exposing the encoder to noisy inputs.

- [Waveform split, noise protocol and initial run commands](PROTOCOL.md)
- [Baseline findings and figures](RESULTS.md)
- [Mixed-training findings and weight audit](mixed_training/RESULTS.md)
- [Adapted-encoder findings and figures](adapted_training/RESULTS.md)
- [Earlier label-noise experiment and rationale](../embedding_head_comparison/MACHINE_GNOSTICS_HEAD.md)

From the project directory, after generating the arrays and pilot encoder using the protocol above, run the follow-up comparisons with new output directories.

The repository contains aggregate results. The reproduction commands generate split and noise manifests, predictions, per-view weights, and checkpoints locally.

```powershell
python code/run_mixed_waveform_heads.py --data runtime_cache/noise_pilot --encoder analysis/waveform_noise_pilot/encoder.keras --out analysis/noise_mixed_reproduction
python code/run_mixed_waveform_heads.py --data runtime_cache/noise_pilot --encoder analysis/waveform_noise_pilot/encoder.keras --out analysis/noise_adapted_reproduction --adapt
```

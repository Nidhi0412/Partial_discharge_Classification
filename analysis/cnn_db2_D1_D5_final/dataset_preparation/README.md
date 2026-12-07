# Phase 1 review — waveform-grouped db2 D1–D5 dataset

The audit verified 400 original CSV files. It confirmed 54 duplicate CH1 files and eight invalid files, leaving **338 distinct usable waveforms** and **1,690 Representation B scalograms**. The existing PNGs were reused. Each waveform contributes one image for each true db2 detail level, D1–D5, followed by Morlet CWT. The shared acquisition-analysis grid has a 0.8 ns sampling interval and 4,375 samples.

| Configuration | Eligible waveforms | Development waveforms | Holdout waveforms |
|---|---:|---:|---:|
| Nomex-pointed | 47 | 38 | 9 |
| Nomex-flat | 100 | 80 | 20 |
| Teflon-pointed | 99 | 79 | 20 |
| Teflon-flat | 92 | 74 | 18 |
| Total | 338 | 271 | 67 |

The fixed partition contains 1,355 development images and 335 holdout images. Folds 1, 2, 3 and 5 each have 217 training and 54 validation waveforms (1,085 and 270 images). Fold 4 has 216 training and 55 validation waveforms (1,080 and 275 images). All 120 overlap checks passed, including original CSV, parsed CH1, common-grid, PNG and decoded-pixel hashes. The zero-lag similarity screen flagged zero cross-assignment pairs at an absolute cosine threshold of 0.995. That diagnostic has limited sensitivity to shifted or transformed near-duplicates. [Fold counts](fold_distribution.csv) · [Overlap checks](leakage_verification.json)

The acquisition-only screen achieved **100% development out-of-fold balanced accuracy**. Source start times were disjoint by material even within flat electrodes at the same acquisition rate. The shared grid and axis-free scalograms omit timestamps and metadata, but acquisition-linked waveform signatures may remain. The cohort supports internal evaluation under the recorded setup, and reliable specimen or session identifiers were unavailable. [Shortcut screen](shortcut_screen.json)

The existing trainer accepted the expanded split format. A validation-only input test verified both ordinary unit-scale and corrected ResNet50 preprocessing. The planned order is Small CNN, frozen MobileNetV3-Small, fine-tuned MobileNetV3-Small, VGG16, and corrected ResNet50 with a fresh frozen-head stage. The executed November configurations are recorded alongside the proposed settings. The audit snapshot showed 576.55 GiB free disk, 0.25 GiB available RAM and an MX250 with 2 GiB VRAM. Available memory was below the trainer's 1.5 GiB reserve. Native Windows TensorFlow was CPU-only in the local environment. [Input test](trainer_input_smoke.json) · [Model configurations](model_configuration_comparison.csv) · [Resource snapshot](resource_snapshot.json)

**Phase 2 awaits explicit approval.** No CNN training or holdout scoring was performed.

## Reproduce the audit

From the classification repository, use the local source CSVs, the existing recovery PNGs and manifests, and the companion Machine Gnostics repository. The source-linked manifests and representative waveform images are local outputs.

```powershell
python code/audit_db2_final_dataset.py --out analysis/cnn_db2_D1_D5_final/dataset_preparation_recheck
```

[Workflow diagram](waveform_to_scalogram.svg) · [Distribution figure](dataset_distribution.pdf) · [Preprocessing settings](preprocessing_config.json)

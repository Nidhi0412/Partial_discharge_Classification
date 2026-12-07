# Waveform-grouped CNN dataset recovery

Verified 400 source files and retained 338 common-grid parents. The generator created 2028 unique image files and 3380 representation-membership rows. A and B share D1–D4 PNGs.

Leakage verification passed: **True**. The holdout and all five development boundaries were checked for parent, source file, waveform, common-grid group and exact PNG overlap.

## Dataset counts

| Configuration | Eligible | Development | Holdout | A | B | C |
|---|---:|---:|---:|---:|---:|---:|
| NP | 47 | 38 | 9 | 188 | 235 | 47 |
| NF | 100 | 80 | 20 | 400 | 500 | 100 |
| TP | 99 | 79 | 20 | 396 | 495 | 99 |
| TF | 92 | 74 | 18 | 368 | 460 | 92 |

## Shortcut screen

Development-only out-of-fold balanced accuracy with single feature families:

- acquisition only — 100.00%
- baseline only — 91.21%
- rendering bound only — 91.67%

Nomex-pointed was the only configuration acquired at 0.4 ns. Common-grid conversion matches the analysis sampling rate but acquisition signatures can persist. Baseline and display statistics may reflect acquisition or waveform differences. Per-image magnitude normalization uses the same rule for every capture. No verified specimen or session identifiers were available. This is internal source-grouped validation.

The original time-axis start values were disjoint by material throughout this cohort. They ranged from −2.432 to −1.546 µs for Nomex and −3.992 to −3.152 µs for Teflon. The gap persisted within flat electrodes at the same acquisition rate. All output scalograms use the shared physical analysis window and omit original time-axis metadata. The metadata screen therefore identifies an acquisition confound in the cohort, while the baseline-only result shows that waveform statistics can still separate the classes. Any later CNN result should be interpreted as material classification within this acquisition setup.

## Review gate

Dataset preparation only. Review the distributions, shortcut screen and example images before training a CNN. A and B use one rendering per included detail level. C uses waveform Morlet CWT. Scale rows in DWT–CWT images refer to the decimated coefficient sequence.

- [Distribution table](distribution.csv)
- [Preprocessing configuration](preprocessing.json)
- [Leakage checks](leakage_verification.json)
- [Shortcut screen](shortcut_screen.json)

The raw audit, waveform and image manifests, grouped split, generated PNGs, and representative waveform figures are local outputs. To generate them with access to the source recordings and companion repository, run from the classification project directory:

```powershell
python code/prepare_waveform_grouped_recovery.py --out analysis/cnn_waveform_grouped_reproduction
```

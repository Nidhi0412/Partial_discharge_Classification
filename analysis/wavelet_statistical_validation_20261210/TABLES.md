# Numerical tables

## Table 1. primary associations

A2 db2. D interval is descriptive; dominance uses simultaneous diagonals.

| Descriptor | M | G | I | D | D_CI | Dominance |
| --- | --- | --- | --- | --- | --- | --- |
| log10_total_energy | 1.1299 | 0.2560 | 0.5681 | 0.8738 | [0.7669, 0.9845] | True |
| entropy | -0.1874 | -0.1762 | 0.0507 | 0.0113 | [-0.0511, 0.0743] | False |

## Table 2. primary diagonals

Four primary Bonferroni simultaneous intervals, family-wise alpha .05.

| Descriptor | Diagonal | Estimate | Lower | Upper |
| --- | --- | --- | --- | --- |
| log10_total_energy | M_minus_G | 0.8738 | 0.7296 | 1.0180 |
| log10_total_energy | M_plus_G | 1.3859 | 1.2852 | 1.4866 |
| entropy | M_minus_G | -0.0113 | -0.0934 | 0.0709 |
| entropy | M_plus_G | -0.3636 | -0.4283 | -0.2990 |

## Table 3. between cell shares

Shares of equally weighted between-cell mean variation, not total waveform variance.

| Descriptor | Component | Share_percent |
| --- | --- | --- |
| log10_total_energy | material | 89.72 |
| log10_total_energy | electrode | 4.61 |
| log10_total_energy | interaction | 5.67 |
| entropy | material | 52.58 |
| entropy | electrode | 46.46 |
| entropy | interaction | 0.96 |

## Table 4. preprocessing sensitivity

Same 271 identities in every regime. A0/A1 inference is exploratory.

| Regime | Descriptor | M | G | Dominance |
| --- | --- | --- | --- | --- |
| A0 | log10_total_energy | 1.0016 | 0.3260 | True |
| A0 | entropy | -0.1615 | -0.1685 | False |
| A1 | log10_total_energy | 1.1293 | 0.2502 | True |
| A1 | entropy | -0.1677 | -0.1743 | False |
| A2 | log10_total_energy | 1.1299 | 0.2560 | True |
| A2 | entropy | -0.1874 | -0.1762 | False |

## Table 5. wavelet sensitivity

A2 db1-db4; db2 primary, other bases secondary.

| Wavelet | Descriptor | M | G | Dominance |
| --- | --- | --- | --- | --- |
| db1 | log10_total_energy | 1.1317 | 0.2566 | True |
| db1 | entropy | -0.2263 | -0.1109 | True |
| db2 | log10_total_energy | 1.1299 | 0.2560 | True |
| db2 | entropy | -0.1874 | -0.1762 | False |
| db3 | log10_total_energy | 1.1303 | 0.2567 | True |
| db3 | entropy | -0.1001 | -0.1809 | False |
| db4 | log10_total_energy | 1.1300 | 0.2562 | True |
| db4 | entropy | -0.1483 | -0.1973 | False |

## Table 6. predictive target comparison

Balanced accuracy (%) and matched saved-OOF difference intervals (percentage points). Targets differ; no McNemar test.

| Wavelet | Features | Material_BA | Electrode_BA | Difference_pp | CI_pp |
| --- | --- | --- | --- | --- | --- |
| db1 | F1 | 94.94 | 73.70 | 21.24 | [17.21, 25.12] |
| db1 | F2 | 75.85 | 65.90 | 9.95 | [2.95, 16.97] |
| db1 | F3 | 95.04 | 73.49 | 21.55 | [17.25, 25.70] |
| db1 | F4 | 88.32 | 75.34 | 12.98 | [6.93, 19.01] |
| db1 | F5 | 97.42 | 88.62 | 8.80 | [4.50, 13.11] |
| db2 | F1 | 94.52 | 73.70 | 20.82 | [16.68, 24.79] |
| db2 | F2 | 73.40 | 68.99 | 4.41 | [-2.95, 12.03] |
| db2 | F3 | 95.36 | 72.19 | 23.17 | [18.01, 28.26] |
| db2 | F4 | 91.03 | 77.88 | 13.15 | [7.53, 18.70] |
| db2 | F5 | 95.82 | 90.86 | 4.97 | [0.88, 9.05] |
| db3 | F1 | 94.94 | 73.70 | 21.24 | [17.21, 25.12] |
| db3 | F2 | 67.15 | 64.93 | 2.22 | [-5.02, 9.34] |
| db3 | F3 | 95.04 | 71.54 | 23.49 | [18.06, 28.82] |
| db3 | F4 | 91.42 | 70.17 | 21.24 | [15.54, 26.94] |
| db3 | F5 | 98.27 | 90.86 | 7.41 | [3.75, 11.31] |
| db4 | F1 | 94.94 | 73.70 | 21.24 | [17.21, 25.12] |
| db4 | F2 | 69.23 | 67.59 | 1.63 | [-5.95, 9.08] |
| db4 | F3 | 94.61 | 70.05 | 24.56 | [18.87, 30.07] |
| db4 | F4 | 93.15 | 74.24 | 18.91 | [13.22, 24.43] |
| db4 | F5 | 99.02 | 90.86 | 8.16 | [4.63, 11.84] |

## Table 7. descriptor cnn comparison

Exploratory post-CNN comparison to db2 F5. Descriptive unadjusted matched intervals; validation-guided CNN checkpoints.

| CNN | CNN_BA | Baseline_BA | Difference_pp | CI_pp |
| --- | --- | --- | --- | --- |
| Small CNN | 65.77 | 95.82 | -30.05 | [-34.65, -25.42] |
| MobileNet frozen | 93.31 | 95.82 | -2.52 | [-6.50, 1.43] |
| MobileNet fine-tuned | 92.94 | 95.82 | -2.88 | [-6.60, 0.95] |
| VGG16 | 99.25 | 95.82 | 3.43 | [0.85, 6.23] |
| ResNet50 | 99.67 | 95.82 | 3.85 | [1.50, 6.52] |

## Table 8. single detail aggregation

Development OOF balanced accuracy (%). The fixed mean is never replaced by a selected detail subset.

| Model | Mean_BA | D1_BA | D2_BA | D3_BA | D4_BA | D5_BA |
| --- | --- | --- | --- | --- | --- | --- |
| Small CNN | 65.77 | 45.18 | 70.72 | 64.18 | 61.71 | 60.51 |
| MobileNet frozen | 93.31 | 51.31 | 88.90 | 69.10 | 69.90 | 69.61 |
| MobileNet fine-tuned | 92.94 | 54.58 | 90.14 | 73.12 | 74.99 | 77.82 |
| VGG16 | 99.25 | 79.05 | 96.96 | 88.42 | 86.20 | 98.08 |
| ResNet50 | 99.67 | 85.60 | 97.42 | 84.18 | 88.16 | 97.32 |

## Table 9. acquisition metadata

Observed acquisition support; material start-time ranges are disjoint even within geometry.

| Cell | N | dt_ns | Start_min_us | Start_max_us |
| --- | --- | --- | --- | --- |
| NP | 38 | 0.4 | -1.692 | -1.546 |
| NF | 80 | 0.8 | -2.432 | -2.368 |
| TP | 79 | 0.8 | -3.240 | -3.240 |
| TF | 74 | 0.8 | -3.992 | -3.152 |

## Table 10. window diagnostics

Native-grid retention uses identical offset/dt basis in numerator and denominator. Diagnostic flags never exclude observations.

| Cell | N | Retention_min | Retention_median | Retention_max | Baseline_flags | Boundary_flags |
| --- | --- | --- | --- | --- | --- | --- |
| NP | 38 | 0.8641 | 0.9624 | 0.9894 | 3 | 0 |
| NF | 80 | 0.3642 | 0.6760 | 0.9064 | 48 | 1 |
| TP | 79 | 0.3819 | 0.7214 | 0.9150 | 4 | 0 |
| TF | 74 | 0.0198 | 0.5583 | 0.8820 | 27 | 0 |

## Table 11. wavelet properties

Filter/support lengths and vanishing moments; five-level feasibility checked using actual PyWavelets filter lengths.

| wavelet | filter_length | support_length | vanishing_moments | max_level_A2 | boundary |
| --- | --- | --- | --- | --- | --- |
| db1 | 2 | 1 | 1 | 12 | symmetric |
| db2 | 4 | 3 | 2 | 10 | symmetric |
| db3 | 6 | 5 | 3 | 9 | symmetric |
| db4 | 8 | 7 | 4 | 9 | symmetric |

## Table 12. db2 factorial contrasts

Seven pointwise 95% Welch contrasts per primary descriptor. Holm p-values use all 336 A2 descriptor/base/contrast tests; energy estimates are on log10 scale, entropy in bits.

| Descriptor | Contrast | Estimate | CI | Holm_p |
| --- | --- | --- | --- | --- |
| log10_total_energy | material | 1.1299 | [1.0616, 1.1982] | 1.37e-77 |
| log10_total_energy | electrode | 0.2560 | [0.1877, 0.3243] | 6.33e-10 |
| log10_total_energy | interaction | 0.5681 | [0.4315, 0.7047] | 5.79e-12 |
| log10_total_energy | material_pointed | 1.4139 | [1.3247, 1.5031] | 5.51e-37 |
| log10_total_energy | material_flat | 0.8458 | [0.7411, 0.9505] | 3.79e-31 |
| log10_total_energy | electrode_nomex | -0.0280 | [-0.1299, 0.0739] | 1 |
| log10_total_energy | electrode_teflon | 0.5401 | [0.4479, 0.6323] | 1.66e-18 |
| entropy | material | -0.1874 | [-0.2280, -0.1469] | 2.33e-14 |
| entropy | electrode | -0.1762 | [-0.2167, -0.1356] | 6.66e-13 |
| entropy | interaction | 0.0507 | [-0.0304, 0.1318] | 1 |
| entropy | material_pointed | -0.1621 | [-0.2268, -0.0974] | 0.000265 |
| entropy | material_flat | -0.2128 | [-0.2624, -0.1631] | 1.31e-11 |
| entropy | electrode_nomex | -0.2015 | [-0.2552, -0.1478] | 5.26e-08 |
| entropy | electrode_teflon | -0.1509 | [-0.2124, -0.0893] | 0.000289 |

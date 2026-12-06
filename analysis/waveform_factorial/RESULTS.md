# Material and electrode associations in UHF partial-discharge waveforms

The strongest comparison for the material-classification rationale is **Nomex versus Teflon under flat electrodes**. Both groups were sampled at 0.8 ns. With db2, Teflon had **6.58 times** the geometric-mean total detail energy of Nomex (95% CI 5.36 to 8.06) and **0.231 bits lower** mean Shannon entropy (95% CI 0.271 to 0.191 bits lower). Both contrasts remained below 0.001 after Holm adjustment. This is evidence of a material-associated difference under the recorded flat-electrode conditions.

## Sample audit

| Configuration | Source CSVs | Exact duplicate CH1 traces removed | Invalid CH1 traces excluded | Retained | Sample interval |
|---|---:|---:|---:|---:|---:|
| Nomex-pointed (NP) | 100 | 53 | 0 | 47 | 0.4 ns |
| Nomex-flat (NF) | 100 | 0 | 0 | 100 | 0.8 ns |
| Teflon-pointed (TP) | 100 | 0 | 1 | 99 | 0.8 ns |
| Teflon-flat (TF) | 100 | 1 | 7 | 92 | 0.8 ns |
| Total | 400 | 54 | 8 | 338 | |

Exact duplicates were identified by hashing the parsed CH1 amplitude sequence within each configuration. The eight invalid files failed the requirement for at least two finite TIME/CH1 samples. Every retained capture had 10,000 samples. The identified duplicates and exclusions are listed by source filename in the inventory.

## Methods text for the manuscript

We analysed the CH1 voltage trace of each distinct, usable UHF capture. We applied a five-level discrete wavelet transform with symmetric boundary extension for db1 through db4. We computed detail energy as the sum of squared coefficients within each true decomposition level D1 through D5. Total detail energy was the sum across these five levels. Shannon entropy was computed in bits from the five within-recording energy proportions. Total detail energy is a coefficient-domain measure in squared voltage units.

For each wavelet and feature, we modelled the four material–electrode cell means. The seven planned contrasts included equally weighted marginal material and electrode associations, the interaction, and four simple effects. We estimated energy contrasts on the log10 scale and back-transformed them to geometric-mean ratios. Entropy contrasts are differences in bits. Welch–Satterthwaite inference allows different variances across the four cells. Confidence intervals are pointwise 95% intervals and Holm-adjusted p-values account for the 196 contrasts in each analysis. The analysis uses recordings as the observational unit. Specimen, session and applied-voltage identifiers were unavailable for verified record-level adjustment, so inference is conditional on treating distinct captures as independent.

## Results text for the manuscript

Under flat electrodes at a common 0.8 ns sampling interval, the geometric-mean db2 total detail energy was 6.58 times higher for Teflon than Nomex (95% CI 5.36–8.06). Mean Shannon entropy was 0.231 bits lower for Teflon (95% CI −0.271 to −0.191 bits for the signed Teflon-minus-Nomex contrast). The flat-electrode total energy ratio ranged from 6.57 to 6.58 across the four Daubechies wavelets. This supports investigating material-associated UHF features under the recorded flat-electrode conditions. Figures show distributions and overlap at the recording level.

The full native-grid factorial comparison yielded a db2 Teflon-to-Nomex energy ratio of 14.88 under pointed electrodes (95% CI 12.56–17.63) and an interaction ratio of 2.26 (95% CI 1.74–2.95). The Nomex-pointed group was the only group sampled at 0.4 ns. Consequently, contrasts involving this group mix material or electrode associations with acquisition differences. The same DWT level at the two sampling intervals represents different nominal frequency ranges. Neither these associations nor the flat-electrode association isolate a causal material effect.

## Common-grid sensitivity analysis

We downsampled the 0.4 ns traces by a factor of two using polyphase antialias filtering, then took the middle 5,000 samples of each trace on the 0.8 ns grid. This matches the nominal sampling interval and window length for the transform. Centering uses the waveform midpoint. The analysis cannot recover the original acquisition bandwidth or eliminate differences in how the captures were acquired.

| db2 total detail energy contrast | Native-grid ratio (95% CI) | Common-grid ratio (95% CI) |
|---|---:|---:|
| Teflon / Nomex, flat | 6.58 (5.36–8.06) | 6.75 (5.47–8.34) |
| Teflon / Nomex, pointed | 14.88 (12.56–17.63) | 26.35 (21.98–31.58) |
| Pointed / flat, Nomex | 1.41 (1.16–1.72) | 0.90 (0.74–1.11) |
| Pointed / flat, Teflon | 3.20 (2.67–3.82) | 3.53 (2.92–4.26) |
| Interaction, pointed material ratio divided by flat material ratio | 2.26 (1.74–2.95) | 3.90 (2.96–5.15) |

The flat-electrode material comparison retained a similar magnitude. For the pointed material comparison and the Nomex electrode comparison, the magnitude varied appreciably with preprocessing. Use the flat-electrode finding as the main engineering result, with the factorial and sensitivity results providing context.

- [Common-grid factorial contrasts](common_grid/factorial_contrasts.csv)
- [Common-grid distributions and interaction plots](common_grid/distributions_and_interactions.pdf)
- [Common-grid energy effect-size heatmaps](common_grid/energy_effect_sizes.pdf)

## Files and placement

In the energy–entropy manuscript, place the methods after the wavelet energy and entropy definitions and the results before the CNN section. In the legacy hybrid Grad-CAM manuscript, this analysis can support a short material-characterisation subsection alongside the db2 wavelet description. It is a separate analysis of the original waveforms. It was performed after the archived CNN experiments and did not select their inputs or change their evaluation.

- [Source waveform audit](waveform_inventory.csv)
- [Recording-level features](recording_features.csv)
- [Descriptive statistics](descriptive_statistics.csv)
- [Factorial contrasts](factorial_contrasts.csv)
- [Distributions and interaction plots](distributions_and_interactions.pdf)
- [Energy effect-size heatmaps](energy_effect_sizes.pdf)

```powershell
python code/analyze_waveform_factorial.py --raw '../Data for Classification/Data for Classification' --out analysis/waveform_factorial_reproduction
python code/analyze_waveform_factorial.py --raw '../Data for Classification/Data for Classification' --out analysis/waveform_factorial_reproduction/common_grid --common-grid
```

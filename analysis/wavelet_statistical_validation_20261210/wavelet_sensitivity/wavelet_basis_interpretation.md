# Wavelet basis interpretation

## RQ3. Are the findings consistent across bases and preprocessing regimes?

Sensitivity analysis checks whether the associations survive reasonable representation changes without selecting a favorable CNN basis. A0 preserves native-grid descriptors, A1 preserves the earlier polyphase/middle-5,000 sensitivity preparation, and A2 uses the exact CNN-aligned FIR, physical window and baseline subtraction. All comparisons use the same 271 recording identities. Saved A0/A1 values were reproduced from the original sources for those identities; the earlier 338-waveform estimates were not pooled into the new inference.

Total-energy dominance is established for db1–db4 in all three regimes under the declared primary, secondary or exploratory families. Entropy dominance is established for db1 in the secondary/exploratory families, but not db2, db3 or db4. Contrast magnitudes change across preprocessing regimes, so stable signs or dominance should not be mistaken for identical effects. The `preprocessing_sensitivity` and `wavelet_sensitivity` tables, `paired_sensitivity.csv`, and `wavelet_sensitivity_forest_plots` figure retain these differences.

One identity matrix supplies every matched bootstrap draw across the corresponding regimes and wavelets. These analyses are correlated transformations of the same waveforms, not independent replications. The supported claim is stability of the observed energy association across the investigated choices. There were no controlled CNN comparisons across bases, depths or representations; db2, five levels and DWT-CWT cannot be declared optimal.



## RQ4. Are material-associated differences distributed across detail levels?

This question separates the distribution of coefficient energy from the strength of a material-associated contrast. True D1–D5 energies use `coeffs[-j]`. Absolute-energy inference uses log10 values; relative-energy inference uses proportion differences with the declared multiplicity control. The five relative components remain compositional and are not treated as independent features or independent scientific observations.

D2 has the largest pooled mean energy for all four bases. The largest absolute material log-energy contrast occurs at D1 for db1/db4 and at D2 for db2/db3. Thus, energy concentration and contrast magnitude need not peak at the same level. Exact results for every level, simple effect and basis are retained in `wavelet_sensitivity_contrasts.csv`, `detail_level_absolute_energy.csv`, `detail_level_relative_energy.csv` and `energy_contrast_level_comparison.csv`. The `detail_level_energy_distributions` and `material_electrode_detail_heatmaps` figures summarize distributions and signed contrasts.

db2 has four filter taps, support length three and two vanishing moments. Its compact support provides a reasonable fixed basis for local transient analysis, consistent with Daubechies theory and PD wavelet applications. The basis sensitivity results do not select a wavelet or identify a best CNN input. Squared coefficient energy is expressed in squared voltage units, not calibrated discharge energy in joules. Symmetric extension affects finite-record coefficients, and a true DWT level is not automatically a calibrated original RF band.


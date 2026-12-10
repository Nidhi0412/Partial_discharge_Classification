# Integrated wavelet characterisation and CNN validation of UHF partial discharge recordings

The investigation connects recording-level wavelet descriptors, material/electrode associations and existing CNN predictions. Its protocol was frozen after the CNN results became available and before the new computations. All new descriptor inference and logistic classification use the same 271 frozen development waveforms. The previous whole-cohort statistical results remain historical exploratory findings, and the previously evaluated 67-waveform CNN holdout was neither rescored nor treated as previously unexamined scientific data.

The principal finding is descriptor specific. Material-associated marginal contrasts dominate electrode-associated contrasts for total log detail energy under the declared primary test. The same conclusion is not established for db2 Shannon entropy. Conventional descriptors already provide strong predictive discrimination, and the existing CNN configurations show different increments relative to that baseline. Acquisition conditions remain an important limitation of all three forms of evidence.

## RQ1. Do material and electrode geometry exhibit different associations with wavelet characteristics?

The motivation is to test the original material-versus-electrode rationale at the waveform level, rather than use coefficient correlations as independent observations. Four cell means were estimated for NP, NF, TP and TF. Seven equally weighted factorial contrasts use log10 energy or entropy in bits, with Welch–Satterthwaite intervals and the frozen Holm families. The observational unit is one distinct development waveform: NP 38, NF 80, TP 79 and TF 74. Each cell receives equal contrast weight despite unequal sample sizes.

For A2/db2 total log energy, M = 1.1299, G = 0.2560 and I = 0.5681. For entropy, M = −0.1874, G = −0.1762 and I = 0.0507 bits. Positive energy M represents higher geometric-mean detail energy for Teflon; negative entropy M represents lower mean entropy. The interaction indicates that marginal contrasts alone do not describe the complete four-cell structure. Tables `primary_associations.csv` and `between_cell_shares.csv` and the `material_electrode_interactions` figure provide the numerical and graphical evidence. Full simple effects remain in `factorial/factorial_contrasts.csv`.

The orthogonal decomposition allocates 89.72% of log-energy between-cell mean variation to material, 4.61% to electrode and 5.67% to interaction. Entropy shares are 52.58%, 46.46% and 0.96%. These percentages sum over variation among four equally weighted cell means; they are not proportions of total waveform variance explained and are not causal variance components.

The permissible claim is that material and electrode configurations have distinct observed wavelet associations in this cohort. Unknown specimen/session dependence and acquisition differences prevent a claim that intrinsic or causal material effects have been isolated.

## RQ2. Is the material-associated marginal contrast statistically larger for total energy or entropy?

The direct quantity D = |M| − |G| compares magnitudes on a common descriptor scale. The matched cell-stratified 10,000-draw bootstrap gives a descriptive interval, but the absolute value is nonsmooth near zero. Dominance therefore requires both linear diagonal intervals to exclude zero in the same direction. The primary family contains M−G = TF−NP and M+G = TP−NF for db2 total log energy and entropy, with Bonferroni family-wise alpha 0.05.

For total log energy, the diagonals are 0.8738 [0.7296, 1.0180] and 1.3859 [1.2852, 1.4866]. Both are positive, establishing larger material contrast magnitude under this primary test. D = 0.8738 has descriptive bootstrap interval [0.7669, 0.9845]. Energy ratios were not subtracted to reach this conclusion.

For entropy, the diagonals are −0.0113 [−0.0934, 0.0709] and −0.3636 [−0.4283, −0.2990] bits. The first interval crosses zero, so dominance is not established. D = 0.0113 bits has descriptive interval [−0.0511, 0.0743]. This is an inconclusive dominance result, not proof of equal material and electrode effects.

The exact intervals appear in `tables/primary_diagonals.csv`, with the descriptive D values in `tables/primary_associations.csv` and the `relative_contrast_forest_plots` figure. Independence assumptions remain at the waveform-group level. A universal statement that material dominates geometry for every descriptor is unsupported.

## RQ3. Are the findings consistent across bases and preprocessing regimes?

Sensitivity analysis checks whether the associations survive reasonable representation changes without selecting a favorable CNN basis. A0 preserves native-grid descriptors, A1 preserves the earlier polyphase/middle-5,000 sensitivity preparation, and A2 uses the exact CNN-aligned FIR, physical window and baseline subtraction. All comparisons use the same 271 recording identities. Saved A0/A1 values were reproduced from the original sources for those identities; the earlier 338-waveform estimates were not pooled into the new inference.

Total-energy dominance is established for db1–db4 in all three regimes under the declared primary, secondary or exploratory families. Entropy dominance is established for db1 in the secondary/exploratory families, but not db2, db3 or db4. Contrast magnitudes change across preprocessing regimes, so stable signs or dominance should not be mistaken for identical effects. The `preprocessing_sensitivity` and `wavelet_sensitivity` tables, `paired_sensitivity.csv`, and `wavelet_sensitivity_forest_plots` figure retain these differences.

One identity matrix supplies every matched bootstrap draw across the corresponding regimes and wavelets. These analyses are correlated transformations of the same waveforms, not independent replications. The supported claim is stability of the observed energy association across the investigated choices. There were no controlled CNN comparisons across bases, depths or representations; db2, five levels and DWT-CWT cannot be declared optimal.

## RQ4. Are material-associated differences distributed across detail levels?

This question separates the distribution of coefficient energy from the strength of a material-associated contrast. True D1–D5 energies use `coeffs[-j]`. Absolute-energy inference uses log10 values; relative-energy inference uses proportion differences with the declared multiplicity control. The five relative components remain compositional and are not treated as independent features or independent scientific observations.

D2 has the largest pooled mean energy for all four bases. The largest absolute material log-energy contrast occurs at D1 for db1/db4 and at D2 for db2/db3. Thus, energy concentration and contrast magnitude need not peak at the same level. Exact results for every level, simple effect and basis are retained in `wavelet_sensitivity_contrasts.csv`, `detail_level_absolute_energy.csv`, `detail_level_relative_energy.csv` and `energy_contrast_level_comparison.csv`. The `detail_level_energy_distributions` and `material_electrode_detail_heatmaps` figures summarize distributions and signed contrasts.

db2 has four filter taps, support length three and two vanishing moments. Its compact support provides a reasonable fixed basis for local transient analysis, consistent with Daubechies theory and PD wavelet applications. The basis sensitivity results do not select a wavelet or identify a best CNN input. Squared coefficient energy is expressed in squared voltage units, not calibrated discharge energy in joules. Symmetric extension affects finite-record coefficients, and a true DWT level is not automatically a calibrated original RF band.

## RQ5. Are material labels more predictively separable than electrode labels using conventional descriptors?

The predictive comparison asks a different question from contrast magnitude. Exactly 200 successful logistic fits evaluated db1–db4, five predefined feature configurations and two targets in the original five development folds. Each pipeline fitted its scaler on training records only. Settings were fixed at L2 logistic regression C=1, lbfgs, 2,000 maximum iterations, an intercept, no class weights and threshold 0.5. D5 was the omitted relative component for every waveform and wavelet. Entropy is derived from the same energy composition.

For db2 F5, pooled material balanced accuracy was 95.82%, compared with 90.86% for electrode classification. The material-minus-electrode difference was 4.97 percentage points, with matched cell-stratified saved-OOF interval [0.88, 9.05]. Material accuracy was 95.94%, ROC-AUC 0.9963 and Brier score 0.0245, with six Nomex and five Teflon errors. These are development predictions, not new holdout results.

The result depends on feature configuration. For db2, F1, F3 and F4 differences were 20.82 [16.68, 24.79], 23.17 [18.01, 28.26] and 13.15 [7.53, 18.70] percentage points. Entropy-only F2 had a difference of 4.41 [−2.95, 12.03], which is inconclusive. All 40 configurations, 200 fold records and 10,840 OOF prediction rows are retained. The `predictive_target_comparison` table and `material_electrode_predictive_comparison` figure summarize target differences; `wavelet_feature_performance_heatmap` and `descriptor_classifier_confusion_matrices` give complementary views.

Intervals are conditional on fixed OOF predictions and do not capture uncertainty from repeating training. The targets differ, so no standard model-comparison McNemar test is used to declare material superiority. The supported statement concerns the fixed configurations and cohort; it is not a universal ranking of material and geometry recognition.

## RQ6. Does the completed CNN framework provide additional predictive value over the descriptor baseline?

The fixed comparison baseline is db2 F5 material logistic regression, selected in the frozen post-CNN protocol rather than from favorable new results. Its predictions and all five existing CNN waveform OOF predictions have exactly matched recording identities and validation folds. CNN-minus-baseline balanced-accuracy differences were:

- Small CNN: −30.05 percentage points [−34.65, −25.42].
- Frozen MobileNet: −2.52 [−6.50, 1.43].
- Fine-tuned MobileNet: −2.88 [−6.60, 0.95].
- VGG16: +3.43 [0.85, 6.23].
- ResNet50: +3.85 [1.50, 6.52].

The `descriptor_cnn_comparison` table and figure report all comparisons, including the conventional baseline's advantage over the Small CNN and its higher point estimates than both MobileNet variants. VGG16 and ResNet50 show positive conditional increments, but the comparison is exploratory: CNN results were available when this protocol was defined, and validation guided CNN stopping and checkpoint selection. These descriptive intervals are unadjusted; no additional pairwise hypothesis tests were introduced. They do not establish a prospectively specified benchmark win or universal CNN superiority.

## RQ7. Does fixed multiscale probability aggregation improve recognition over individual details?

This analysis joins the five existing detail probabilities and their predefined arithmetic mean for the same 271 development waveforms. It evaluates the original 0.5 threshold and never selects or substitutes a subset of detail levels.

For all four transfer configurations, aggregation had higher balanced accuracy than every individual detail. Small CNN was an exception: D2 balanced accuracy was 70.72%, exceeding its aggregate balanced accuracy of 65.77% by 4.94 percentage points; its D2 ordinary accuracy was also higher. The `single_detail_aggregation` table and `single_detail_vs_aggregation` figure retain this exception. These patterns support complementary multiscale prediction for the transfer configurations but do not establish that averaging is always optimal.

`integrated_waveform_analysis.csv` links every wavelet descriptor to the saved detail probabilities, mean probability, correctness and confidence. `statistical_cnn_relationships` illustrates recording-level associations using VGG16 without attributing learned features to energy. There are only five related detail levels; cross-level relationships are descriptive and cannot support large-independent-sample inference. Predictive and energy associations can share material/acquisition structure without identifying a CNN decision mechanism.

## RQ8. Which technical and acquisition limitations prevent stronger physical or external claims?

All 338 common-grid waveform hashes match the completed CNN preparation. The exact 81-tap Kaiser FIR has a 625 MHz cutoff under its `firwin` half-amplitude definition. Measured magnitude is −6.0205 dB at cutoff, approximately −90.04 dB at 750 MHz and −102.64 dB at 1 GHz. The linear-phase delay is 40 source samples, or 16 ns at 2.5 GS/s; `resample_poly` centers the filter, so this is not an uncompensated shift of the prepared waveform. These are measured response values, not invented ripple or stopband specifications. Phase near stopband zeros is not a useful physical delay interpretation. Exact response and coefficients accompany `fir_frequency_response`.

All development waveforms have the expected 4,375 A2 samples and 625 baseline samples, with real FIR context where required. All largest native excursions fall within the fixed window. Baseline-centered native squared-amplitude time-integral retention ranges from 0.0198 to 0.9894, with median 0.6985. The same median offset and native dt are used in numerator and denominator; filtered and unfiltered energies are not mixed into a retention ratio. One waveform met the predefined boundary-peak flag and 82 met the baseline-RMS flag. These are diagnostics, not exclusions or proof of a specific physical contamination mechanism. The baseline interval is not established to be discharge-free.

For all development db2 detail scalograms, effective sequence intervals and pre-normalization extrema agree with the saved generation metadata. Morlet scales 2–127 describe the decimated detail sequences, with dt increasing by 2 to the power of the detail level. Finite sequence length and wavelet support limit edge interpretation, especially at large scales. These frequencies are not calibrated original RF bands. Per-image normalization removes absolute multiplicative magnitude but can retain relative patterns and acquisition shortcuts.

The original development-only acquisition, baseline and rendering-bound diagnostics reproduce balanced accuracies of 100%, 91.21% and 91.67%. The acquisition features are native sampling interval and source start time; the baseline features are removed median and the original centered baseline RMS; the rendering feature is the single direct-CWT magnitude maximum before normalization, not a D1–D5 classifier output. Source start-time ranges do not overlap between materials, including within flat and pointed strata. Regression adjustment would rely on unsupported extrapolation, so none is claimed.

`acquisition_metadata.csv`, `window_diagnostics.csv`, `acquisition_common_support.csv` and `cnn_acquisition_subgroup_metrics.csv` report the exact diagnostics and fixed CNN results within flat, pointed and native-0.8 ns subsets. Flat-electrode comparisons control geometry and nominal interval but not every acquisition condition. The native-0.8 ns subset excludes NP and consequently has incomplete factorial support. Content hashes identify distinct signals, not verified independent specimens or sessions.

The supported engineering claim is implementation consistency with persistent acquisition limitations. The evidence does not establish causal material effects, independent specimen generalization, removal of confounding, calibrated discharge energy, or an optimal wavelet/CNN design.

## Integrated interpretation

The wavelet-domain and predictive findings form a coherent but conditional account. Total detail energy carries a substantial material-associated contrast; entropy reflects more comparable material and electrode associations under db2. Transparent magnitude/composition descriptors already discriminate the material labels strongly. Some existing CNN configurations add predictive discrimination, while others do not outperform that baseline. Averaging views helps the four transfer configurations but has a documented exception in Small CNN.

The methodological literature supports the tools and cautions, rather than the physical conclusions: unequal-variance and simultaneous inference, compositional energy/entropy summaries, compact-support wavelets, dependent-data validation, model-selection bias and shortcut risks. The verified method-to-reference mapping is in `LITERATURE_BASIS.md`. These references do not turn cohort associations into causal effects. Independently acquired specimens and sessions, common acquisition support, and a new external evaluation are needed before stronger physical or deployment claims.

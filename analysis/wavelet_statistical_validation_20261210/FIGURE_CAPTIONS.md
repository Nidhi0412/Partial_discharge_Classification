# Figure captions

Figure 1. representative_waveform_comparison. One development waveform per cell selected by recording-ID order. A0 native samples, A1 polyphase/middle-5000 window and A2 fixed physical window/median preparation are paired views; no independent-cohort interpretation.

Figure 2. material_electrode_interactions. A2 db2 equally weighted cell means. Error bars are pointwise cell-mean 95% t intervals. They do not replace the simultaneous diagonal dominance test.

Figure 3. relative_contrast_forest_plots. Observed difference in marginal association magnitudes under A2. Intervals are descriptive matched cell-stratified bootstrap intervals; the nonregular absolute-value statistic is not the primary significance criterion.

Figure 4. material_electrode_effect_heatmaps. Signed equally weighted material, electrode and interaction contrasts. Each panel uses its own symmetric color scale; cell values retain descriptor units.

Figure 5. wavelet_sensitivity_forest_plots. Material-associated contrasts with pointwise Welch 95% intervals for matched development identities under three preprocessing regimes. They are correlated analyses, not independent replications.

Figure 6. detail_level_energy_distributions. A2 db2 detail energy distributions over 271 development waveforms; boxes show median and quartiles, whiskers use 1.5 IQR, outliers remain in all numerical analyses. Relative proportions sum to one.

Figure 7. material_electrode_detail_heatmaps. True detail log-energy contrasts across db1-db4. Numerals show signed contrast estimates; multiplicity-controlled inference is provided separately.

Figure 8. wavelet_feature_performance_heatmap. Pooled development OOF balanced accuracy for every predefined wavelet/feature configuration and both targets. Values do not select a new primary basis or feature set.

Figure 9. descriptor_classifier_confusion_matrices. Fixed db2 F5 logistic OOF confusion counts for material and electrode targets. Full 40-configuration confusion counts remain in the pooled metric table.

Figure 10. material_electrode_predictive_comparison. Matched cell-stratified bootstrap intervals for differences in balanced accuracy between two distinct prediction targets. Conditional on saved OOF predictions; no cross-target McNemar test.

Figure 11. descriptor_cnn_comparison. Exploratory post-CNN comparison against fixed db2 F5 material logistic regression. Matched bootstrap difference intervals are descriptive; CNN checkpoints were selected using development validation.

Figure 12. fir_frequency_response. Measured response of the exact 81-tap Kaiser FIR at source rate 2.5 GS/s. The 625 MHz firwin cutoff is a half-amplitude point, not a flat-passband edge. Linear delay is 40 source samples; resample_poly centers the filter.

Figure 13. statistical_cnn_relationships. Recording-level descriptors and existing VGG16 development OOF probabilities. Descriptive associations mix material/acquisition differences and are not explanations of learned CNN features.

Figure 14. single_detail_vs_aggregation. Each true detail prediction versus the fixed all-five arithmetic mean. The mean is a separate endpoint, not a sixth input scale; no detail subset is selected.
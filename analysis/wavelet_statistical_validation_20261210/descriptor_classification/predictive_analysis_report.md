# Predictive analysis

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


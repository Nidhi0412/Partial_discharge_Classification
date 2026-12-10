# Claim and evidence matrix

| RQ | Method | Permissible_claim | Unsupported_claim | Table | Figure |
| --- | --- | --- | --- | --- | --- |
| RQ1 | Primary associations | Different cohort-associated energy/entropy contrasts | Causal material effects | tables/primary_associations.csv | material_electrode_interactions |
| RQ2 | Primary diagonal inference | Material dominance established for total log energy; not established for db2 entropy | Universal material dominance | tables/primary_diagonals.csv | relative_contrast_forest_plots |
| RQ3 | Paired regime/basis sensitivity | Energy dominance stable across investigated regimes/bases; entropy basis dependent | Optimal db2 CNN design | tables/wavelet_sensitivity.csv | wavelet_sensitivity_forest_plots |
| RQ4 | True detail contrasts | Energy concentration and material contrast need not peak at the same level | Highest-energy detail is optimal CNN input | tables/wavelet_sensitivity.csv | material_electrode_detail_heatmaps |
| RQ5 | Fixed logistic OOF comparison | db2 F5 material BA exceeds electrode BA by 4.97 pp, conditional interval [0.88,9.05] | All feature sets prove material superiority | tables/predictive_target_comparison.csv | material_electrode_predictive_comparison |
| RQ6 | Post-CNN matched comparison | VGG16/ResNet50 show positive conditional increments; other CNNs do not universally exceed descriptors | Prospective benchmark or universal CNN advantage | tables/descriptor_cnn_comparison.csv | descriptor_cnn_comparison |
| RQ7 | Fixed mean versus each detail | Mean exceeds each detail for four transfer configurations; Small CNN D2 is an exception | Aggregation is always optimal | tables/single_detail_aggregation.csv | single_detail_vs_aggregation |
| RQ8 | Processing and support diagnostics | Exact implementation verified; acquisition confounding persists | Independent specimen generalization or removal of confounding | tables/acquisition_metadata.csv | fir_frequency_response |
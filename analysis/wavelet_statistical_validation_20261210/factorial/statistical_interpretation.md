# Factorial interpretation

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


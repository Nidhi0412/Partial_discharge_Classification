# Limitations

The protocol was defined after the CNN results were available. New analyses use 271 frozen development waveforms; prior whole-cohort statistics and completed holdout results were already examined. The new classifiers were not scored on holdout.

Content-derived recording/group IDs do not establish independent specimens or sessions. Missing specimen/session/voltage metadata were not invented. Native interval and source start time are associated with material. Start-time support is disjoint, preventing identified adjustment without extrapolation. Flat-electrode comparisons align geometry and nominal interval only.

Welch inference and the cell-stratified bootstrap assume independent effective waveform groups within cells. Bootstrap classifier intervals condition on saved OOF predictions and exclude repeated-training uncertainty. CNN validation selected stopping/checkpoints, so its OOF estimates are not untouched nested CV. All CNN comparisons in this study are exploratory.

Absolute-value contrast bootstrap intervals are descriptive near nonsmooth points; dominance requires the declared simultaneous diagonal intervals. Secondary families are separate. Inconclusive entropy and predictor results are retained rather than interpreted as equivalence.

Relative energies are compositional and entropy derives from the same proportions. Coefficient energy is not joules. Symmetric boundaries and decimated coefficient sequences limit physical interpretation. Morlet scale frequencies are not original RF band centers. Image normalization does not eliminate acquisition shortcuts.

Fixed window and baseline diagnostics did not change membership or processing. Baseline-RMS/boundary flags are not exclusion criteria, and the baseline is not proven discharge-free. No wavelet, depth, subset, threshold or classifier was optimized. Descriptive associations do not attribute learned CNN decisions to physical energy. External independent-acquisition validation is required.

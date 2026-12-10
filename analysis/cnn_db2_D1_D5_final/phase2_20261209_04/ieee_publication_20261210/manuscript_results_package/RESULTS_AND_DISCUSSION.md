# CNN classification of insulation materials from UHF partial discharge scalograms

## Results and discussion

### Dataset and evaluation coverage

Screening 400 CH1 source files excluded 54 duplicate traces and eight invalid traces, retaining 338 distinct eligible waveform parents. Each parent contributed five db2 detail scalograms (D1-D5), producing 1,690 related images. The development set contained 271 waveforms and 1,355 images; the locked holdout contained 67 waveforms and 335 images. The holdout comprised 29 Nomex and 38 Teflon waveforms. The prediction target was insulation material, rather than electrode geometry or discharge mechanism.

Five configurations were evaluated with identical grouped development folds: Small CNN, frozen and fine-tuned MobileNetV3-Small, VGG16, and ResNet50. A separate development-only final fitting split retained 216 waveforms for optimization and 55 for validation. All final fitting stages completed before five final checkpoints were frozen and evaluated on the holdout. The decision threshold was 0.5. Waveform decisions used the arithmetic mean of exactly five D1-D5 probabilities. All figures and tables use these saved predictions; the reporting procedure did not repeat inference or fitting.

### Development performance

Pooled out-of-fold image accuracies were 62.51%, 69.08%, 73.06%, 89.82%, and 90.63% for Small CNN, frozen MobileNet, fine-tuned MobileNet, VGG16, and ResNet50, respectively. Their waveform accuracies were 70.11%, 92.99%, 92.25%, 99.26%, and 99.63%. ResNet50 misclassified one development waveform, while VGG16 misclassified two. Both achieved waveform ROC-AUC of approximately 0.9999. Image ROC-AUC values were lower, at 0.9647 for VGG16 and 0.9697 for ResNet50.

Fine-tuning MobileNet increased image accuracy by 3.99 percentage points, but its waveform accuracy point estimate decreased by 0.74 percentage points. Thus, a change that improves individual view decisions need not improve decisions after aggregation. These development results reflect validation-guided stopping and checkpoint selection. The five training subsets overlap; fold standard deviations are descriptive variation across the fixed partition, rather than uncertainty from five independent repetitions.

### Locked holdout performance

Holdout image accuracies were 69.55%, 73.13%, 80.90%, 87.46%, and 87.16% in the same model order. Corresponding balanced accuracies were 69.73%, 73.38%, 80.79%, 87.48%, and 87.21%. VGG16 had the highest image accuracy point estimate, with ResNet50 close behind. Their image ROC-AUC values were 0.9523 and 0.9492. These differences describe the fixed configurations and do not establish a universally superior architecture.

At waveform level, frozen MobileNet, fine-tuned MobileNet, and ResNet50 each classified all 67 holdout waveforms correctly. VGG16 classified 65/67 correctly (97.01%), with one Nomex and one Teflon error. Small CNN classified 53/67 correctly (79.10%). The latter model classified all 38 Teflon waveforms correctly but only 15/29 Nomex waveforms, yielding Nomex recall of 51.72% and balanced accuracy of 75.86%. Overall accuracy alone would obscure this asymmetry.

Averaging probabilities across the predefined detail views improved accuracy for every configuration. The increase is consistent with complementary errors across views, although it does not identify the physical signal features responsible. Perfect waveform decisions coexisted with image errors: frozen MobileNet, fine-tuned MobileNet, and ResNet50 made 90, 64, and 43 image errors, respectively. Both reporting levels are therefore necessary. Five correlated scalograms must not be described as five independent recordings.

### Uncertainty and paired comparisons

Accuracy, balanced accuracy, and ROC-AUC intervals used 5,000 matched unstratified waveform-group bootstrap draws with seed 42. Image observations remained together within their source waveform. Intervals and paired accuracy/AUC differences are provided for both development and holdout, at both image and waveform levels.

For a 67/67 result, an empirical bootstrap accuracy interval collapses to 100%-100%: resampling observed correct decisions cannot create an unobserved error. An additional Wilson binomial reference interval is approximately 94.58%-100%, conditional on independent Bernoulli captures. This reference does not establish specimen or acquisition-session independence and should accompany, rather than be confused with, the empirical bootstrap interval.

Exact waveform-level McNemar tests used Holm adjustment across the ten holdout model pairs. Small CNN differed from frozen MobileNet, fine-tuned MobileNet, and ResNet50 (adjusted p = 0.00122 each), and from VGG16 (adjusted p = 0.01282). The remaining adjusted p-values were 1.0. The limited discordances among transfer configurations do not establish their equivalence. Bootstrap difference intervals are descriptive and unadjusted; they should not be used as an additional multiplicity-controlled significance test.

### Calibration and detail-specific performance

Perfect waveform decisions did not imply calibrated probabilities. Holdout waveform ECE was 0.3356 for frozen MobileNet and 0.2920 for fine-tuned MobileNet, compared with 0.1466 for VGG16 and 0.1651 for ResNet50. Their waveform Brier scores were 0.1184, 0.0923, 0.0362, and 0.0394, respectively. MobileNet probabilities were often less confident despite correct aggregate decisions. ROC-AUC measures ranking, whereas ECE and Brier score assess different aspects of probability quality.

Reliability diagrams use the specified ten equal-width predicted-class-confidence bins on [0.5, 1]; empty bins are omitted. Bin estimates are based on only 67 holdout waveforms and are unstable when sparsely occupied. No probability calibration or threshold tuning was performed using the holdout.

The detail-level tables and figures report all five predefined inputs. Their accuracies should be interpreted as view-specific image performance, without selecting a preferred view after evaluating the holdout. Material/electrode tables further describe source-configuration performance. Each such subgroup is single-class, so subgroup ROC-AUC and average precision are undefined rather than evidence of perfect discrimination.

### Scope and limitations

Content hashes and grouped membership checks exclude the audited exact overlaps across training, validation, and holdout boundaries. They do not establish independence at the specimen or session level, because verified specimen/session identifiers were unavailable. Recording and group identities are content-derived identifiers.

Acquisition-only development diagnostics achieved 100% balanced accuracy; baseline-only and rendering-bound-only diagnostics achieved 91.21% and 91.67%. The material labels therefore remain associated with acquisition characteristics that may contribute to prediction. Common sampling and baseline subtraction do not establish removal of these associations. Internal holdout performance cannot be attributed exclusively to material-specific discharge physics.

The natural class imbalance, per-image normalization, and Jet mapping were retained in the predefined pipeline. Detail coordinates refer to decimated wavelet coefficient sequences, rather than directly calibrated original RF bands. Training image perturbations do not represent additional independent laboratory waveforms. Evaluation on independently acquired specimens and sessions is required to establish external validity and suitability for deployment.

The results support material discrimination within the recorded cohort and acquisition conditions. The strongest aggregate decisions must be reported alongside image performance, class-specific errors, calibration, uncertainty, and acquisition limitations.

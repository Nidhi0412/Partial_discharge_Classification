# CNN training methodology draft

Code-verified draft dated 9 December 2026. Separate from the manuscript and running training code.

## Scope and publication status

This is a separate methodology draft for the corrected waveform-grouped DWT–CWT–CNN study. It describes the implemented dataset preparation, frozen training protocol and safeguards, with code/evidence references. It does not modify the manuscript or the running experiment.

Dataset preparation and verification are complete. At this draft snapshot, Small CNN and both MobileNet configurations have completed development cross-validation, VGG16 is running, and ResNet50, final fits and holdout scoring remain pending. Completed preparation is described in past tense; the frozen training/evaluation protocol is described in present or future tense. Do not convert pending stages or planned reporting into completed-method claims until their completion records exist.

## 1. Study objective and experimental unit

The study evaluates binary discrimination between Nomex and Teflon insulation using CH1 UHF partial-discharge waveform-derived scalograms. Nomex-pointed and Nomex-flat share label 0; Teflon-pointed and Teflon-flat share label 1. Electrode geometry is retained for grouping/diagnostics and subgroup reporting, rather than defining a four-class CNN target. The labels do not establish a corona, surface or internal-discharge mechanism.

The source waveform is the grouping unit. Each retained waveform contributes five correlated image views. Consequently, 1,690 images do not represent 1,690 independent laboratory observations. The 338 retained content-distinct CH1 waveforms are also not verified independent specimens or acquisition sessions, because those identifiers are unavailable. [S1, S4]

## 2. Source inventory, exclusions and image provenance

A fixed inventory of 400 original CSV files was audited. The original CSV bytes, parsed CH1 numerical contents, sampling interval and source material–electrode assignment were checked. Fifty-four duplicate CH1 traces and eight invalid traces were excluded, retaining 338 eligible parents. The eight invalid files failed the finite TIME/CH1 sample requirement. No eligible trace was removed to balance classes; no synthetic waveform or duplicated image was introduced to enlarge the cohort.

Recording identifiers are explicitly computed CH1 content hashes, rather than invented acquisition IDs. The effective group identifier is the common-grid waveform-content hash. The source CSV path/file hash, parsed CH1 hash, common-grid hash, true detail level, preprocessing hash, PNG hash, decoded-pixel hash and partition/fold assignment are linked for every selected image. Labels are retained from the audited source inventory/folder mapping; the code does not independently verify physical specimen identity. [S1, S3, E1]

**Table 1. Source exclusions and final image counts**

| Configuration | Original CSVs | Duplicate CH1 traces | Invalid traces | Eligible waveforms | Selected images |
| --- | --- | --- | --- | --- | --- |
| Nomex-pointed | 100 | 53 | 0 | 47 | 235 |
| Nomex-flat | 100 | 0 | 0 | 100 | 500 |
| Teflon-pointed | 100 | 0 | 1 | 99 | 495 |
| Teflon-flat | 100 | 1 | 7 | 92 | 460 |
| Total | 400 | 54 | 8 | 338 | 1690 |

Each eligible waveform contributes one image for each true detail level D1–D5. Source: raw_waveform_inventory.csv and image_provenance_manifest.csv.

## 3. Label-independent waveform preprocessing

Only CH1 is used. Nomex-pointed source traces have a 0.4 ns sampling interval; the other configurations have approximately 0.8 ns intervals. A common, half-open physical analysis window [−1.5, +2.0) microseconds is sampled at 1.25 GS/s, yielding 4,375 samples at 0.8 ns spacing. Uniform increasing source timestamps, complete-window coverage and exact phase-aligned commensurability are required. Unsupported grids are rejected; the implementation does not silently interpolate them.

For a source/target sampling-rate ratio of two, an 81-tap Kaiser FIR with beta 8.6 is applied before decimation. The filter is designed with cutoff 0.5 relative to the source Nyquist. Real surrounding samples are required so that padding does not affect the selected analysis interval. Sources already at the target sampling rate use aligned sample selection without an additional resampling filter. After common-grid conversion, the median over [−1.0, −0.5) microseconds is subtracted as the baseline offset. No wavelet denoising is applied. These functions receive no class label and fit no parameters across recordings. [S2]

**Table 2. Frozen waveform and image preprocessing**

| Parameter | Implemented setting |
| --- | --- |
| Input channel | CH1 |
| Target sample rate / interval | 1.25 GS/s / 0.8 ns |
| Analysis interval | [−1.5, +2.0) microseconds; 4,375 samples |
| Baseline correction | Subtract within-record median over [−1.0, −0.5) microseconds |
| Downsampling | Ratio 2 only when needed; 81-tap Kaiser FIR, beta 8.6; real context required |
| Sources already at 1.25 GS/s | Aligned sample selection; identity filter |
| DWT / depth / extension | db2 / depth 5 / symmetric extension |
| Selected coefficients | True D1, D2, D3, D4 and D5 |
| CWT / scales | Real Morlet (morl); integer scales 2–127 inclusive |
| Coefficient representation | Absolute CWT magnitude, not squared energy |
| Normalization | Min–max normalization separately for each coefficient image |
| Rendering | Jet RGB, no axes/titles/legends/color bars; bilinear resize to 224×224 |
| CNN decoding | 224×224 RGB float32 / 255; nearest resize retained in loader |
| Wavelet denoising | Disabled |
| Selected images per parent | Five: one each from D1–D5 |

Image-generation resizing and CNN-loader resizing are distinct operations. The images are already 224×224 before loading. Sources: preprocessing_config.json; S2–S4.

## 4. True detail coefficients and scalogram construction

Five-level db2 decomposition yields [A5, D5, D4, D3, D2, D1]. The implementation retrieves true detail level j using coeffs[−j], avoiding historical positional dc-label ambiguity. A real Morlet CWT is applied separately to each decimated detail sequence. The effective coefficient sampling interval is 0.8 ns × 2^j. The absolute coefficient magnitude is min–max scaled within that image, mapped through Jet and resized to RGB 224×224. Constant-valued arrays map to zero normalized values. Thus, the rule is identical for every material–electrode configuration and uses no holdout-fitted normalization statistics.

The CWT scale rows describe the decimated DWT coefficient sequence. They should not be interpreted as directly calibrated RF band-center labels for the original UHF waveform. Per-image normalization also removes absolute inter-record magnitude scaling; the CNN receives normalized image appearance. The final training manifest selects Representation B only. Extra direct-CWT recovery images and the shared A-view memberships are diagnostic recovery outputs, not additional CNN training observations. [S3, E1]

## 5. Frozen development and holdout allocation

A nominal 80/20 split at the effective waveform-group level yields 271 development parents and 67 locked-holdout parents. The grouping algorithm is a deterministic greedy procedure that approximately stratifies recording counts by material and electrode geometry; it is not an image-level random split or an exact stratification guarantee. All five derived images of a waveform remain in one partition within a fold.

Because the original computer’s full split manifest was unavailable, this local version reconstructs the historical assignments using the unchanged reference implementation, original seeds (42 for the development/holdout allocation and 43 for development folds) and exact hash-verified inventory row order. The saved configuration-wise and fold-wise counts match the historical audit, and repeating with the same ordered inventory reproduces the assignments. Reversing input order changed 87 parent assignments in a diagnostic, so inventory order is explicitly part of the recipe. Direct membership or PNG-byte equality against the unavailable original computer files cannot be certified. This reconstructed version is frozen for every model. [S1, S4, E2]

**Table 3. Development and locked-holdout composition**

| Configuration | Development waveforms | Development images | Holdout waveforms | Holdout images |
| --- | --- | --- | --- | --- |
| Nomex-pointed | 38 | 190 | 9 | 45 |
| Nomex-flat | 80 | 400 | 20 | 100 |
| Teflon-pointed | 79 | 395 | 20 | 100 |
| Teflon-flat | 74 | 370 | 18 | 90 |
| Total | 271 | 1355 | 67 | 335 |

Source: dataset_distribution.csv. Holdout integrity is checked during preparation; model scores are reserved for final evaluation.

**Table 4. Binary labels and natural class imbalance**

| Class | Label | All waveforms / images | Development waveforms / images | Holdout waveforms / images |
| --- | --- | --- | --- | --- |
| Nomex | 0 | 147 / 735 | 118 / 590 | 29 / 145 |
| Teflon | 1 | 191 / 955 | 153 / 765 | 38 / 190 |
| Total | — | 338 / 1,690 | 271 / 1,355 | 67 / 335 |

The primary experiment uses unweighted binary cross-entropy. There is no oversampling, undersampling, synthetic balancing or validation/holdout rebalancing.

## 6. Five-fold development cross-validation

The 271 development parents are assigned to five frozen validation folds. For each model, each parent contributes validation predictions exactly once and training inputs in the other four folds. Every model uses the same waveform and image membership. Fold-local models start from the appropriate fresh random or ImageNet initialization; no November PD-trained checkpoint is reused. The fine-tuned MobileNet branch starts from its matching newly trained frozen MobileNet fold checkpoint, and corrected ResNet50 fine-tuning starts from its matching newly trained ResNet head checkpoint.

Five primary configurations yield 25 model–fold evaluations. Sharing the new frozen MobileNet stages with its fine-tuned branch and adding the five ResNet head stages results in 30 actual CV stage fits. The expanded trainer split contains 8,450 rows because each of 1,690 image identities has a membership row in each fold; there are still only 1,690 unique selected images. The seed supplied to each CV fold is 42 plus the fold number, giving 43–47. [S4, S5, S8]

**Table 5. Frozen fold-wise training and validation sizes**

| Fold | Training waveforms | Validation waveforms | Training images | Validation images |
| --- | --- | --- | --- | --- |
| 1 | 217 | 54 | 1085 | 270 |
| 2 | 217 | 54 | 1085 | 270 |
| 3 | 217 | 54 | 1085 | 270 |
| 4 | 216 | 55 | 1080 | 275 |
| 5 | 217 | 54 | 1085 | 270 |

The 67 holdout parents / 335 images are excluded from every development training and validation fold.

## 7. CNN architectures, initialization and input profiles

The existing five configurations are retained: a Small CNN trained from scratch, frozen MobileNetV3-Small, fine-tuned MobileNetV3-Small, fine-tuned VGG16 and corrected fine-tuned ResNet50. All output a single sigmoid probability for Teflon. The application models replace their ImageNet classifier with global average pooling, dropout and a one-unit sigmoid head. The Small CNN uses three 3×3 ReLU convolution blocks with 16, 32 and 64 filters and max pooling, followed by global average pooling, dropout and a sigmoid output.

Official no-top ImageNet files are hash verified. MobileNetV3 disables its built-in preprocessing and applies an in-model rescaling from [0,1] to [−1,1]. VGG16 preserves the executed historical [0,1] profile; it does not apply the standard VGG mean-subtraction transform in this experiment. Corrected ResNet50 applies the official application preprocessing after augmentation: unit-scale RGB is returned to [0,255], converted to BGR and mean-centered. These profiles are documented rather than replaced with a single common transform. [S5, S8, E3]

Fine-tuned VGG16 enables layers from block5_conv1 onward. Fine-tuned MobileNet uses the executed late-layer selector value 20; its weighted trainable backbone layers are expanded_conv_10_expand, expanded_conv_10_depthwise, the two expanded_conv_10 squeeze-excite convolutions, expanded_conv_10_project and conv_1. Corrected ResNet uses selector value 33 in the existing loaded-backbone routine; its nine weighted trainable convolutions are recorded in the trainable-layer manifest. Batch-normalization layers remain frozen in the MobileNet and ResNet fine-tuning stages. A selector value is not a count of trainable convolution layers; the actual lists and parameter counts are the authoritative record.

**Table 6. Model-specific initialization and input transformations**

| Configuration | Fresh initialization / warm-start dependency | CNN input transformation |
| --- | --- | --- |
| Small CNN | Fresh random weights per fold/final fit | RGB / 255 |
| Frozen MobileNetV3-Small | Fresh ImageNet backbone and new task head | RGB / 255, then in-model 2x−1 |
| Fine-tuned MobileNetV3-Small | New matching frozen-stage checkpoint | Same as frozen MobileNet |
| Fine-tuned VGG16 | Fresh ImageNet backbone and new task head | Historical RGB / 255 profile |
| Corrected ResNet50 | Fresh ImageNet head stage, then new matching head checkpoint | RGB / 255, augmentation, then official ResNet50 preprocessing |

No old PD-trained checkpoints initialize this corrected experiment. Preflight weights are also excluded from primary training.

**Table 7. Frozen model-specific optimization settings**

| Model / stage | Batch | Initial LR | Maximum epochs | Early-stop patience | Dropout | Effective L2 |
| --- | --- | --- | --- | --- | --- | --- |
| Small CNN | 16 | 0.001 | 50 | 10 | 0.3 | 0.0001 |
| MobileNet frozen head | 8 | 0.001 | 30 | 6 | 0.2 | 0.0001 |
| MobileNet fine-tuning | 8 | 3e-05 | 20 | 6 | 0.2 | 0.0001 |
| VGG16 fine-tuning | 2 | 1e-05 | 50 | 10 | 0.5 | 0 |
| ResNet50 frozen head | 2 | 0.001 | 25 | 8 | 0.3 | 0.0001 |
| ResNet50 corrected fine-tuning | 2 | 1e-05 | 35 | 8 | 0.3 | 0.0001 |

All use Adam and unweighted binary cross-entropy. Fine-tuning epochs are additional to the matching head stage. VGG16 stores l2=0.01 in its historical configuration, but the implementation does not apply it; effective L2 is zero. Small CNN regularizes convolution/output kernels; MobileNet/ResNet regularize the output kernel at 0.0001.

**Table 8. Verified parameter counts at each training stage**

| Model / stage | Total parameters | Trainable parameters | Non-trainable parameters |
| --- | --- | --- | --- |
| Small CNN | 23649 | 23649 | 0 |
| MobileNet frozen head | 939697 | 577 | 939120 |
| MobileNet fine-tuning | 939697 | 347473 | 592224 |
| VGG16 fine-tuning | 14715201 | 7079937 | 7635264 |
| ResNet50 frozen head | 23589761 | 2049 | 23587712 |
| ResNet50 corrected fine-tuning | 23589761 | 14430721 | 9159040 |

Source: constructed fresh models in preflight, matched to saved November architecture/trainability records. Nested-model top-level layer counts are not presented as backbone depth.

## 8. Training-only image augmentation

The retained scalogram-image augmentation pipeline operates online, after frozen partition assignment and only on training members. Operations are composed in the order horizontal shift, row-band masking, column-band masking and scaled Gaussian pixel perturbation. Every enabled operation is invoked for each training transform; the implementation does not introduce a separate Bernoulli probability that randomly disables an operation. Images are clipped to [0,1] after each operation.

Validation and holdout datasets use the original unaugmented PNGs. No rotations, flips, zooms, vertical shifts or stretching are enabled. The pixel perturbation is image-space noise and must not be described as added physical waveform AWGN or a calibrated SNR experiment. Five saved examples per class per stage are provenance previews, not a limit on online augmentation and not additional recordings. Recipes, seeds, parent/image identities and tensor hashes are retained; generation ledgers can include prefetched inputs and do not by themselves prove that every listed tensor was consumed by an optimizer step. [S6]

**Table 9. Exact composed training augmentation**

| Order | Operation | Implemented sampling / intensity |
| --- | --- | --- |
| 1 | Horizontal image shift | Integer displacement ±1…6 columns at width 224; maximum fraction 0.03; nearest-border filling; no wrap |
| 2 | Row-band mask | Random width 1…33 rows (maximum fraction 0.15), random valid position; RGB zero fill |
| 3 | Column-band mask | Random width 1…33 columns (maximum fraction 0.15), random valid position; RGB zero fill |
| 4 | Scaled pixel perturbation | Independent Gaussian draw with standard deviation 0.05, multiplied by absolute current RGB intensity; clip to [0,1] |

The 6-column and 33-pixel maxima follow floor(224×fraction). Vertical stretch fraction is zero. Source: scalogram_augmentation.py compose().

## 9. Optimization, checkpoint selection and interruption recovery

Each stage minimizes unweighted binary cross-entropy with Adam. The training pipeline shuffles training paths within the fixed membership and uses a deterministic dataset option, one data thread and one prefetched batch. The original class imbalance is retained. Validation data are unaugmented. The selected model is the checkpoint with the lowest observed validation loss, rather than the final epoch or the checkpoint with highest validation accuracy.

Early stopping increments its wait counter whenever validation loss does not strictly improve, with model-specific patience in Table 7. Learning-rate reduction uses a separate improvement criterion of 10^−4 and a plateau patience of max(1, floor(early-stop patience/2)). Reduction factors are 0.1 for Small CNN, MobileNet and VGG16 and 0.2 for ResNet, with a learning-rate floor of 10^−7. The LR and early-stop states are preserved across recovery.

After each completed epoch the model and optimizer state are written transactionally before publishing the recovery pointer. Histories, stopping counters, LR counters, best-checkpoint selection and effective membership are retained. A partial epoch is repeated after interruption. Resume rejects changed split/trainer/safety/augmentation source hashes; completed fold checkpoints and prediction artifacts are hash checked. Continuation is not claimed to be bit-identical in stochastic augmentation/shuffle order after a process restart. A development-only preflight verified real optimizer restoration and continuation; those weights are not reused for primary fitting. [S5, S7]

## 10. Leakage prevention and holdout protection

Before fitting, five folds × three partition boundaries (training–validation, training–holdout and validation–holdout) × eight identity/hash fields were tested, yielding 120 zero-overlap checks. The fields were source recording/content ID, original CSV file hash, parsed CH1 hash, common-grid hash, effective group ID, image ID, PNG file hash and decoded-pixel hash. Parent–child consistency, exactly five detail images per parent, one validation assignment per development parent and holdout exclusion were also verified.

At runtime, loading the split validates its integrity hash, partition/group membership and each referenced PNG hash. Fit membership checks prohibit crossing training/validation image IDs, paths, waveform IDs, group IDs and image hashes. The supervisor verifies frozen data/code hashes between stages and checks output identity counts before advancing. Source filenames, directories, acquisition timestamps, material names, electrode labels and voltage-setting metadata are not supplied as pixel features. Material labels are supplied only as training targets; IDs are used for membership and provenance. These controls detect the specified exact overlaps, not every possible acquisition dependence. [S4, S5, S8, E1]

**Table 10. Safeguards, implementation evidence and interpretation**

| Risk | Implemented safeguard | Evidence / limit |
| --- | --- | --- |
| Children of one waveform split across partitions | Group by common-grid parent identity; keep D1–D5 together | Frozen parent/image/split manifests; one validation fold per development parent |
| Duplicate raw or rendered content across boundaries | 120 checks over eight identity/hash fields | All zero in leakage_verification.json; exact-hash checks do not establish independent sessions |
| Changed data or split after preparation | Frozen split hash and per-image hash checks; supervisor checks evidence/source hashes | load_splits(); verify_plan() |
| Augmentation leaking into evaluation | Augmentation requires training membership; inference loader sets training=False | make_dataset(); make_transform() |
| Holdout-driven early stopping or checkpoint choice | Select using development validation loss only | train_one(); recovery_callback() |
| Final fit using holdout members | Final 216/55 parent allocation drawn exclusively from development; eight final-boundary checks | Frozen final_fit_membership.csv; no holdout overlap |
| Holdout-driven model/threshold revision | Predeclare all five final configurations and threshold 0.5; freeze final checkpoints before scoring | plan.json; one evaluation directory per final fit; no automatic holdout retry |
| Reuse of old task checkpoints | Fresh random/ImageNet initialization; warm starts restricted to matching new stage/fold | Model/split/purpose/completion/checkpoint hash validation |
| Cross-record fitted preprocessing | Fixed physical preprocessing and within-image normalization | No cohort-fitted preprocessing statistics or holdout-driven adjustment |
| Image metadata shortcuts | Render coefficient arrays directly without axes, titles, labels or color bars | image_from_values(); metadata remains in manifests, not pixel input |
| Concurrent fits / nonfinite data / resource failure | Project process lock, finite-value checks, per-batch resource guards | 1.5 GiB RAM and 5 GiB disk reserves; failed non-resource jobs stop |
| Confusing derived image count with independent observations | Waveform aggregation and planned waveform-group resampling | 338 waveform parents; independence across specimens/sessions unverified |

The full eight-key audit is performed during Phase 1 and the frozen final-membership preflight. Runtime loader/fit checks use their explicit identity subsets; they should not be described as re-parsing every raw waveform on every batch.

## 11. Final fit and locked-holdout evaluation protocol

After development CV, the existing final-fit procedure is retained: a fixed, group-aware 80/20 allocation within development, using seed 42+100=142. This yields 216 training parents/1,080 images and 55 validation parents/275 images. The assignment is exported before final fits and is identical across models and corresponding head/fine-tuning stages. All eight cross-boundary checks pass. Final checkpoint selection uses this internal development validation loss. This procedure retains a validation subset; it is not a refit on all 271 development parents.

Six fresh final-fit stages produce the five final configurations, because corrected ResNet includes its head stage and MobileNet fine-tuning reuses the new frozen MobileNet final head. The supervisor requires all CV/final stages to complete and freezes the five selected final checkpoint records before the first holdout evaluation. Each configuration is then scheduled for one primary evaluation on the unchanged 67-parent/335-image holdout. A failed holdout evaluation is not silently retried. Holdout outcomes must not trigger model, threshold, representation or preprocessing changes followed by reuse of the same holdout as an untouched test. These final-fit and scoring stages remain pending at this draft snapshot. [S5, S8]

## 12. Image-level and waveform-level endpoints

For each image, the sigmoid output p_j estimates the Teflon probability; the image decision is Teflon when p_j ≥ 0.5. For each source waveform, p_waveform = [p(D1)+p(D2)+p(D3)+p(D4)+p(D5)]/5, with the same fixed threshold. The supervisor checks that the prediction identities cover exactly the five true detail levels for each parent. Per primary configuration, pooled development OOF predictions must contain 1,355 unique images and 271 parents; the final holdout export must contain 335 images and 67 parents.

The base trainer already produces image/recording accuracy, ROC-AUC, class precision/recall/F1, macro summaries, sensitivity/specificity and confusion counts, as well as image-level classification/ROC/confusion figures and training histories. The broader reporting layer is still pending: balanced accuracy, weighted F1, average precision, Brier score, calibration, full fold mean/sample-SD tables, electrode/detail breakdowns, paired tests and the complete publication figure package must be generated and verified from the new saved predictions.

Fold-wise arithmetic mean and sample standard deviation will be reported separately from pooled OOF metrics. These quantities need not be identical. Since the same validation folds guide early stopping/checkpoint selection, these CV scores are development estimates, not an untouched nested outer-CV estimate. Electrode/material subsets with only one class do not support a two-class ROC-AUC; their counts and appropriate class-specific measures must be reported instead. [S5, S9]

**Table 11. Evaluation and statistical reporting status**

| Output | Fixed definition / policy | Implementation or execution status |
| --- | --- | --- |
| Waveform probability | Arithmetic mean over exactly D1–D5; threshold 0.5 | Mean aggregation in trainer; D1–D5 completeness checked by supervisor |
| Pooled development outputs | 1,355 images and 271 parents per model | Available for completed three configurations; remaining models running/queued |
| Basic classification metrics | Accuracy, ROC-AUC, per-class precision/recall/F1, macro metrics, sensitivity/specificity, confusion counts | Implemented in base trainer |
| Balanced/weighted/PR/calibration summaries | Balanced accuracy, weighted F1, average precision, Brier score; ECE below | Required reporting stage remains pending |
| ECE | 10 equal-width bins of predicted-class confidence max(p,1−p) on [0.5,1] | Existing comparison-code convention; new-study exports pending |
| Locked holdout | 335 images and 67 parents per final configuration, evaluated once | Queued after all development/final stages; not yet scored |
| Accuracy uncertainty | 5,000 group-bootstrap draws, seed 42, 95% percentile interval | Existing holdout trainer supports recording/group accuracy bootstrap; execution pending |
| ROC-AUC and paired uncertainty | Matched waveform-group bootstrap; retain all five images within sampled groups | Declared broader reporting policy; new implementation/results pending |
| Paired classification tests | Waveform-level exact McNemar; Holm adjustment over ten pairs per declared endpoint | Declared policy; new implementation/results pending |

Planned reporting must not be described in the manuscript as completed analysis until corresponding new-study outputs exist. Current training plots are 160 DPI; final publication figures are planned as PDF and ≥300-DPI PNG regenerated from saved numbers.

## 13. Statistical dependence and acquisition-related limitations

Uncertainty resampling will use the verified waveform group, retaining all five correlated images together. Matched predictions are required for model contrasts. Overlapping training sets make CV folds dependent, so fold means/SDs and any CV intervals are descriptive internal-evaluation summaries, not five independent laboratory replications. The declared 5,000-draw bootstrap, confidence level, seed and multiplicity policy will be recorded with the executed statistics. Undefined one-class resamples require explicit handling/reporting.

The development-only shortcut screen is a separate diagnostic, not a sixth CNN. Within each training fold, standardization and logistic-regression fitting are restricted to development training members, and predictions are pooled over the development validation folds. Acquisition-only, baseline-only and rendering-bound-only balanced accuracies reproduced 100.00%, 91.21% and 91.67%, respectively. These results flag separability associated with acquisition/waveform statistics; they do not establish a causal shortcut used by the CNN.

Original start times differ by material, and Nomex-pointed alone was acquired at 0.4 ns. Common-grid conversion omits original timestamp metadata from the CNN input but may retain acquisition-related signal signatures, including effects of baseline characteristics and resampling. A zero-lag, absolute-cosine screen at 0.995 found zero cross-assignment candidates, but cannot rule out shifted/transformed near-duplicates. No verified specimen, session, voltage-condition or independent-laboratory identifiers support broader independence claims.

Accordingly, the defensible interpretation is internal classification of recorded material–electrode configurations within this acquisition cohort. Do not claim that exact-hash overlap checks remove acquisition confounding, that both electrode types establish electrode-independent material recognition, or that all captures are independent specimens. Previous-versus-corrected performance differences are descriptive because cohort composition, preprocessing and partitioning changed together. The energy/entropy and Machine Gnostics studies remain separate and unmodified.

## 14. Computational reproducibility and operational safeguards

The current training environment is Windows, Python 3.11.15, TensorFlow 2.21.0 and Keras 3.15.1, with NumPy 2.4.6, SciPy 1.17.1, PyWavelets 1.9.0, Pillow 13.0.0, Matplotlib 3.11.2 and scikit-learn 1.9.1 recorded in the provenance. TensorFlow reports no GPU device: the available GT 710 is not used for acceleration. One stage runs at a time with four CPU training threads, one data thread and one prefetched batch. ImageNet weights, data manifests, split, preprocessing, source files and selected checkpoints have integrity records.

New versioned run outputs preserve all historical datasets, models and reports. The sole current compatibility adjustment is shorter local storage for model/augmentation artifacts to avoid Windows MAX_PATH with full content-hash IDs; no architecture, augmentation or hyperparameter was changed. Transactional checkpoints, optimizer-state recovery, nonfinite-value checks, process locking and bounded resource retries are retained. Training completion is explicitly distinct from completion of the full manuscript results package. [S7, S8, E3]

## Suggested manuscript wording

A corrected, source-waveform-grouped dataset was constructed from 400 original CH1 CSV files. After excluding 54 duplicate CH1 traces and eight invalid traces, 338 eligible waveforms remained. Each waveform was converted to a common 1.25-GS/s, 4,375-sample physical grid, baseline-centered, decomposed using five-level db2 DWT, and represented by five real-Morlet CWT magnitude scalograms corresponding to true detail levels D1–D5. The label-independent normalized RGB renderings contained no axes or acquisition metadata and yielded 1,690 images.

The frozen reconstructed group allocation contains 271 development waveforms (1,355 images) and 67 locked-holdout waveforms (335 images). Five-fold development cross-validation is performed using identical parent membership for all five CNN configurations, with each parent’s five images kept together. Model-specific historical architectures, initialization strategies, augmentation and optimization settings are preserved. Augmentation is restricted to training members, and early stopping and checkpoint selection use development validation loss. Exact cross-boundary identity/hash checks are performed before training, and integrity/membership guards remain active during execution.

Final models will use an identical grouped development-only allocation of 216 training and 55 validation waveforms before one locked-holdout evaluation per configuration. Image-level probabilities and the arithmetic mean of the five detail-image probabilities per waveform are evaluated at a fixed threshold of 0.5. Results will be interpreted as internal cohort performance: source traceability and zero detected exact overlap do not establish independence across specimens or acquisition sessions, nor eliminate the acquisition-related confounding identified by the diagnostic screens.

## Wording that should be avoided

Avoid “1,690 independent samples”; use “1,690 derived scalograms from 338 eligible content-distinct waveforms.” Avoid “randomly split images”; use “fixed waveform-grouped allocation.” Avoid “all backbones used standard ImageNet preprocessing”; state the actual profiles, including historical unit-scale VGG16. Avoid “L2=0.01 was applied to VGG16”; its effective L2 is zero in this implementation.

Avoid “the holdout was never inspected”; its eligibility/integrity was audited, while its model performance remains reserved for final scoring. Avoid “the model was retrained on all development data”; the planned final fit retains 55 validation parents. Avoid “unbiased nested CV,” “all acquisition confounding was removed,” “zero possible leakage” or “independently validated across sessions.” State the checks performed and their limits. Do not insert historical accuracies, pending confidence intervals or unexecuted paired statistics as results of the corrected dataset.

**Appendix. Code and evidence map**

| ID | Evidence | File | Functions / scope |
| --- | --- | --- | --- |
| S1 | Source recovery and grouping | code\prepare_waveform_grouped_recovery.py | read_capture (line 27); prepare_parents (38); partition (95); render (104); verify (152); shortcuts (180) |
| S2 | Common physical grid and baseline | D:\Nidhiiiiii\mg-pd-robustness-study\study_workflow\signal_pipeline.py | grid (13); center_baseline (32); anti_alias_coefficients (43); common_sample (49) |
| S3 | DWT–CWT transformation and rendering | code\wavelet_pipeline.py | transform (42); image_from_values (77); installed wavedec default is symmetric |
| S4 | Split construction and loading | code\dataset_manifest.py | assign_groups (90); validate_split (139); load_splits (248) |
| S5 | CNN construction, optimization and evaluation | code\training_pipeline.py | build_model (48); configure_loaded_backbone (114); make_dataset (140); recording_predictions (242); train_one (324); run_training (395); evaluate_run (544) |
| S6 | Composed augmentation and provenance | code\scalogram_augmentation.py | compose (56); save_example (105); make_transform (136) |
| S7 | Resources, locking and epoch recovery | code\training_safety.py | check_resources (49); training_lock (69); recovery_callback (101) |
| S8 | Approved current-study supervisor | code\run_db2_phase2.py | prepare (71); preflight (142); validate_outputs (285); supervise (310); plan/configuration records |
| S9 | Classification figures and calibration convention | code\training_artifacts.py | export_figures (7); see also code/compare_oof_models.py ece() |
| E1 | Verified local dataset evidence | analysis\cnn_db2_D1_D5_final\local_rebuild_20261209_v3\dataset_preparation\dataset_integrity.json | Links and SHA-256 for local raw/image/split evidence; FINAL_VERIFICATION.json at parent run root |
| E2 | Historical split reconstruction record | analysis\cnn_db2_D1_D5_final\local_rebuild_20261209_v3\dataset_preparation\split_reconstruction.json | Original manifest unavailable; exact inventory order and seeds preserved |
| E3 | Frozen active training plan | analysis\cnn_db2_D1_D5_final\phase2_20261209_04\plan.json | Settings, code/data hashes, final membership and planned statistics |

These are implementation/evidence references for internal verification, not fabricated literature citations. Public bibliographic citations can be added according to the journal’s requirements.

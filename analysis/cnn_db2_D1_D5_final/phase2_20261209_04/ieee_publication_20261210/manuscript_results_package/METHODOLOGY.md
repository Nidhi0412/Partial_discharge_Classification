# Methodology

## Source inventory and signal processing

The binary target was Nomex (0) versus Teflon (1). Four material/electrode source configurations supplied 400 CH1 CSV files. Screening excluded 54 duplicate CH1 traces and eight invalid traces, retaining 338 waveform parents. There were 147 Nomex and 191 Teflon parents. No duplication or deletion was used to balance classes.

CH1 was aligned to the half-open physical window [-1.5, +2.0) microseconds at 1.25 GS/s (0.8 ns; 4,375 samples). Twice-rate sources used the recorded 81-tap Kaiser FIR (beta 8.6) with real filter context before decimation. Target-rate sources used aligned sample selection. Arbitrary interpolation was not used. The median of the [-1.0, -0.5) microsecond baseline interval was subtracted from each waveform. Wavelet denoising was disabled.

Five-level db2 decomposition used symmetric extension. True detail arrays D1-D5 were selected as coefficients indexed by negative detail level. A real Morlet CWT used integer scales 2-127 on each decimated detail sequence. Absolute CWT magnitude was normalized using each image's own minimum and maximum, mapped through Jet RGB, and bilinearly resized to 224 by 224 pixels. Images contained no axes, titles, legends, or color bars. The loader retained nearest resizing and float32 RGB/255. No normalization statistic was fitted across records. The resulting 1,690 images were correlated views of 338 waveforms.

## Grouping and evaluation design

A frozen content-grouped split allocated 271 parents (1,355 images) to development and 67 parents (335 images) to holdout. Development contained 118 Nomex and 153 Teflon parents; holdout contained 29 and 38. All five images from a parent remained together. Group assignment used seeds 42/43 and the recorded inventory order. Content-derived recording/group IDs do not substitute for unavailable verified specimen/session IDs.

Five development folds used identical membership across configurations. Each development waveform was validation once and training in four folds. Folds 1, 2, 3, and 5 contained 217 training and 54 validation parents; fold 4 contained 216 and 55. Effective training seeds were 43-47. Final fitting used the same development-only 216-parent training and 55-parent validation membership across models, seed 142. Final models were not refitted on all 271 development parents. Validation guided stopping and checkpoint selection; the locked holdout did not.

## Models and optimization

Small CNN contained three 3-by-3 ReLU convolution blocks (16, 32, and 64 filters), max pooling, global average pooling, dropout, and one sigmoid output. Transfer configurations used ImageNet backbones, global average pooling, dropout, and a sigmoid Teflon output. MobileNet fine-tuning began from the matching newly trained frozen stage. ResNet50 fine-tuning began from the matching newly trained head stage. Batch normalization remained frozen for these fine-tuning stages.

VGG16 fine-tuned from block5_conv1 and used unit-scale RGB inputs; its effective L2 penalty was zero. MobileNet applied in-model scaling from [0,1] to [-1,1]. ResNet50 applied official ImageNet preprocessing after augmentation. Adam and unweighted binary cross-entropy were used throughout. Model-specific settings and effective parameter counts appear in the supplementary configuration tables.

| Stage | Batch | Initial learning rate | Maximum epochs | Early-stop patience | Dropout |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small CNN | 16 | 0.001 | 50 | 10 | 0.3 |
| MobileNet frozen | 8 | 0.001 | 30 | 6 | 0.2 |
| MobileNet fine-tuned | 8 | 0.00003 | 20 additional | 6 | 0.2 |
| VGG16 | 2 | 0.00001 | 50 | 10 | 0.5 |
| ResNet50 head | 2 | 0.001 | 25 | 8 | 0.3 |
| ResNet50 fine-tuned | 2 | 0.00001 | 35 additional | 8 | 0.3 |

Small CNN applied kernel L2 = 0.0001 to its convolution and output layers; MobileNet and ResNet50 applied L2 = 0.0001 to the head. Fine-tuning selectors were the last 20 MobileNet layers and last 33 ResNet layers, with batch normalization frozen; these selectors do not imply 20 or 33 trainable convolution layers. The effective trainability supplement records six MobileNet and nine ResNet weighted backbone layers.

## Augmentation and checkpointing

Training augmentation composed a horizontal shift up to 3% with nearest borders, row and column masks up to 15%, and Gaussian pixel perturbations with standard deviation 0.05 times current absolute RGB intensity. Enabled operations were applied to training transforms, with clipping to [0,1]. No rotations, flips, zooms, or vertical stretching were added. Validation and holdout were unaugmented. Exported examples are previews of training transformations, rather than additional independent observations.

Minimum validation loss selected checkpoints. Learning-rate reduction used a separate improvement threshold of 0.0001, patience floor(early-stop patience/2), reduction factors 0.1 for Small CNN/MobileNet/VGG16 and 0.2 for ResNet50, and minimum rate 0.0000001. Model, optimizer, and stopping state were committed after completed epochs. Source, split, and image hashes were guarded. An interrupted partial epoch would be repeated; identical stochastic continuation is not assumed.

The preparation audit performed 120 cross-boundary checks across eight identities/hashes. The final development split had eight further zero-overlap boundary checks. Runtime guards verified PNG integrity and effective fitting membership. All six final fitting stages completed before five final checkpoint hashes were frozen. Each final primary configuration then scored the locked holdout once.

## Metrics and uncertainty

Image decisions used Teflon probability at threshold 0.5. Waveform probabilities were arithmetic means of exactly D1-D5 probabilities at the same threshold. Per-fold metrics, fold means/sample standard deviations, pooled development OOF metrics, and locked holdout metrics were retained separately. Classification metrics included accuracy, balanced accuracy, per-class precision/recall/F1, macro and weighted F1, Teflon sensitivity, Nomex specificity, ROC-AUC, average precision, Brier score, and ECE. ECE used ten equal-width predicted-class-confidence bins on [0.5,1]. Average precision was not substituted for trapezoidal PR area without labeling.

Uncertainty used 5,000 matched unstratified waveform-group bootstrap draws, seed 42, with 95% percentile intervals. Image views were resampled as a group. Exact waveform McNemar tests used Holm adjustment over ten pairs separately for holdout and development. Paired bootstrap difference intervals were descriptive and unadjusted. Wilson accuracy reference intervals additionally describe perfect waveform outcomes under an independent Bernoulli capture assumption. These procedures do not establish specimen/session independence or external validity.

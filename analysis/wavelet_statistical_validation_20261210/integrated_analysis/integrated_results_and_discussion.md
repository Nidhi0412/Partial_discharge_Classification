# Statistical-CNN integration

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


# Machine Gnostics head for PD scalogram classification

**Keep the saved fine-tuned checkpoints for the head comparison.** This experiment asks what happens when several heads classify the same image embeddings. The encoder was first fine-tuned on development scalograms with its original classification layer. We then froze the encoder, extracted its global-average-pooled features, and fitted each replacement head on development embeddings. The gnostic centroid uses the MAGNET fidelity function to reduce the weight of training embeddings far from their assigned class prototype. The mean centroid and geometric median use the same distance-based prediction rule and provide direct controls.

## When to reuse or fine-tune the encoder

| Research question | Encoder and training procedure |
|---|---|
| Does the gnostic head help on embeddings from our existing fine-tuned CNN? | Reuse the verified VGG16 or corrected ResNet50 checkpoint with its original preprocessing and split. Freeze the encoder and refit each replacement head. |
| Did PD fine-tuning help the gnostic head? | Compare a frozen ImageNet encoder with a PD-fine-tuned encoder from the same architecture. Fit the same heads in both arms with matched samples and noise. An existing final checkpoint is eligible when its development cohort, preprocessing and evaluation membership match the experiment. |
| Does the head help on newly generated scalograms or under a raw-waveform parent split? | Start from ImageNet weights and fine-tune within the new development split if the transform changes or if excluding the new holdout parents from the old checkpoint cannot be verified. Use the same new encoder for all heads. |
| Does adapting the encoder to noisy training inputs help? | Add a separate arm initialized from the same eligible checkpoint. Unfreeze a prespecified top convolutional block, use a low learning rate and select the stopping point on grouped development validation. Then freeze the encoder and refit every head on its updated embeddings. |

Keep the pretrained convolutional weights as the default initialization. When starting a new supervised fine-tune, initialize just the new classification layer. For a frozen-feature run, the replacement head consumes pooled features directly. Keep ResNet batch-normalization statistics frozen during limited-data fine-tuning unless a separate experiment is designed to test updating them. A randomly initialized encoder would be an ablation about pretraining. The current centroid procedure fits prototypes after feature extraction. A jointly trained gnostic layer would be a different method and needs a matched differentiable baseline.

## What the existing noise results show

The image experiment flipped **training labels supplied to the head**. Test labels and image inputs were kept original. The saved encoders had already learned from the original development labels, so these results measure head-stage robustness given an existing representation. They cannot establish robustness of an end-to-end pipeline trained on noisy labels.

On clean ResNet50 holdout embeddings, macro-F1 was 97.81% for the gnostic centroid and 99.69% for both SVM and random forest. At 40% simulated label flips, averaged across budgets of 5, 10 and 25 recordings per class, the gnostic centroid scored 79.32%, the mean centroid 75.03%, the geometric median 77.87%, SVM 71.61% and random forest 66.15%. The comparison with geometric median depended on the budget.

| ResNet50 at 40% training-label flips | 5 recordings/class | 10 recordings/class | 25 recordings/class |
|---|---:|---:|---:|
| Gnostic centroid | 77.36% | 78.27% | 82.34% |
| Mean centroid | 70.37% | 73.21% | 81.51% |
| Geometric median | 73.39% | 77.52% | 82.71% |

The gnostic head trailed the two centroid controls on average at 0% and 20% label flips in the limited-budget experiment. VGG16 had a ceiling for the main centroid comparison. These results motivate a replication under severe corruption, particularly at the smallest budget. [Image head report](RESULTS.md) · [Results by budget and head](robustness_summary.csv)

The earlier Machine Gnostics study addressed **added noise in the voltage waveform** using handcrafted features and gnostic boosting. With 0 dB requested added training noise and original held-out signals, positive weighting raised macro-F1 from 79.75% to 85.30% versus the exact zero-weighting control on raw full features. Its matched gain was negative after denoising at the same level, and the learning-curve study found no general advantage at small training budgets. The waveform study provides a corruption protocol and a matched-control design. Its results apply to a different model, representation and classification task. The supporting reports in the companion repository are `research_review_2026_11_05/C3_FINDINGS_AND_NEXT.md` and `research_review_2026_11_05/L1_FINDINGS_AND_NEXT.md`.

## Recommended next experiment

**Test whether gnostic weighting helps when the head learns from scalograms generated from noisy waveforms.** Use original material labels and test on scalograms from original held-out waveforms. This is the closest image counterpart to the earlier noisy-training experiment.

1. **Establish the split at the waveform level.** Map each scalogram to its source waveform. Group exact waveform duplicates and all wavelet variants, noisy views and augmentations of a parent. Reuse a verified parent split or fix one from the audited waveform index before producing new images. Verify checkpoint eligibility against the allowed parents. If the mapping for an old checkpoint is incomplete, train a new encoder on permitted parents and retain the old results as a separate image-manifest comparison. Record the sampling intervals and keep the scalogram transform and display scaling fixed across conditions.
2. **Build a paired noisy-training pilot.** Start with ResNet50 and original inputs plus 20, 10 and 0 dB requested added-noise conditions. Reuse the prior study’s waveform-level additive Gaussian noise protocol where its channel and time-window assumptions apply. Use the same waveform views for every head, one noisy view per development parent per realization, and at least three matched noise seeds. Generate scalograms after corrupting the voltage traces. The reported dB levels describe the injected noise relative to the observed signal, whose existing noise level is unknown.
3. **Fit the heads on the same frozen features.** Use a fixed encoder within the pilot. Compare fidelity weighting with uniform prototype weights as the primary matched control. Retain geometric median, SVM, random forest and logistic regression as benchmarks. An optional bridge to the earlier ML study is gnostic boosting versus an otherwise identical zero-weighting booster on those same image embeddings. Keep that comparison separate from the centroid comparison.
4. **Measure the effect and its trade-off.** Prespecify recording-level macro-F1 at 0 dB as the main contrast. Report the full severity curve, the weighted-minus-uniform difference at each severity, and the clean difference. Keep the test parents and noise seeds paired, and use paired parent-level intervals with repeated views kept together. Keep parameters and stopping decisions inside development data. Use a new untouched parent holdout for a confirmatory claim if the current holdout informed those choices.
5. **Test noisy inference separately.** Train the heads on original inputs and evaluate matched, additionally corrupted versions of the held-out waveforms. This asks whether a fitted classifier tolerates noisy measurements at inference, while the noisy-training pilot asks whether weighting helps learn from noisy examples. If the frozen pilot shows a repeatable benefit, add the matched encoder-adaptation arm before considering joint training.

### Noise protocol using the existing recordings

Use the 338 distinct, usable CH1 recordings from the [waveform audit](../waveform_factorial/RESULTS.md) as the starting inventory. For a first acquisition-matched pilot, consider the 192 flat-electrode recordings, comprising 100 Nomex and 92 Teflon captures acquired at 0.8 ns. This estimates performance under flat electrodes. Extend the design to both geometries with a documented common-grid representation and report results by geometry.

Take the noise generator from the companion study’s `study_workflow/signal_pipeline.py` as the reference implementation. It estimates the reference power as the mean squared observed voltage in a fixed event window and sets the Gaussian noise variance to `reference_power / 10**(requested_dB / 10)`. Verify that the event window and preprocessing apply to CH1 before reusing them. Save the source hash, requested and realized ratios, seed and split for each derived view. Use the original recordings as the no-added-noise reference and keep all derived views paired with their source. These views are repeated measurements in the analysis, so the number of distinct experimental captures remains unchanged.

A UHF PD classification study used Gaussian white noise to evaluate degradation across severity levels, and an earlier PD denoising study used 0 dB AWGN as a severe condition. Our proposed original, 20, 10 and 0 dB sweep also bridges directly to the previous Machine Gnostics experiment. These benchmarks motivate a controlled sensitivity test. [UHF PD classification study](https://www.mdpi.com/1424-8220/26/18/5739) · [PD denoising study](https://www.mdpi.com/1996-1073/12/18/3465)

As a later sensitivity analysis, consider narrowband interference with documented frequency and power settings. PD literature treats this as a distinct disturbance alongside white noise and stochastic pulse interference. If identifiable background-only segments are available, validate that they contain no discharge pulse and draw noise donors within the appropriate partition. Report each disturbance separately. [PD waveform interference models](https://www.mdpi.com/1996-1073/14/20/6540)

### Suggested manuscript text

> We evaluated a gnostic-fidelity nearest-centroid classifier on embeddings from CNN encoders fine-tuned on development scalograms and then held fixed. All replacement heads used identical embeddings and split membership. On ResNet50, fidelity weighting improved mean macro-F1 relative to uniform centroid weighting under 40% simulated corruption of the head-training labels, but the comparison favored uniform weighting under clean labels and 20% corruption. These results support further testing under waveform-level measurement noise.

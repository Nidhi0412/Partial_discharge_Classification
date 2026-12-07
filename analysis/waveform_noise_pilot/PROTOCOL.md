# Synthetic waveform-noise pilot

This pilot compares insulation classifiers under flat electrodes when additional Gaussian noise is injected into the **training waveforms**. The evaluated waveforms and their material labels are the original held-out recordings. The experiment uses the existing CH1 recordings from the [waveform audit](../waveform_factorial/RESULTS.md).

| Parent partition | Nomex flat | Teflon flat | Total |
|---|---:|---:|---:|
| Train | 64 | 58 | 122 |
| Validation | 16 | 15 | 31 |
| Holdout | 20 | 19 | 39 |

The deterministic split is stratified by material and uses distinct CH1 waveform hashes. It contains only records acquired with a 0.8 ns sampling interval. The original sample hashes are verified before transformation. The same source parent always stays in the same partition. Specimen and acquisition-day dependencies could not be evaluated.

## Waveforms and scalograms

The baseline, analysis and event windows follow the earlier Machine Gnostics waveform protocol. The baseline-centered observed event power determines the Gaussian noise variance. Requested added-noise ratios are 20, 10 and 0 dB, with three deterministic realizations per ratio and a separate original-input reference. Each training parent contributes one view per realization. The 1,098 derived views cover only training parents. The maximum absolute deviation of realized from requested event-window noise ratio was 0.61 dB. The original capture can already contain noise, so the ratios describe the injected component relative to observed voltage.

All conditions use the same db3 D3 detail transform, Morlet CWT, grayscale rendering and 96 × 96 output. A single intensity bound, the 99.5th percentile of the original training CWT magnitudes, is used for all images. The bound is held fixed for validation, holdout and every noise setting.

## Encoder and evaluation

Initialize ResNet50 from official ImageNet no-top weights. Fit a new binary classification layer on original training images, then fine-tune only convolutional layers in the final residual unit. Batch normalization uses pretrained inference statistics. Early stopping monitors original validation loss. Freeze the resulting encoder and compare six classifiers on L2-normalized embeddings from global average pooling. The training labels are the original material labels for all views.

The primary comparison is the gnostic centroid minus the ordinary mean centroid at 0 dB training corruption, averaged over three seeds. Report a 95% stratified paired parent bootstrap interval that moves all seed predictions together for each sampled parent. The interval is conditional on this fitted encoder, split and noise seeds. Figure error bars describe seed variability. The study evaluates additional synthetic noise for flat electrodes and the observed cohort.

## Reproduction

From the project directory, use the project's Python dependencies and the official Keras ResNet50 no-top weights (`resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5`).

```powershell
python code/run_waveform_noise_pilot.py prepare --data runtime_cache/noise_pilot
python code/run_waveform_noise_pilot.py evaluate --data runtime_cache/noise_pilot --weights runtime_cache/resnet50_imagenet.h5 --output analysis/waveform_noise_pilot_reproduction
```

# Figure captions

development_oof_image_roc: Development OOF / image: receiver operating characteristic curves.

development_oof_image_precision_recall: Development OOF / image: precision-recall curves; Teflon is the positive class.

development_oof_image_reliability: Development OOF / image: reliability diagram using ten equal-width confidence bins on [0.5, 1]. Empty bins are omitted.

development_oof_image_accuracy_intervals: Development OOF / image: accuracy with 95% waveform-group bootstrap intervals (5,000 draws). Empirical intervals can collapse at perfect accuracy; Wilson reference intervals are in the tables.

development_oof_image_confusion: Development OOF / image: confusion counts at a fixed Teflon probability threshold of 0.5.

development_oof_waveform_roc: Development OOF / waveform: receiver operating characteristic curves.

development_oof_waveform_precision_recall: Development OOF / waveform: precision-recall curves; Teflon is the positive class.

development_oof_waveform_reliability: Development OOF / waveform: reliability diagram using ten equal-width confidence bins on [0.5, 1]. Empty bins are omitted.

development_oof_waveform_accuracy_intervals: Development OOF / waveform: accuracy with 95% waveform-group bootstrap intervals (5,000 draws). Empirical intervals can collapse at perfect accuracy; Wilson reference intervals are in the tables.

development_oof_waveform_confusion: Development OOF / waveform: confusion counts at a fixed Teflon probability threshold of 0.5.

holdout_image_roc: Holdout / image: receiver operating characteristic curves.

holdout_image_precision_recall: Holdout / image: precision-recall curves; Teflon is the positive class.

holdout_image_reliability: Holdout / image: reliability diagram using ten equal-width confidence bins on [0.5, 1]. Empty bins are omitted.

holdout_image_accuracy_intervals: Holdout / image: accuracy with 95% waveform-group bootstrap intervals (5,000 draws). Empirical intervals can collapse at perfect accuracy; Wilson reference intervals are in the tables.

holdout_image_confusion: Holdout / image: confusion counts at a fixed Teflon probability threshold of 0.5.

holdout_waveform_roc: Holdout / waveform: receiver operating characteristic curves.

holdout_waveform_precision_recall: Holdout / waveform: precision-recall curves; Teflon is the positive class.

holdout_waveform_reliability: Holdout / waveform: reliability diagram using ten equal-width confidence bins on [0.5, 1]. Empty bins are omitted.

holdout_waveform_accuracy_intervals: Holdout / waveform: accuracy with 95% waveform-group bootstrap intervals (5,000 draws). Empirical intervals can collapse at perfect accuracy; Wilson reference intervals are in the tables.

holdout_waveform_confusion: Holdout / waveform: confusion counts at a fixed Teflon probability threshold of 0.5.

small_cnn_learning_curves: Small CNN: five-fold learning curves. Solid lines show training and dashed lines validation. Loss includes implemented regularization.

mobilenetv3_small_frozen_learning_curves: MobileNet (frozen): five-fold learning curves. Solid lines show training and dashed lines validation. Loss includes implemented regularization.

mobilenetv3_small_finetuned_learning_curves: MobileNet (fine-tuned): five-fold learning curves. Solid lines show training and dashed lines validation. Loss includes implemented regularization.

vgg16_learning_curves: VGG16: five-fold learning curves. Solid lines show training and dashed lines validation. Loss includes implemented regularization.

resnet50_learning_curves: ResNet50: five-fold learning curves. Solid lines show training and dashed lines validation. Loss includes implemented regularization.

resnet50_head_learning_curves: ResNet50 head: five-fold learning curves. Solid lines show training and dashed lines validation. Loss includes implemented regularization.

holdout_detail_level_accuracy: Image accuracy by predefined detail level. All five views contribute to waveform aggregation; no view was selected using the holdout.

representative_scalograms: Development scalograms from the first manifest waveform in each source configuration. Rows NP/NF/TP/TF denote Nomex-pointed, Nomex-flat, Teflon-pointed and Teflon-flat. Columns show true D1-D5. Selection used inventory order, not model performance.

training_augmentation_examples: Actual saved Small CNN fold-1 training examples, selected by manifest filename. Augmentation composes shifts, row/column masking and intensity-dependent pixel perturbation. These are transformed training images, not additional recordings.

experimental_workflow: Signal processing and grouped evaluation workflow. All five views stay with their waveform; checkpoint selection uses development validation only.
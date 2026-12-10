# Phase 2 handoff from the local Phase 1 rebuild

The dataset-transfer prerequisite in the [earlier Phase 2 plan](../review_20261209/PHASE2_PLAN.md) is resolved by this local rebuild. Use this version's artifacts; do not regenerate a split for each model.

- Training manifest: `dataset_preparation/splits.csv`.
- Manifest SHA-256: `4ec6f1aaf5040a811c80f74f60f27e6bf50d4a35a6b334f33588d5781f2dae09`.
- Grouping: `group_id`; five development folds; identical 67-parent/335-image holdout in every fold.
- Linked supplementary provenance: `dataset_preparation/image_provenance_manifest.csv`.
- Provenance manifest SHA-256: `3d6d9795c0ba296b450cb676c9ec8004303e40e991b3334d1fd28846aa08da37`.
- Preprocessing, code and full deliverable hashes: `dataset_preparation/dataset_integrity.json` and `source_code_provenance.json`.
- Historical reconstruction and input-order dependency: `dataset_preparation/split_reconstruction.json`.
- Actual November model settings: `dataset_preparation/model_configuration_comparison.csv`.
- Final verification: [FINAL_VERIFICATION.json](FINAL_VERIFICATION.json).

After explicit review approval, follow the planned order: Small CNN; frozen MobileNetV3-Small; fine-tuned MobileNetV3-Small using the new matching frozen-stage checkpoints; VGG16; corrected ResNet50 with new head/fine-tuning stages. Preserve architecture, initialization strategy, unweighted loss, preprocessing, augmentation and model-specific hyperparameters. Complete all 25 primary model–fold results, then freeze final-fit procedures before scoring all five configurations on the locked holdout.

The local TensorFlow 2.21 runtime detects no GPU and will train on CPU. The completed audit sampled 5.49 GiB available RAM and 879.42 GiB free disk; recheck before fitting. Verify official ImageNet files for MobileNet/VGG16/ResNet50 and checkpoint-recovery readiness. Phase 1 exercised data input compatibility only, without model fitting or scoring holdout labels.

Document reconstruction limitations and acquisition confounding in every results package. Do not claim direct byte comparison with the unavailable old manifest, external specimen/session independence, or acquisition-confound removal.

No training or publication is authorized by this handoff alone. The user's Phase 1 review approval remains the next execution gate.

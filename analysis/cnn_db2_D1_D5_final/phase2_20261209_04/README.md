# Active Phase 2 training — 9 December 2026

The user approved starting Phase 2 after reviewing the completed local Phase 1 rebuild. This is the active batch. The queue began successful Small CNN training at approximately 12:07 IST on 9 December 2026; the first full epoch completed and its recovery checkpoint was verified.

## Progress and reproducibility

- [Live queue status](queue_status.json).
- [Frozen execution plan](plan.json).
- [Preflight results](preflight/preflight.json).
- [Official ImageNet weight checks](preflight/imagenet_weights.json).
- [All queued commands/configurations checked](preflight/queue_command_validation.json).
- [Architecture and parameter counts](configurations/architecture_parameter_counts.csv).
- [Previous/proposed configurations](configurations/model_configuration_comparison.csv).
- [Frozen final-fit membership](splits/final_fit_membership.csv).
- Training logs are in `logs/`; the live status names the active log.

The six development jobs are Small CNN, frozen MobileNetV3-Small, fine-tuned MobileNetV3-Small, VGG16, ResNet50 head training and corrected ResNet50 fine-tuning. Each job runs all five folds. These produce 25 primary model–fold results plus the five required ResNet head stages; the newly trained MobileNet frozen stages also initialize its matching fine-tuned folds. The queue then runs six fresh final-fit stages and evaluates all five final configurations on the same locked holdout. No November PD checkpoints initialize this study.

The final-fit development subset is frozen at 216 training waveforms/1,080 images and 55 validation waveforms/275 images. All eight hash/identity leakage checks at this additional boundary passed. The 67-waveform/335-image holdout is separate. All final checkpoints are recorded and hashed before the first holdout scoring job. Threshold 0.5 and arithmetic mean over exactly true D1–D5 are fixed.

The dataset split SHA-256 is `4ec6f1aaf5040a811c80f74f60f27e6bf50d4a35a6b334f33588d5781f2dae09`. Dataset/configuration/code hashes are checked between jobs. The runtime is TensorFlow 2.21.0 on CPU. The supervisor requests that Windows remain awake, runs one job at a time and retains the existing memory/disk guards and transactional model/optimizer recovery. Resource failures have bounded retries; other training errors stop the queue rather than changing model settings. Actual optimizer restoration/continuation passed on a separate development-only preflight sample whose weights are excluded from primary training.

## Storage compatibility change

Run artifacts are stored at **`D:/Nidhiiiiii/pd2_20261209_04/`**, with a pointer in [runs/LOCAL_STORAGE.json](runs/LOCAL_STORAGE.json). The longer nested study path exceeded Windows MAX_PATH when augmentation examples used full 64-character source identities. The shorter path was tested with real augmentation exports; the longest expected example path is 174 characters. This is a storage-only change. The trainer, wavelet/split code, source IDs, augmentation, architectures and hyperparameters were not changed.

Earlier `phase2_20261209_01` and `_02` directories contain preflight attempts. `_03` contains the failed long-path launch, with no completed primary epoch. They are not the active experiment. Those outputs are preserved and excluded from the current batch. The current queue is a fresh run using its own directories and frozen provenance.

## Completion status

Training is in progress. `RUNNING` is not a completion claim. The queue validates the expected image/waveform memberships before moving to the next stage. After the training and holdout jobs finish, it explicitly records `TRAINING_AND_HOLDOUT_COMPLETE_REPORT_PACKAGE_PENDING`; the full statistical, figure and manuscript results package is a separate remaining deliverable. No previous result is substituted for missing corrected results. No GitHub publication or manuscript modification is part of this running queue.

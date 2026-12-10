# Phase 1: locally rebuilt db2 D1–D5 dataset

Completed on 9 December 2026 in a new versioned directory. The previous computer's generated files were unavailable. This rebuild used the original raw CSVs available here, the recorded preprocessing configuration and the unchanged recovery/splitting implementation from reference commit f47b513. No CNN model was trained and no holdout classification performance was measured.

## Verified dataset

- 400 original CSV files: 54 duplicate CH1 traces and eight invalid traces excluded; 338 eligible waveform parents.
- Nomex-pointed: 47 parents / 235 images; development 38/190, holdout 9/45.
- Nomex-flat: 100 parents / 500 images; development 80/400, holdout 20/100.
- Teflon-pointed: 99 parents / 495 images; development 79/395, holdout 20/100.
- Teflon-flat: 92 parents / 460 images; development 74/370, holdout 18/90.
- Nomex: 147 parents / 735 images, label 0. Teflon: 191 parents / 955 images, label 1.
- Representation B: exactly 1,690 RGB PNGs at 224×224; each parent has true db2 D1, D2, D3, D4 and D5 exactly once.
- Development: 271 parents / 1,355 images. Locked holdout: 67 parents / 335 images.
- Folds 1, 2, 3 and 5: 217 training / 54 validation parents and 1,085 / 270 images.
- Fold 4: 216 training / 55 validation parents and 1,080 / 275 images.

## Preprocessing and reconstruction

CH1 only; 1.25 GS/s, 0.8 ns; half-open −1.5 to +2 microsecond grid with 4,375 samples; −1 to −0.5 microsecond baseline; the verified 81-tap Kaiser FIR. db2 decomposition depth 5 uses `coeffs[-true_level]`, distinguishing true levels from historical positional dc labels. Real Morlet CWT scales 2–127, absolute magnitude, the same per-image normalization, Jet RGB and axis-free rendering are used for every configuration. Wavelet denoising is disabled. DWT-CWT scale coordinates describe each decimated coefficient sequence, not calibrated RF band centers.

The recorded preprocessing JSON was copied byte-for-byte; its raw-inventory and signal-pipeline hashes were checked. The historical split algorithm was rerun with its original holdout seed 42 and fold seed 43, without searching seeds or adjusting balance. The exact hash-verified historical inventory row order was preserved. All saved per-configuration development/holdout and per-fold counts match, and a repeated run with that same ordered inventory produces identical assignments. A diagnostic found that changing input order can change assignments in this implementation; input order is therefore part of the frozen reconstruction recipe. The resulting membership is frozen and hashed in this version.

The original computer's parent split and image-hash manifests remain unavailable. Therefore direct membership or PNG-byte equality against that computer cannot be certified. This is a documented deterministic reconstruction, not a claim that unavailable files were compared. Fresh source-file, parsed-CH1, common-grid, image-file and decoded-pixel hashes are available for all subsequent experiments. Source/common-grid hashes also match the independent local raw re-verification from earlier today.

The original recovery renderer also creates direct-CWT images and A/C membership rows as recovery diagnostics. Those are separate from the 1,690-image Representation B training manifest; A shares D1–D4 files with B. The trainer split selects B exclusively. No synthetic waveform or artificial dataset balancing was used.

## Leakage and provenance

All 120 overlap checks passed: five folds × three train/validation/holdout boundaries × eight identifiers/hashes. The keys are recording ID, original CSV hash, parsed CH1 hash, common-grid hash, effective group ID, image ID, PNG hash and decoded-pixel hash. Every development parent appears in exactly one validation fold; every child follows its parent; holdout membership remains identical in every fold. The expanded trainer manifest has 8,450 rows (1,690 memberships repeated across five folds), not 8,450 unique images.

The supplementary image provenance manifest retains hashes and original parent identities omitted by the trainer's narrower schema. One-to-one image correspondence was checked. No augmentation was materialized; the existing dataset loader restricts augmentation to training rows. All models must reference this exact frozen split hash.

The zero-lag absolute-cosine screen at 0.995 flagged 0 cross-assignment candidate pairs. Exact hashes and this diagnostic do not rule out shifted, scaled or otherwise near-duplicate acquisitions. Specimen and session IDs remain unavailable and blank.

## Acquisition concerns

Fresh development-only out-of-fold diagnostic balanced accuracies:

- Acquisition-only: 100.00%.
- Baseline-only: 91.21%.
- Rendering-bound-only: 91.67%.

The historical values (100%, 91.21%, 91.67%) are retained separately in `historical_shortcut_screen.json`. Diagnostic scaling and fitting use only training folds. Original start times, filenames, labels, electrode metadata and directory names are not passed as pixel features. CNN input PNGs are produced directly from coefficient arrays without axes, titles, legends or color bars. The same physical grid and rendering rule apply throughout. Per-image normalization is not a statistic fitted across recordings.

Common-grid conversion does not eliminate acquisition-linked waveform differences. These are internal source-waveform-grouped evaluations; the data do not establish independent specimen/session/voltage/laboratory validation or electrode-independent material discrimination. Holdout integrity inspection during Phase 1 is not holdout model scoring.

## Training compatibility and minimal changes

The existing trainer loaded all 8,450 split rows. A validation-only input test passed ordinary unit-scale and corrected ResNet50 preprocessing with shape [2,224,224,3] and matching material labels. No architecture or optimizer change was required. The new entry point `code/rebuild_db2_phase1.py` orchestrates existing recovery/audit functions with explicit versioned paths; the historical recovery, wavelet, split and trainer implementations were left unchanged.

The intended model order is Small CNN, frozen MobileNetV3-Small, fine-tuned MobileNetV3-Small, VGG16 and corrected ResNet50 with a fresh head stage. The configuration comparison is derived from actual November run configurations. No previous PD checkpoints initialize the corrected study. Reporting adapters for the complete Phase 2 metric/figure scope remain planning work, as described in the adjacent Phase 2 plan.

## Resources and review gate

Current snapshot: 879.42 GiB free disk; 5.49 GiB available RAM; 12 logical CPUs. GPU query: NVIDIA GeForce GT 710, 2048 MiB, 1538 MiB. TensorFlow 2.21.0 reports physical GPUs []; the installed runtime is CPU-only. Recheck memory before training; availability can change. Existing process locking and transactional model/optimizer epoch recovery remain in the trainer; actual training interruption/recovery is not exercised in Phase 1. Official ImageNet weight readiness must be verified before Phase 2.

Phase 1 data preparation and verification are complete locally. Full CNN training remains pending explicit Phase 1 review approval, as required by the task. No GitHub publication or manuscript modification was performed.

## Evidence and visual review

- [Image provenance](image_provenance_manifest.csv), [eligible parents](eligible_waveforms.csv), [raw inventory](raw_waveform_inventory.csv).
- [Frozen trainer split](splits.csv), [split configuration/hash](split_config.json), [reconstruction record](split_reconstruction.json).
- [Leakage checks](leakage_verification.json), [dataset integrity](dataset_integrity.json), [source provenance](source_code_provenance.json).
- [Dataset distribution](dataset_distribution.csv), [classes](class_distribution.csv), [electrodes](electrode_distribution.csv), [detail levels](detail_level_distribution.csv), [folds](fold_distribution.csv), [holdout](holdout_distribution.csv).
- [Fresh shortcut diagnostics](shortcut_screen.json), [trainer input check](trainer_input_smoke.json), [resources](resource_snapshot.json).
- [Development waveform and D1–D5 representatives](representative_waveforms_and_D1_D5.png), [PDF](representative_waveforms_and_D1_D5.pdf), [visual gallery](ASSET_GALLERY.html), [workflow](waveform_to_scalogram.svg).

Reproduce into another new directory using the command and source hashes in `source_code_provenance.json`. Preserve this version's manifests and hashes for Phase 2.

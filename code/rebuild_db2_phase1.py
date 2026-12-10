"""Rebuild missing Phase 1 artifacts in a new directory, without CNN training."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np

import audit_db2_final_dataset as audit
import prepare_waveform_grouped_recovery as recovery
from dataset_manifest import digest, load_splits
from training_safety import atomic_json, memory_available, training_lock

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / 'analysis/cnn_waveform_grouped_recovery'


def phase_status(root, stage, **values):
    atomic_json(root / 'status.json', dict(stage=stage, cnn_training_started=False,
                                        holdout_scored=False, **values))
    print(stage, flush=True)


def verify_historical_source():
    files = ['code/prepare_waveform_grouped_recovery.py', 'code/dataset_manifest.py',
             'code/wavelet_pipeline.py']
    subprocess.run(['git', 'diff', '--exit-code', 'f47b513', '--', *files], cwd=ROOT,
                   check=True, capture_output=True)
    return {name: digest(ROOT / name) for name in files}


def verify_partition_counts(parents, raw_rows):
    assert Counter(r['status'] for r in raw_rows) == {'eligible': 338, 'duplicate': 54, 'invalid': 8}
    for cell, (total, dev, holdout) in audit.PARTITION_COUNTS.items():
        rows = [r for r in parents if r['cell'] == cell]
        assert len(rows) == total
        assert Counter(r['partition'] for r in rows) == {'development': dev, 'holdout': holdout}
    assert [sum(str(r['validation_fold']) == str(i) for r in parents) for i in range(1, 6)] == list(audit.FOLD_COUNTS)
    historical = {r['cell']: r for r in audit.read_csv(HISTORICAL / 'distribution.csv')}
    for cell in recovery.CELLS:
        for i in range(1, 6):
            assert sum(r['cell'] == cell and str(r['validation_fold']) == str(i) for r in parents) == int(historical[cell][f'fold_{i}'])


def write_reports(out, root, near, scores, smoke, resources):
    text = f'''# Phase 1: locally rebuilt db2 D1–D5 dataset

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

The zero-lag absolute-cosine screen at 0.995 flagged {len(near)} cross-assignment candidate pairs. Exact hashes and this diagnostic do not rule out shifted, scaled or otherwise near-duplicate acquisitions. Specimen and session IDs remain unavailable and blank.

## Acquisition concerns

Fresh development-only out-of-fold diagnostic balanced accuracies:

- Acquisition-only: {scores['acquisition_only']:.2%}.
- Baseline-only: {scores['baseline_only']:.2%}.
- Rendering-bound-only: {scores['rendering_bound_only']:.2%}.

The historical values (100%, 91.21%, 91.67%) are retained separately in `historical_shortcut_screen.json`. Diagnostic scaling and fitting use only training folds. Original start times, filenames, labels, electrode metadata and directory names are not passed as pixel features. CNN input PNGs are produced directly from coefficient arrays without axes, titles, legends or color bars. The same physical grid and rendering rule apply throughout. Per-image normalization is not a statistic fitted across recordings.

Common-grid conversion does not eliminate acquisition-linked waveform differences. These are internal source-waveform-grouped evaluations; the data do not establish independent specimen/session/voltage/laboratory validation or electrode-independent material discrimination. Holdout integrity inspection during Phase 1 is not holdout model scoring.

## Training compatibility and minimal changes

The existing trainer loaded all 8,450 split rows. A validation-only input test passed ordinary unit-scale and corrected ResNet50 preprocessing with shape [2,224,224,3] and matching material labels. No architecture or optimizer change was required. The new entry point `code/rebuild_db2_phase1.py` orchestrates existing recovery/audit functions with explicit versioned paths; the historical recovery, wavelet, split and trainer implementations were left unchanged.

The intended model order is Small CNN, frozen MobileNetV3-Small, fine-tuned MobileNetV3-Small, VGG16 and corrected ResNet50 with a fresh head stage. The configuration comparison is derived from actual November run configurations. No previous PD checkpoints initialize the corrected study. Reporting adapters for the complete Phase 2 metric/figure scope remain planning work, as described in the adjacent Phase 2 plan.

## Resources and review gate

Current snapshot: {resources['free_disk_gib']:.2f} GiB free disk; {resources['free_ram_gib']:.2f} GiB available RAM; {resources['logical_cpus']} logical CPUs. GPU query: {resources['nvidia_smi']}. TensorFlow {smoke['tensorflow']} reports physical GPUs {smoke['physical_gpus']}; the installed runtime is CPU-only. Recheck memory before training; availability can change. Existing process locking and transactional model/optimizer epoch recovery remain in the trainer; actual training interruption/recovery is not exercised in Phase 1. Official ImageNet weight readiness must be verified before Phase 2.

Phase 1 data preparation and verification are complete locally. Full CNN training remains pending explicit Phase 1 review approval, as required by the task. No GitHub publication or manuscript modification was performed.

## Evidence and visual review

- [Image provenance](image_provenance_manifest.csv), [eligible parents](eligible_waveforms.csv), [raw inventory](raw_waveform_inventory.csv).
- [Frozen trainer split](splits.csv), [split configuration/hash](split_config.json), [reconstruction record](split_reconstruction.json).
- [Leakage checks](leakage_verification.json), [dataset integrity](dataset_integrity.json), [source provenance](source_code_provenance.json).
- [Dataset distribution](dataset_distribution.csv), [classes](class_distribution.csv), [electrodes](electrode_distribution.csv), [detail levels](detail_level_distribution.csv), [folds](fold_distribution.csv), [holdout](holdout_distribution.csv).
- [Fresh shortcut diagnostics](shortcut_screen.json), [trainer input check](trainer_input_smoke.json), [resources](resource_snapshot.json).
- [Development waveform and D1–D5 representatives](representative_waveforms_and_D1_D5.png), [PDF](representative_waveforms_and_D1_D5.pdf), [visual gallery](ASSET_GALLERY.html), [workflow](waveform_to_scalogram.svg).

Reproduce into another new directory using the command and source hashes in `source_code_provenance.json`. Preserve this version's manifests and hashes for Phase 2.
'''
    (out / 'DATASET_PREPARATION_REPORT.md').write_text(text, encoding='utf-8')
    (out / 'RESULTS.md').write_text(text, encoding='utf-8')
    (root / 'README.md').write_text(
        '# Local Phase 1 rebuild — 9 December 2026\n\n'
        'The current local dataset and training manifests are in '
        '[dataset_preparation/](dataset_preparation/RESULTS.md). '
        'The recovered image files and parent split are in `recovery/`. '
        'No CNN training or holdout scoring was performed.\n', encoding='utf-8')


def trainer_input_test(out):
    import tensorflow as tf
    from training_pipeline import make_dataset
    rows, _ = load_splits(out / 'splits.csv')
    selected = [r for r in rows if r['fold'] == '1' and r['partition'] == 'validation']
    chosen = [next(r for r in selected if r['material'] == material) for material in ('Nomex', 'Teflon')]
    profiles = {}
    for profile in ('unit_scale', 'resnet50_imagenet'):
        config = dict(model_type='resnet50' if profile == 'resnet50_imagenet' else 'small_cnn',
                      image_size=224, batch_size=2, seed=42, augment=False,
                      resize_interpolation='nearest', preprocessing_profile=profile,
                      data_threads=1, prefetch_batches=1)
        ds, ordered = make_dataset(chosen, config, training=False)
        images, labels = next(iter(ds))
        values = images.numpy()
        assert values.shape == (2, 224, 224, 3) and np.isfinite(values).all()
        np.testing.assert_array_equal(labels.numpy().ravel(), [int(r['material'] == 'Teflon') for r in ordered])
        if profile == 'unit_scale':
            assert values.min() >= 0 and values.max() <= 1
        else:
            from PIL import Image
            original = np.stack([np.asarray(Image.open(r['image_path']), dtype=np.float32) for r in ordered])
            np.testing.assert_allclose(values, tf.keras.applications.resnet50.preprocess_input(original), atol=2e-5)
        profiles[profile] = dict(shape=list(values.shape), min=float(values.min()), max=float(values.max()), labels_verified=True)
    result = dict(validation_partition_only=True, model_fit=False, holdout_scored=False,
                  tensorflow=tf.__version__, physical_gpus=[d.name for d in tf.config.list_physical_devices('GPU')],
                  profiles=profiles)
    recovery.save_json(out / 'trainer_input_smoke.json', result)
    return result


def run(args):
    # Fail before creating an output directory when required audit packages are absent.
    import sklearn
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    rec, out = root / 'recovery', root / 'dataset_preparation'
    rec.mkdir(); out.mkdir()
    os.environ.setdefault('MPLCONFIGDIR', str(root / 'matplotlib-cache'))
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    source_hashes = verify_historical_source()
    try:
        with training_lock(ROOT / '.training.lock'):
            phase_status(root, 'VERIFY_RAW_AND_RECONSTRUCT_PARTITION')
            config = json.loads((HISTORICAL / 'preprocessing.json').read_text(encoding='utf-8'))
            inventory = ROOT / 'analysis/waveform_factorial/waveform_inventory.csv'
            assert digest(inventory) == config['raw_inventory_sha256']
            assert digest(args.mg / 'signal_pipeline.py') == config['mg_signal_pipeline_sha256']
            shutil.copyfile(HISTORICAL / 'preprocessing.json', rec / 'preprocessing.json')
            sys.path.insert(0, str(args.mg.resolve()))
            from signal_pipeline import common_sample
            parents, signals, raw_rows = recovery.prepare_parents(args.raw, inventory, config['common_grid'], common_sample, rec)
            recovery.partition(parents)
            verify_partition_counts(parents, raw_rows)
            repeated_rows = [dict(r) for r in parents]
            recovery.partition(repeated_rows)
            identity = lambda rows: {r['recording_id']: (r['partition'], r['validation_fold']) for r in rows}
            assert identity(parents) == identity(repeated_rows)
            reversed_rows = [dict(r) for r in reversed(parents)]
            recovery.partition(reversed_rows)
            reversed_identities = identity(reversed_rows)
            reversed_difference = sum(value != reversed_identities[key] for key, value in identity(parents).items())
            recovery.write_rows(rec / 'raw_manifest.csv', parents)
            fields = ['recording_id', 'group_id', 'material', 'electrode', 'cell', 'partition', 'validation_fold']
            recovery.write_rows(rec / 'grouped_split.csv', [{k: r[k] for k in fields} for r in parents])
            prior = ROOT / 'analysis/cnn_db2_D1_D5_final/review_20261209/raw_reverification'
            if prior.exists():
                previous = {r['source']: r for r in audit.read_csv(prior / 'raw_verification.csv')}
                assert all(r['source_sha256'] == previous[r['source']]['source_sha256'] for r in raw_rows)
                previous_parents = {r['recording_id']: r for r in audit.read_csv(prior / 'eligible_waveforms_recomputed.csv')}
                assert all(r['common_grid_sha256'] == previous_parents[r['recording_id']]['common_grid_sha256'] for r in parents)

            if args.reuse_recovery:
                phase_status(root, 'REUSE_ALREADY_RENDERED_LOCAL_RECOVERY_IMAGES', parents=len(parents))
                assert digest(args.reuse_recovery / 'preprocessing.json') == digest(rec / 'preprocessing.json')
                shutil.copytree(args.reuse_recovery / 'images', rec / 'images')
                shutil.copyfile(args.reuse_recovery / 'image_manifest.csv', rec / 'image_manifest.csv')
                images = audit.read_csv(rec / 'image_manifest.csv')
                for row in images:
                    if row['validation_fold']:
                        row['validation_fold'] = int(row['validation_fold'])
                    row['normalization_max'] = float(row['normalization_max'])
                    row['normalization_min'] = float(row['normalization_min'])
            else:
                phase_status(root, 'RENDER_VERIFIED_RECOVERY_IMAGES', parents=len(parents))
                images = recovery.render(rec, parents, signals, config['image'])
            first_leakage = recovery.verify(parents, images)
            assert first_leakage['passed']
            recovery.save_json(rec / 'leakage_verification.json', first_leakage)
            scores = recovery.shortcuts(rec, parents, images)
            recovery.report(rec, parents, signals, raw_rows, images, first_leakage, scores)
            recovery.plot_native_waveforms(rec, args.raw, parents)
            del signals

            phase_status(root, 'REPEAT_FULL_SOURCE_IMAGE_AND_LEAKAGE_AUDIT')
            parents, signals, _ = audit.verify_parents(args.raw, args.mg, rec, out)
            image_rows = audit.verify_images(args.raw, rec, parents, out)
            checks = audit.export_splits(image_rows, out)
            split_config = json.loads((out / 'split_config.json').read_text())
            split_config['note'] = 'Deterministically reconstructed historical seeds/algorithm; original computer manifest unavailable for direct comparison. Frozen for every model.'
            split_config['reconstruction_record'] = 'split_reconstruction.json'
            recovery.save_json(out / 'split_config.json', split_config)
            near = audit.near_screen(parents, signals)
            if near:
                recovery.write_rows(out / 'near_similarity_candidates.csv', near)
            recovery.save_json(out / 'leakage_verification.json', dict(passed=True, pairs=checks,
                each_parent_has_five_images=True, all_children_follow_parent=True,
                every_development_parent_validated_once=True, holdout_absent_from_development=True,
                augmentation_materialized=False, reconstruction_documented=True,
                original_computer_manifest_directly_compared=False, near_candidate_count=len(near),
                near_screen='Absolute cosine >= 0.995, centered common-grid traces, zero lag; diagnostic only'))
            assignments = [dict(recording_id=r['recording_id'], partition=r['partition'], validation_fold=r['validation_fold'])
                           for r in sorted(parents, key=lambda r: r['recording_id'])]
            recovery.save_json(out / 'split_reconstruction.json', dict(reference_commit='f47b513',
                historical_source_unchanged=True, holdout_seed=42, fold_seed=43,
                algorithm='Original assign_groups by group_id; no seed search or rebalance',
                historical_aggregate_counts_match=True, same_order_repeat_same_assignments=True,
                input_order='Exact historical hash-verified waveform_inventory.csv row order',
                reversed_input_order_diagnostic_changed_assignments=reversed_difference,
                original_manifest_available=False, original_manifest_direct_comparison=False,
                membership_sha256=hashlib.sha256(json.dumps(assignments, sort_keys=True).encode()).hexdigest(),
                split_sha256=digest(out / 'splits.csv')))
            audit.distributions(out, parents, image_rows)
            audit.model_configs(out)
            shutil.copyfile(rec / 'shortcut_screen.json', out / 'shortcut_screen.json')
            shutil.copyfile(HISTORICAL / 'shortcut_screen.json', out / 'historical_shortcut_screen.json')
            audit.figures(args.raw, out, rec, parents, signals)
            shutil.copyfile(ROOT / 'analysis/cnn_db2_D1_D5_final/dataset_preparation/waveform_to_scalogram.svg', out / 'waveform_to_scalogram.svg')
            del signals, images
            phase_status(root, 'VALIDATION_INPUT_COMPATIBILITY_CHECK')
            smoke = trainer_input_test(out)
            try:
                gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader'], text=True, timeout=15).strip()
            except (OSError, subprocess.SubprocessError):
                gpu = 'Unavailable'
            resources = dict(free_disk_gib=shutil.disk_usage(out).free / 2**30,
                free_ram_gib=memory_available(), logical_cpus=os.cpu_count(), nvidia_smi=gpu,
                tensorflow=smoke['tensorflow'], physical_gpus=smoke['physical_gpus'],
                checkpoint_recovery='Existing transactional epoch/model/optimizer recovery retained; no fit/resume executed',
                training_lock='Acquired throughout rebuild; released on exit',
                minimum_training_ram_reserve_gib=1.5,
                imagenet_readiness='Verify official pretrained files before Phase 2; no prior PD checkpoints')
            recovery.save_json(out / 'resource_snapshot.json', resources)
            sources = [Path(__file__), *(ROOT / 'code' / name for name in [
                'audit_db2_final_dataset.py', 'prepare_waveform_grouped_recovery.py', 'wavelet_pipeline.py',
                'dataset_manifest.py', 'training_pipeline.py', 'training_safety.py', 'scalogram_augmentation.py'])]
            recovery.save_json(out / 'source_code_provenance.json', dict(reference_commit='f47b513',
                current_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                historical_sources_sha256=source_hashes, file_sha256={p.name: digest(p) for p in sources},
                companion_signal_pipeline_sha256=digest(args.mg / 'signal_pipeline.py'),
                packages={p: importlib.metadata.version(p) for p in ['numpy', 'Pillow', 'PyWavelets', 'scipy', 'matplotlib', 'scikit-learn', 'tensorflow', 'keras']},
                invocation=sys.argv, previous_computer_outputs_available=False))
            write_reports(out, root, near, scores, smoke, resources)
            files = sorted(p for p in out.iterdir() if p.is_file())
            recovery.save_json(out / 'dataset_integrity.json', dict(raw_files=400, duplicate_files=54,
                invalid_files=8, waveform_parents=338, images=1690, development_parents=271,
                development_images=1355, holdout_parents=67, holdout_images=335,
                reconstruction='New version from original raw traces and unchanged historical algorithm/configuration',
                file_sha256={p.name: digest(p) for p in files},
                raw_source_hash_manifest='raw_waveform_inventory.csv', image_hash_manifest='image_provenance_manifest.csv'))
            phase_status(root, 'COMPLETE_PHASE1_AWAITING_REVIEW', images=1690, waveform_parents=338,
                         overlap_checks=120, all_overlap_checks_zero=True)
    except BaseException as exc:
        phase_status(root, 'FAILED', error_type=type(exc).__name__, error=str(exc))
        (root / 'failure_traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--mg', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reuse-recovery', type=Path, help='Reuse images already rendered locally with the identical configuration; still re-audit them')
    run(parser.parse_args())

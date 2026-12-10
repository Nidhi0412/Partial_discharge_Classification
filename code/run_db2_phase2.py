"""Prepare, preflight and supervise the approved corrected CNN training sequence."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from dataset_manifest import assign_groups, digest, load_splits, write_csv
from training_safety import atomic_json, check_resources, configure_runtime, memory_available, training_lock

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / 'analysis/cnn_db2_D1_D5_final/local_rebuild_20261209_v3/dataset_preparation'
SPLIT_SHA = '4ec6f1aaf5040a811c80f74f60f27e6bf50d4a35a6b334f33588d5781f2dae09'
REFERENCES = {
    'small_cnn': 'baselines_20261105_01/small_cnn_cv',
    'mobilenetv3_small_frozen': 'baselines_20261105_01/mobilenet_v3_small_head_cv',
    'mobilenetv3_small_finetuned': 'baselines_20261105_01/mobilenet_v3_small_finetune_cv',
    'vgg16': 'primary_png_20261104_01/vgg16_cv',
    'resnet50_head': 'resnet50_corrected_20261105_01/resnet50_head_cv',
    'resnet50_corrected': 'resnet50_corrected_20261105_01/resnet50_finetune_cv',
}
INITIAL = {'mobilenetv3_small_finetuned': 'mobilenetv3_small_frozen', 'resnet50_corrected': 'resnet50_head'}
PRIMARY = [k for k in REFERENCES if k != 'resnet50_head']
CLI_KEYS = ['image_size', 'batch_size', 'epochs', 'learning_rate', 'dropout', 'l2', 'patience',
    'seed', 'time_shift', 'training_profile', 'preprocessing_profile', 'resize_interpolation',
    'augmentation_profile', 'row_mask_fraction', 'column_mask_fraction', 'image_shift_fraction',
    'image_stretch_fraction', 'pixel_noise_std', 'augmentation_samples_per_class',
    'backbone_trainable_layers', 'lr_reduce_factor', 'lr_min', 'cpu_threads', 'data_threads',
    'prefetch_batches', 'min_free_ram_gb', 'min_free_disk_gb']
SOURCE_FILES = ['run_db2_phase2.py', 'training_pipeline.py', 'training_safety.py',
    'dataset_manifest.py', 'legacy_augmentation.py', 'scalogram_augmentation.py', 'training_artifacts.py']


def now():
    return datetime.now(timezone.utc).isoformat()


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def setup_environment():
    os.environ['KERAS_HOME'] = str(ROOT / 'runtime_cache/keras')
    os.environ['MPLCONFIGDIR'] = str(ROOT / 'runtime_cache/matplotlib')
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['PYTHONUNBUFFERED'] = '1'


def verify_plan(batch):
    plan = json.loads((batch / 'plan.json').read_text())
    if digest(PREP / 'splits.csv') != SPLIT_SHA:
        raise ValueError('Frozen Phase 1 split changed')
    for name, expected in plan['source_sha256'].items():
        if digest(ROOT / 'code' / name) != expected:
            raise ValueError(f'Source changed after configuration freeze: {name}')
    for name, expected in plan['dataset_sha256'].items():
        if digest(PREP / name) != expected:
            raise ValueError(f'Dataset evidence changed: {name}')
    return plan


def prepare(batch):
    batch.mkdir(parents=True, exist_ok=False)
    for folder in ['configurations', 'splits', 'runs', 'logs', 'provenance', 'preflight', 'predictions', 'tables', 'figures']:
        (batch / folder).mkdir()
    assert digest(PREP / 'splits.csv') == SPLIT_SHA
    rows, split = load_splits(PREP / 'splits.csv')
    provenance = {r['image_id']: r for r in read_csv(PREP / 'image_provenance_manifest.csv')}
    dev = [r for r in rows if r['fold'] == '1' and r['partition'] != 'test']
    assign = assign_groups(dev, [.8, .2], 142, 'group_id')
    final_rows = [dict(r, fold='final', partition='train' if assign[r['group_id']] == 0 else 'validation') for r in dev]
    keys = ['recording_id', 'source_csv_sha256', 'ch1_sha256', 'common_grid_sha256', 'group_id', 'image_id', 'image_sha256', 'decoded_pixel_sha256']
    final_checks = {}
    for key in keys:
        sets = [{provenance[r['image_id']][key] for r in final_rows if r['partition'] == part} for part in ['train', 'validation']]
        final_checks[key] = len(sets[0] & sets[1])
    assert not any(final_checks.values())
    write_csv(batch / 'splits/final_fit_membership.csv', final_rows, list(final_rows[0]))
    configs = {}
    # Long provenance IDs plus the nested repository exceed Windows MAX_PATH.
    # Store fit artifacts at a short workspace path; keep plans/reports in the study.
    run_root = ROOT.parents[1] / ('pd2_' + batch.name.removeprefix('phase2_'))
    run_root.mkdir(exist_ok=False)
    atomic_json(batch / 'runs/LOCAL_STORAGE.json', dict(path=str(run_root),
        reason='Windows MAX_PATH when saving augmentation examples with full source identities; storage-only compatibility change'))
    comparison = []
    for model, reference in REFERENCES.items():
        reference_path = ROOT / 'runs' / reference / 'run_config.json'
        old = json.loads(reference_path.read_text())
        config = {key: old.get(key, 'unit_scale' if key == 'preprocessing_profile' else 20)
                  for key in CLI_KEYS if key in old or key in {'preprocessing_profile', 'backbone_trainable_layers'}}
        config.update(model_type=old['model_type'], weights=old['weights'],
                      augment=old['augment'], fine_tuning=old['fine_tuning'],
                      legacy_h5_export=old['legacy_h5_export'])
        configs[model] = config
        atomic_json(batch / 'configurations' / f'{model}.json', config)
        comparison.append(dict(model=model, previous_executed_configuration=json.dumps(old, sort_keys=True),
            new_proposed_configuration=json.dumps(config, sort_keys=True),
            changed_parameters='Dataset/split paths, current-study warm-start paths and short local run-artifact storage; runtime/environment recorded separately',
            reason='Corrected waveform grouping; fresh initialization; short storage prevents Windows MAX_PATH without changing augmentation or identifiers',
            reference_run_config=reference_path.relative_to(ROOT).as_posix(), reference_sha256=digest(reference_path)))
    write_csv(batch / 'configurations/model_configuration_comparison.csv', comparison, list(comparison[0]))
    jobs = []
    for command in ['cv', 'final-fit']:
        for model in REFERENCES:
            stage = 'cv' if command == 'cv' else 'final'
            jobs.append(dict(id=f'{model}_{stage}', model=model, command=command, stage=stage,
                run_dir=str(run_root / model / stage),
                initial_run=str(run_root / INITIAL[model] / stage) if model in INITIAL else None))
    for model in PRIMARY:
        jobs.append(dict(id=f'{model}_holdout', model=model, command='evaluate',
            run_dir=str(run_root / model / 'final')))
    plan = dict(created_utc=now(), approval='User: now we can start phase -2 right; approval accepted for Phase 2 execution',
        dataset_preparation=str(PREP), splits=str(PREP / 'splits.csv'), split_sha256=SPLIT_SHA,
        configs=configs, jobs=jobs, primary_models=PRIMARY, run_storage_root=str(run_root),
        seed_policy='CV effective seeds 43..47 (base seed 42 plus fold); final fit seed 42; final membership seed 142',
        final_fit_policy='Original 80/20 grouped development-only validation; same frozen membership for all models/stages',
        final_fit_counts={part:dict(images=sum(r['partition'] == part for r in final_rows),
            waveforms=len({r['recording_id'] for r in final_rows if r['partition'] == part})) for part in ['train', 'validation']},
        final_fit_leakage_checks=final_checks,
        final_fit_membership_sha256=digest(batch / 'splits/final_fit_membership.csv'),
        holdout_policy='All five configurations evaluated once after all CV/final fits complete; threshold >=0.5; mean exactly D1-D5',
        statistical_policy=dict(bootstrap_draws=5000, seed=42, confidence=.95, resampling_unit='waveform group',
            ece='10 equal-width predicted-class confidence bins [0.5,1]', paired_test='Waveform exact McNemar; Holm across ten model pairs'),
        source_sha256={name:digest(ROOT / 'code' / name) for name in SOURCE_FILES},
        dataset_sha256={name:digest(PREP / name) for name in ['splits.csv', 'split_config.json',
            'image_provenance_manifest.csv', 'preprocessing_config.json', 'dataset_integrity.json']})
    atomic_json(batch / 'plan.json', plan)
    atomic_json(batch / 'queue_status.json', dict(status='PREPARED', updated_utc=now(), cnn_training_started=False))
    print(json.dumps(dict(batch=str(batch), jobs=len(jobs), final_fit_counts=plan['final_fit_counts']), indent=2))


def preflight(batch):
    plan = verify_plan(batch)
    from prepare_imagenet_weights import prepare as prepare_weights, constants, md5
    weights = prepare_weights()
    app = Path(sys.prefix) / 'Lib/site-packages/keras/src/applications'
    mobile = constants(app / 'mobilenet_v3.py')
    filename = 'weights_mobilenet_v3_small_224_1.0_float_no_top_v2.h5'
    path = ROOT / 'runtime_cache/keras/models' / filename
    expected = mobile['WEIGHTS_HASHES']['small_224_1.0_float'][1]
    assert md5(path) == expected, 'MobileNet ImageNet weight hash mismatch'
    weights.append(dict(path=str(path), md5=expected, sha256=digest(path), origin=mobile['BASE_WEIGHT_PATH'] + filename))
    atomic_json(batch / 'preflight/imagenet_weights.json', weights)
    import tensorflow as tf
    import numpy as np
    from training_pipeline import build_model, configure_loaded_backbone, make_dataset
    from training_safety import recovery_callback, snapshot_path
    configure_runtime(tf, dict(cpu_threads=4))
    rows, _ = load_splits(plan['splits'])
    architecture_rows = []
    for model, cfg in plan['configs'].items():
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        # Fine stages use fresh ImageNet head topology then the exact loaded-backbone selector.
        config = dict(cfg, fine_tuning=False) if model in INITIAL else cfg
        net = build_model(cfg['model_type'], config)
        if model in INITIAL:
            configure_loaded_backbone(tf, net, cfg['model_type'], cfg['backbone_trainable_layers'], cfg['learning_rate'])
        total = int(net.count_params())
        trainable = sum(int(np.prod(v.shape)) for v in net.trainable_weights)
        record = dict(model=model, total_parameters=total, trainable_parameters=trainable,
            non_trainable_parameters=total-trainable, top_level_layers=len(net.layers),
            optimizer=type(net.optimizer).__name__, loss=net.loss)
        if cfg['model_type'] in {'mobilenet_v3_small', 'resnet50'}:
            layers = net.get_layer('MobileNetV3Small').layers if cfg['model_type'] == 'mobilenet_v3_small' else net.layers[:net.layers.index(net.get_layer('p_teflon'))]
            current = [dict(name=l.name, trainable=l.trainable, weights=len(l.weights), layer_type=type(l).__name__) for l in layers]
            reference_path = ROOT / 'runs' / REFERENCES[model] / 'fold_1/backbone_trainable_layers.json'
            if reference_path.exists():
                previous = json.loads(reference_path.read_text())
            else:
                # Earlier frozen MobileNet runs saved flags in architecture.json only.
                reference = json.loads((reference_path.parent / 'architecture.json').read_text())
                old_layers = reference['config']['layers']
                if cfg['model_type'] == 'mobilenet_v3_small':
                    old_layers = next(l for l in old_layers if l['config']['name'] == 'MobileNetV3Small')['config']['layers']
                old_flags = {l['config']['name']: l['config']['trainable'] for l in old_layers if 'trainable' in l['config']}
                previous = [dict(name=l['name'], trainable=old_flags[l['name']], weights=l['weights']) for l in current if l['weights']]
            assert [(l['name'], l['trainable']) for l in current if l['weights']] == [(l['name'], l['trainable']) for l in previous if l['weights']], model
            assert all(not l.trainable for l in layers if isinstance(l, tf.keras.layers.BatchNormalization))
            atomic_json(batch / 'configurations' / f'{model}_trainable_layers.json', current)
            record['executed_backbone_trainability_matched'] = True
        else:
            reference = json.loads((ROOT / 'runs' / REFERENCES[model] / 'fold_1/architecture.json').read_text())
            old_layers = reference['config']['layers']
            current = json.loads(net.to_json())['config']['layers']
            def signature(layers):
                return [(l['class_name'], {k:l['config'].get(k) for k in ['filters', 'kernel_size', 'units', 'activation', 'rate', 'trainable', 'kernel_regularizer']}) for l in layers]
            assert signature(current) == signature(old_layers), model
            record['executed_backbone_trainability_matched'] = True
        architecture_rows.append(record)
        del net
        gc.collect()
    write_csv(batch / 'configurations/architecture_parameter_counts.csv', architecture_rows, list(architecture_rows[0]))
    # Real development images: verify a committed optimizer checkpoint reload and continuation.
    tf.keras.backend.clear_session()
    cfg = dict(plan['configs']['small_cnn'], epochs=2, augment=False)
    sample = {}
    for part in ['train', 'validation']:
        available = [r for r in rows if r['fold'] == '1' and r['partition'] == part]
        parent_ids = {next(r['recording_id'] for r in available if r['material'] == label) for label in ['Nomex', 'Teflon']}
        sample[part] = [r for r in available if r['recording_id'] in parent_ids]
    train, _ = make_dataset(sample['train'], cfg, training=True)
    val, _ = make_dataset(sample['validation'], cfg, training=False)
    dest = batch / 'preflight/checkpoint_recovery'
    dest.mkdir()
    tf.keras.utils.set_random_seed(42)
    net = build_model('small_cnn', cfg)
    callback = recovery_callback(tf, dest, cfg)
    net.fit(train, validation_data=val, epochs=1, callbacks=[callback], verbose=2)
    state = json.loads((dest / 'recovery_state.json').read_text())
    iterations = int(net.optimizer.iterations.numpy())
    del net
    tf.keras.backend.clear_session()
    net = tf.keras.models.load_model(snapshot_path(dest, state['latest_file']))
    assert int(net.optimizer.iterations.numpy()) == iterations
    continued = recovery_callback(tf, dest, cfg, state)
    net.fit(train, validation_data=val, initial_epoch=1, epochs=2, callbacks=[continued], verbose=2)
    assert continued.state['completed_epochs'] == 2
    assert int(net.optimizer.iterations.numpy()) > iterations
    del net
    gc.collect()
    # Exercise the actual augmentation exports at the shorter storage location.
    augmented_cfg = dict(plan['configs']['small_cnn'],
        augmentation_export_dir=str(Path(plan['run_storage_root']) / 'preflight_examples'),
        augmentation_ledger_dir=str(Path(plan['run_storage_root']) / 'preflight_ledger'))
    augmented, _ = make_dataset(sample['train'], augmented_cfg, training=True)
    next(iter(augmented))
    export_files = list((Path(plan['run_storage_root']) / 'preflight_examples').rglob('*.json'))
    assert export_files, 'Training augmentation examples were not exported'
    maximum_export_path = max(len(str(Path(j['run_dir']) / 'fold_5/augmented_samples/Teflon' / (r['image_id'] + '_augmented.npy')))
        for j in plan['jobs'] if j['command'] == 'cv' for r in sample['train'])
    assert maximum_export_path < 250, 'Run artifact path remains too long for Windows'
    result = dict(passed=True, updated_utc=now(), tensorflow=tf.__version__, physical_gpus=[d.name for d in tf.config.list_physical_devices('GPU')],
        resources=check_resources(dict(min_free_ram_gb=1.5, min_free_disk_gb=5), batch),
        checkpoint_optimizer_reloaded_and_continued=True, preflight_epochs=2,
        preflight_only_development_images=True, preflight_weights_reused_for_primary=False,
        real_augmentation_exports_passed=True, maximum_example_path_characters=maximum_export_path,
        training_image_ids=[r['image_id'] for r in sample['train']], validation_image_ids=[r['image_id'] for r in sample['validation']],
        architecture_parameter_counts=architecture_rows, holdout_scored=False)
    atomic_json(batch / 'preflight/preflight.json', result)
    atomic_json(batch / 'queue_status.json', dict(status='PREFLIGHT_PASSED', updated_utc=now(), cnn_primary_training_started=False))
    print(json.dumps(result, indent=2))


def command_for(job, plan):
    run = Path(job['run_dir'])
    base = [sys.executable, '-u', str(ROOT / 'code/training_pipeline.py')]
    if job['command'] == 'evaluate':
        return base + ['evaluate', '--run-dir', str(run), '--splits', plan['splits'], '--bootstrap', '5000']
    if (run / 'run_config.json').exists():
        return base + ['resume', '--run-dir', str(run)]
    cfg = plan['configs'][job['model']]
    command = base + [job['command'], '--model', cfg['model_type'], '--splits', plan['splits'], '--output-dir', str(run)]
    for key in CLI_KEYS:
        if key in cfg:
            command += ['--' + key.replace('_', '-'), str(cfg[key])]
    command += ['--weights', 'imagenet' if cfg['weights'] else 'none']
    for key in ['augment', 'legacy_h5_export']:
        command += ['--' + ('' if cfg[key] else 'no-') + key.replace('_', '-')]
    if not cfg['fine_tuning']:
        command += ['--freeze-backbone']
    if job.get('initial_run'):
        command += ['--initial-cv-run' if job['command'] == 'cv' else '--initial-final-run', job['initial_run']]
    return command


def complete(job):
    directory = Path(job['run_dir'])
    if job['command'] == 'evaluate':
        directory /= 'holdout_evaluation'
    status = directory / 'status.json'
    return status.exists() and json.loads(status.read_text()).get('status') == 'COMPLETE'


def validate_outputs(job, plan, batch):
    run = Path(job['run_dir'])
    if job['command'] in {'cv', 'evaluate'}:
        file = run / ('oof_predictions.csv' if job['command'] == 'cv' else 'holdout_evaluation/predictions.csv')
        rows = read_csv(file)
        assert len(rows) == (1355 if job['command'] == 'cv' else 335)
        assert len({r['image_id'] for r in rows}) == len(rows)
        grouped = defaultdict(list)
        provenance = {r['image_id']: r for r in read_csv(PREP / 'image_provenance_manifest.csv')}
        for row in rows:
            source = provenance[row['image_id']]
            assert source['partition'] == ('development' if job['command'] == 'cv' else 'holdout')
            assert row['recording_id'] == source['recording_id'] and row['split_sha256'] == SPLIT_SHA
            grouped[row['recording_id']].append(source)
        assert len(grouped) == (271 if job['command'] == 'cv' else 67)
        assert all(sorted(int(r['true_dwt_level']) for r in group) == [1,2,3,4,5] for group in grouped.values())
    else:
        frozen = read_csv(batch / 'splits/final_fit_membership.csv')
        for part in ['train', 'validation']:
            actual = read_csv(run / f'effective_{part}.csv')
            assert {r['image_id'] for r in actual} == {r['image_id'] for r in frozen if r['partition'] == part}
        ckpt = json.loads((run / 'final_checkpoint.json').read_text())
        assert digest(ckpt['path']) == ckpt['sha256']


def supervise(batch):
    plan = verify_plan(batch)
    assert json.loads((batch / 'preflight/preflight.json').read_text())['passed']
    def status(value, **extra):
        atomic_json(batch / 'queue_status.json', dict(status=value, updated_utc=now(), supervisor_pid=os.getpid(), **extra))
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        with training_lock(batch / 'supervisor.lock'):
            for job in plan['jobs']:
                verify_plan(batch)
                if complete(job):
                    validate_outputs(job, plan, batch)
                    continue
                if job['command'] == 'evaluate' and not (batch / 'provenance/final_checkpoints_frozen.json').exists():
                    assert all(complete(j) for j in plan['jobs'] if j['command'] != 'evaluate')
                    checkpoints = {name:json.loads((Path(plan['run_storage_root']) / name / 'final/final_checkpoint.json').read_text()) for name in PRIMARY}
                    atomic_json(batch / 'provenance/final_checkpoints_frozen.json', dict(frozen_utc=now(), checkpoints=checkpoints,
                        policy=plan['holdout_policy'], final_fit_membership_sha256=plan['final_fit_membership_sha256']))
                for attempt in range(1, 7):
                    waiting = time.monotonic()
                    while memory_available() < 3.0:
                        status('WAITING_FOR_RAM', job=job['id'], available_ram_gib=memory_available(), launch_reserve_gib=3.0)
                        if time.monotonic() - waiting > 12*3600:
                            raise RuntimeError('Insufficient startup RAM for 12 hours; checkpoints retained')
                        time.sleep(15)
                    command = command_for(job, plan)
                    log = batch / 'logs' / f"{job['id']}_{int(time.time())}.log"
                    with log.open('x', encoding='utf-8') as stream:
                        launched = time.time()
                        child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                        while child.poll() is None:
                            status('RUNNING', job=job['id'], child_pid=child.pid, log=str(log), attempt=attempt,
                                available_ram_gib=memory_available(), completed_jobs=sum(complete(j) for j in plan['jobs']), total_jobs=len(plan['jobs']))
                            failure_marker = Path(job['run_dir']) / 'failure.json'
                            if failure_marker.exists() and failure_marker.stat().st_mtime >= launched:
                                # TF input workers can outlive a raised Python exception.
                                # Terminate only this supervisor's failed child tree.
                                if os.name == 'nt':
                                    subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], capture_output=True)
                                else:
                                    child.terminate()
                                child.wait(timeout=30)
                                break
                            time.sleep(5)
                    if child.returncode == 0 and complete(job):
                        validate_outputs(job, plan, batch)
                        break
                    failure_path = Path(job['run_dir']) / 'failure.json'
                    failure = json.loads(failure_path.read_text()) if failure_path.exists() else {}
                    retry = job['command'] != 'evaluate' and failure.get('error_type') in {'ResourceLimitError', 'ResourceExhaustedError', 'MemoryError'}
                    if not retry or attempt == 6:
                        raise RuntimeError(f"{job['id']} failed; see {log}. {failure}")
                    status('RESOURCE_RETRY', job=job['id'], failure=failure)
                    time.sleep(15)
            status('TRAINING_AND_HOLDOUT_COMPLETE_REPORT_PACKAGE_PENDING', completed_jobs=len(plan['jobs']),
                   note='Training completion is separate from completion of the comprehensive manuscript results package.')
    except BaseException as exc:
        status('FAILED', error_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'preflight', 'run'])
    parser.add_argument('--batch', type=Path, required=True)
    args = parser.parse_args()
    setup_environment()
    batch = args.batch.resolve()
    try:
        {'prepare':prepare, 'preflight':preflight, 'run':supervise}[args.action](batch)
    except BaseException as exc:
        if args.action != 'prepare':
            atomic_json(batch / 'queue_status.json', dict(status='FAILED', updated_utc=now(),
                action=args.action, error_type=type(exc).__name__, message=str(exc)))
        raise

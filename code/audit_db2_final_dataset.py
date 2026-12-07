"""Verify the fixed Representation B dataset and export training-ready metadata."""

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

from dataset_manifest import SPLIT_FIELDS, digest, load_splits, write_csv
from prepare_waveform_grouped_recovery import CELLS, ROOT, prepare_parents, read_capture, save_json, write_rows
from training_safety import memory_available


PARTITION_COUNTS = dict(NP=(47, 38, 9), NF=(100, 80, 20), TP=(99, 79, 20), TF=(92, 74, 18))
FOLD_COUNTS = (54, 54, 54, 55, 54)
KEYS = ("recording_id", "source_csv_sha256", "ch1_sha256", "common_grid_sha256", "group_id",
        "image_id", "image_sha256", "decoded_pixel_sha256")
MODELS = {
    "Small CNN": ("baselines_20261105_01/small_cnn_cv",),
    "Frozen MobileNetV3-Small": ("baselines_20261105_01/mobilenet_v3_small_head_cv",),
    "Fine-tuned MobileNetV3-Small": ("baselines_20261105_01/mobilenet_v3_small_head_cv",
                                    "baselines_20261105_01/mobilenet_v3_small_finetune_cv"),
    "Fine-tuned VGG16": ("primary_png_20261104_01/vgg16_cv",),
    "Corrected fine-tuned ResNet50": ("resnet50_corrected_20261105_01/resnet50_head_cv",
                                     "resnet50_corrected_20261105_01/resnet50_finetune_cv"),
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def verify_parents(raw, mg, recovery, out):
    config = json.loads((recovery / "preprocessing.json").read_text(encoding="utf-8"))
    inventory = ROOT / "analysis/waveform_factorial/waveform_inventory.csv"
    if (digest(inventory) != config["raw_inventory_sha256"] or
            digest(mg / "signal_pipeline.py") != config["mg_signal_pipeline_sha256"]):
        raise ValueError("Recovery inventory or common-grid implementation hash changed")
    common, image = config["common_grid"], config["image"]
    assert common["analysis_window_s"] == [-1.5e-6, 2e-6]
    assert common["baseline_window_s"] == [-1e-6, -.5e-6]
    assert common["target_sample_rate_hz"] == 1250000000
    assert common["sampling_implementation"]["fir_taps"] == 81
    assert common["sampling_implementation"]["kaiser_beta"] == 8.6
    expected = dict(wavelets=["db2"], levels=list(range(1, 6)), decomposition_level=5,
                    cwt_wavelet="morl", scales=list(range(2, 128)), image_size=224,
                    representation="magnitude", normalization="per_image", colormap="jet",
                    denoising=False)
    assert all(image[key] == value for key, value in expected.items())
    sys.path.insert(0, str(mg))
    from signal_pipeline import common_sample

    parents, signals, audit = prepare_parents(raw, inventory, common, common_sample, out)
    (out / "raw_verification.csv").rename(out / "raw_waveform_inventory.csv")
    recorded = {r["source"]: r for r in read_csv(recovery / "raw_verification.csv")}
    assert len(audit) == len(recorded) == 400
    assert all(all(r[k] == recorded[r["source"]][k] for k in
                   ("source_sha256", "ch1_sha256", "status", "material", "electrode")) for r in audit)
    assert Counter(r["status"] for r in audit) == {"eligible": 338, "duplicate": 54, "invalid": 8}
    for cell, expected_status in {"NP": (47, 53, 0), "NF": (100, 0, 0),
                                  "TP": (99, 0, 1), "TF": (92, 1, 7)}.items():
        counts = Counter(r["status"] for r in audit if r["cell"] == cell)
        assert tuple(counts[k] for k in ("eligible", "duplicate", "invalid")) == expected_status
    previous = {r["recording_id"]: r for r in read_csv(recovery / "raw_manifest.csv")}
    split = {r["recording_id"]: r for r in read_csv(recovery / "grouped_split.csv")}
    assert len(previous) == len(split) == len(parents) == 338
    for row in parents:
        key = row["recording_id"]
        assert row["target_samples"] == 4375 and not row["session_id"] and not row["specimen_id"]
        assert all(row[k] == previous[key][k] for k in
                   ("group_id", "source_sha256", "ch1_sha256", "common_grid_sha256", "material", "electrode"))
        assert all(previous[key][k] == split[key][k] for k in
                   ("group_id", "material", "electrode", "cell", "partition", "validation_fold"))
        row.update(partition=split[key]["partition"], validation_fold=split[key]["validation_fold"])
    for cell, (all_count, dev, holdout) in PARTITION_COUNTS.items():
        counts = Counter(r["partition"] for r in parents if r["cell"] == cell)
        assert sum(counts.values()) == all_count and counts == {"development": dev, "holdout": holdout}
    assert [sum(r["validation_fold"] == str(i) for r in parents) for i in range(1, 6)] == list(FOLD_COUNTS)
    write_rows(out / "eligible_waveforms.csv", parents)
    write_rows(out / "excluded_waveforms.csv", [r for r in audit if r["status"] != "eligible"])
    write_rows(out / "duplicate_waveform_groups.csv", [r for r in audit if r["status"] == "duplicate"])
    shutil.copyfile(recovery / "preprocessing.json", out / "preprocessing_config.json")
    return parents, signals, config


def verify_images(raw, recovery, parents, out):
    by_id = {r["recording_id"]: r for r in parents}
    image_rows = []
    levels = defaultdict(list)
    config_hash = digest(recovery / "preprocessing.json")
    for row in read_csv(recovery / "image_manifest.csv"):
        if row["representation"] != "B":
            continue
        parent = by_id[row["recording_id"]]
        level = int(row["true_dwt_level"])
        assert row["wavelet"] == "db2" and level in range(1, 6)
        assert row["generation_config_sha256"] == config_hash
        assert np.isclose(float(row["cwt_input_dt_seconds"]), 8e-10 * 2**level, atol=0, rtol=1e-12)
        assert all(row[k] == parent[k] for k in
                   ("group_id", "source", "source_sha256", "material", "electrode", "partition", "validation_fold"))
        path = (recovery / row["image_path"]).resolve()
        assert path.is_relative_to(recovery) and digest(path) == row["image_sha256"]
        with Image.open(path) as img:
            assert img.mode == "RGB" and img.size == (224, 224) and img.format == "PNG"
            pixel_hash = hashlib.sha256(img.tobytes()).hexdigest()
        levels[parent["recording_id"]].append(level)
        image_rows.append(dict(**row, image_id=f"{parent['recording_id']}_D{level}",
                               decoded_pixel_sha256=pixel_hash,
                               source_csv_path=str(raw / parent["source"]),
                               source_csv_sha256=parent["source_sha256"], image_path_absolute=str(path),
                               cell=parent["cell"], label=int(parent["material"] == "Teflon"),
                               ch1_sha256=parent["ch1_sha256"],
                               common_grid_sha256=parent["common_grid_sha256"], session_id=""))
    assert len(image_rows) == len({r["image_id"] for r in image_rows}) == 1690
    assert set(levels) == set(by_id) and all(sorted(v) == list(range(1, 6)) for v in levels.values())
    write_rows(out / "image_provenance_manifest.csv", image_rows)
    return image_rows


def export_splits(images, out):
    rows, checks = [], {}
    for fold in range(1, 6):
        parts = defaultdict(list)
        for row in images:
            part = ("test" if row["partition"] == "holdout" else
                    "validation" if row["validation_fold"] == str(fold) else "train")
            new = dict(row, image_path=row["image_path_absolute"], fold=str(fold), partition=part)
            rows.append(new)
            parts[part].append(new)
        checks[str(fold)] = {}
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            checks[str(fold)][f"{left}_vs_{right}"] = {
                k: len({r[k] for r in parts[left]} & {r[k] for r in parts[right]}) for k in KEYS}
    assert not any(count for fold in checks.values() for pair in fold.values() for count in pair.values())
    write_csv(out / "splits.csv", rows, SPLIT_FIELDS)
    save_json(out / "split_config.json", dict(
        group_by="group_id", split_sha256=digest(out / "splits.csv"), folds=5,
        source_manifest_sha256=digest(out / "image_provenance_manifest.csv"), class_names=["Nomex", "Teflon"],
        note="Expanded fixed recovery assignments. No random reassignment. Paths are absolute and local."))
    actual, _ = load_splits(out / "splits.csv")
    assert len(actual) == 8450
    return checks


def near_screen(parents, signals):
    # Diagnostic only. Absolute cosine is tolerant to polarity but uses zero time lag.
    wave = np.stack([signals[r["recording_id"]][1] for r in parents])
    wave -= wave.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(wave, axis=1, keepdims=True)
    wave = np.divide(wave, norms, out=np.zeros_like(wave), where=norms > 0)
    sim = np.clip(np.abs(wave @ wave.T), 0, 1)
    evaluation = [(r["partition"], r["validation_fold"]) for r in parents]
    candidates = [dict(left_parent=parents[i]["recording_id"], right_parent=parents[j]["recording_id"],
                       absolute_cosine=float(sim[i, j]), same_material=parents[i]["material"] == parents[j]["material"])
                  for i, j in zip(*np.where(np.triu(sim >= .995, 1)), strict=True)
                  if evaluation[i] != evaluation[j]]
    return sorted(candidates, key=lambda r: -r["absolute_cosine"])


def distributions(out, parents, images):
    for key, filename in (("cell", "dataset_distribution"), ("material", "class_distribution"),
                          ("electrode", "electrode_distribution"), ("true_dwt_level", "detail_level_distribution")):
        counts = []
        for value in sorted({r[key] for r in images}):
            for part in ("development", "holdout"):
                part_rows = [r for r in images if r[key] == value and r["partition"] == part]
                counts.append({key: value, "partition": part, "images": len(part_rows),
                               "waveforms": len({r["recording_id"] for r in part_rows})})
        write_rows(out / f"{filename}.csv", counts)
    folds = []
    for fold in range(1, 6):
        for label in ("All", "Nomex", "Teflon"):
            dev = [r for r in parents if r["partition"] == "development"
                   and (label == "All" or label == r["material"])]
            val = sum(r["validation_fold"] == str(fold) for r in dev)
            folds.append(dict(fold=fold, material=label, training_waveforms=len(dev)-val,
                              validation_waveforms=val, training_images=5*(len(dev)-val),
                              validation_images=5*val))
    write_rows(out / "fold_distribution.csv", folds)
    write_rows(out / "holdout_distribution.csv", [
        dict(cell=cell, waveforms=count, images=count*5) for cell, (_, _, count) in PARTITION_COUNTS.items()])


def model_configs(out):
    rows = []
    for model, stages in MODELS.items():
        for stage in stages:
            path = ROOT / "runs" / stage / "run_config.json"
            history = json.loads(path.read_text(encoding="utf-8"))
            keys = ("model_type", "image_size", "batch_size", "epochs", "learning_rate", "dropout", "l2",
                    "patience", "weights", "fine_tuning", "training_profile", "preprocessing_profile",
                    "resize_interpolation", "augmentation_profile", "augmentation_parameters",
                    "seed", "backbone_trainable_layers", "lr_reduce_factor", "lr_min",
                    "cpu_threads", "data_threads", "min_free_ram_gb", "min_free_disk_gb")
            executed = {key: history[key] for key in keys if key in history}
            warm = bool(history.get("initial_cv_run"))
            executed["initialisation_stage"] = "November fold-local frozen stage" if warm else history.get("weights")
            proposed = dict(executed, initialisation_stage=(
                "Fresh corrected fold-local frozen stage" if warm else history.get("weights")))
            actual_l2 = 0 if model == "Fine-tuned VGG16" else executed.get("l2", 0)
            rows.append(dict(model=model, stage=path.parent.name,
                             previous_executed_configuration=json.dumps(executed),
                             new_proposed_configuration=json.dumps(proposed),
                             implemented_head_l2=actual_l2,
                             changes="Dataset and split; new stage path where applicable",
                             reason="Verified waveform grouping; all prior task checkpoints excluded",
                             reference_run_config=path.relative_to(ROOT).as_posix(), reference_sha256=digest(path)))
    write_rows(out / "model_configuration_comparison.csv", rows)


def figures(raw, out, recovery, parents, signals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 7, figsize=(17, 9), layout="constrained")
    for cell, ax in zip(CELLS, axes, strict=True):
        row = next(r for r in parents if r["cell"] == cell and r["partition"] == "development")
        t, x, _ = read_capture(raw / row["source"])
        tg, xg = signals[row["recording_id"]]
        ax[0].plot(t*1e6, x, lw=.5)
        ax[0].set(ylabel=f"{cell} (V)", title="Original CH1", xlabel="µs")
        ax[1].plot(tg*1e6, xg, lw=.5)
        ax[1].set(title="Common grid", xlabel="µs")
        for i in range(1, 6):
            ax[i+1].imshow(plt.imread(recovery / "images" / row["recording_id"] / f"D{i}.png"))
            ax[i+1].set_title(f"db2 D{i}")
            ax[i+1].axis("off")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"representative_waveforms_and_D1_D5.{ext}", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    labels, values = list(PARTITION_COUNTS), np.array(list(PARTITION_COUNTS.values()))
    ax.bar(labels, values[:, 1], label="Development")
    ax.bar(labels, values[:, 2], bottom=values[:, 1], label="Holdout")
    ax.set(ylabel="Distinct CH1 waveforms", title="Each waveform contributes five scalograms")
    ax.legend()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"dataset_distribution.{ext}", dpi=300)
    plt.close(fig)
    (out / "ASSET_GALLERY.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Dataset review</title><h1>Dataset review</h1>'
        '<figure><img width="1100" alt="Four development waveforms with D1–D5 scalograms" '
        'src="representative_waveforms_and_D1_D5.png"></figure><figure><img width="750" '
        'alt="Development and holdout waveform counts" src="dataset_distribution.png"></figure>',
        encoding="utf-8")


def resources(out):
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                                       "--format=csv,noheader"], text=True, timeout=15).strip()
    except (OSError, subprocess.SubprocessError):
        gpu = "Unavailable to nvidia-smi"
    save_json(out / "resource_snapshot.json", dict(
        free_disk_gib=shutil.disk_usage(out).free/2**30, free_ram_gib=memory_available(),
        logical_cpus=os.cpu_count(), nvidia_smi=gpu,
        native_runtime="TensorFlow 2.22 in the local Windows environment was previously CPU-only",
        checkpoint_recovery="Existing bounded resource checks, process lock and transactional epoch recovery retained",
        mobile_initial_weights="Verify cached official weights or download before Phase 2; no prior PD checkpoints"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT.parent/"Data for Classification/Data for Classification")
    parser.add_argument("--mg", type=Path, default=ROOT.parent/"mg-pd-robustness-study/study_workflow")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    recovery = ROOT / "analysis/cnn_waveform_grouped_recovery"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    parents, signals, _ = verify_parents(args.raw.resolve(), args.mg.resolve(), recovery, out)
    print("Verified all 400 raw files and 338 common-grid waveform identities.", flush=True)
    images = verify_images(args.raw.resolve(), recovery, parents, out)
    checks = export_splits(images, out)
    near = near_screen(parents, signals)
    if near:
        write_rows(out / "near_similarity_candidates.csv", near)
    save_json(out / "leakage_verification.json", dict(
        passed=True, pairs=checks, each_parent_has_five_images=True, fixed_assignments_reused=True,
        legacy_loader_passed=True, augmentation_materialized=False, near_candidate_count=len(near),
        near_screen="Absolute cosine >= 0.995, common-grid centered waveforms, zero lag; diagnostic only"))
    shutil.copyfile(recovery / "shortcut_screen.json", out / "shortcut_screen.json")
    distributions(out, parents, images)
    model_configs(out)
    sources = [Path(__file__), *(ROOT/"code"/name for name in (
        "prepare_waveform_grouped_recovery.py", "wavelet_pipeline.py", "dataset_manifest.py",
        "training_pipeline.py", "training_safety.py", "scalogram_augmentation.py", "train_corrected_resnet50.py"))]
    save_json(out / "source_code_provenance.json", dict(
        recovery_commit="f47b513", local_file_sha256={p.name: digest(p) for p in sources},
        companion_signal_pipeline_sha256=digest(args.mg/"signal_pipeline.py")))
    save_json(out / "dataset_integrity.json", dict(
        raw_files=400, duplicate_files=54, invalid_files=8, waveform_parents=len(parents), images=len(images),
        rebased_storage="Original verified Representation B PNGs reused in place",
        sha256={name: digest(out / name) for name in ("raw_waveform_inventory.csv", "eligible_waveforms.csv",
                "image_provenance_manifest.csv", "splits.csv", "split_config.json", "preprocessing_config.json")}))
    resources(out)
    figures(args.raw.resolve(), out, recovery, parents, signals)
    print("Phase 1 data checks and report assets completed.", flush=True)


if __name__ == "__main__":
    main()

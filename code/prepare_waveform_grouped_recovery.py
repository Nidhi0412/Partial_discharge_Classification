"""Build and audit common-grid scalograms before any CNN training."""

import argparse
import csv
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from dataset_manifest import assign_groups, digest, write_csv
from wavelet_pipeline import DEFAULT_CONFIG, image_from_values, read_signal, transform

ROOT = Path(__file__).resolve().parents[1]
CELLS = dict(NP=("NN100sig", "Nomex", "Pointed"), NF=("NF100sig", "Nomex", "Flat"),
             TP=("TN100sig", "Teflon", "Pointed"), TF=("TF100sig", "Teflon", "Flat"))
VIEWS = {"A": (1, 2, 3, 4), "B": (1, 2, 3, 4, 5), "C": (0,)}


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_capture(path):
    with path.open(encoding="utf-8-sig") as stream:
        header = next(i for i, line in enumerate(stream, 1)
                      if line.strip().upper().startswith("TIME,CH1,"))
    return read_signal(path, skiprows=header)


def write_rows(path, rows):
    write_csv(path, rows, list(rows[0]))


def prepare_parents(raw, inventory, config, common_sample, out):
    with inventory.open(newline="", encoding="utf-8") as stream:
        audit = list(csv.DictReader(stream))
    sources = {p.relative_to(raw).as_posix() for folder, _, _ in CELLS.values()
               for p in (raw / folder).glob("*.csv")}
    if sources != {r["source"] for r in audit} or len(sources) != len(audit):
        raise ValueError("Raw inventory membership changed")
    retained, signals, verification = [], {}, []
    hashes = {}
    for row in audit:
        path = raw / row["source"]
        folder, material, electrode = CELLS[row["cell"]]
        if path.parent != raw / folder:
            raise ValueError(f"Source folder disagrees with inventory: {path}")
        raw_sha = digest(path)
        item = dict(source=row["source"], cell=row["cell"], material=material, electrode=electrode,
                    source_sha256=raw_sha, ch1_sha256="", dt_seconds="", status="", reason="")
        try:
            t, x, dt = read_capture(path)
        except (ValueError, StopIteration) as exc:
            if not row["exclusion"]:
                raise
            item.update(status="invalid", reason=row["exclusion"])
            verification.append(item)
            continue
        x[x == 0] = 0.
        sha = hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()
        if (row["exclusion"] or sha != row["ch1_sha256"] or len(x) != int(row["samples"])
                or not np.isclose(dt, float(row["dt_seconds"]), atol=1e-15, rtol=0)):
            raise ValueError(f"Audited waveform contents or timing changed: {path}")
        previous = hashes.setdefault(sha, row)
        if previous["cell"] != row["cell"] or (previous is not row and
                                                row["duplicate_of"] != previous["source"]):
            raise ValueError(f"Unexpected duplicate relationship: {path}")
        item.update(ch1_sha256=sha, dt_seconds=dt)
        verification.append(item)
        if row["duplicate_of"]:
            item.update(status="duplicate", reason=row["duplicate_of"])
            continue
        try:
            timeline, common, metadata = common_sample(t, x, config)
        except ValueError as exc:
            item.update(status="common_grid_excluded", reason=str(exc))
            continue
        item["status"] = "eligible"
        parent_hash = hashlib.sha256(common.astype("<f8").tobytes()).hexdigest()
        parent = dict(**item, recording_id=sha, group_id=parent_hash, session_id="", specimen_id="",
                      common_grid_sha256=parent_hash, **metadata,
                      baseline_rms=float(np.sqrt(np.mean(common[(timeline >= -1e-6) &
                                                               (timeline < -5e-7)]**2))),
                      source_start_s=float(t[0]), source_samples=len(t))
        retained.append(parent)
        signals[sha] = (timeline, common)
    write_rows(out / "raw_verification.csv", verification)
    return retained, signals, verification


def partition(parents):
    assignment = assign_groups(parents, [.8, .2], 42, group_by="group_id")
    dev = [r for r in parents if assignment[r["group_id"]] == 0]
    folds = assign_groups(dev, [1]*5, 43, group_by="group_id")
    for row in parents:
        row["partition"] = "development" if assignment[row["group_id"]] == 0 else "holdout"
        row["validation_fold"] = folds[row["group_id"]] + 1 if row["partition"] == "development" else ""


def render(out, parents, signals, image_config):
    import pywt
    from concurrent.futures import ThreadPoolExecutor

    settings_hash = digest(out / "preprocessing.json")

    def render_parent(parent):
        key = parent["recording_id"]
        _, signal = signals[key]
        dt = 1 / parent["target_fs_hz"]
        images = []
        for level in range(6):
            if level:
                values, _, meta = transform(signal, dt, "db2", level, image_config)
                low, high = meta["normalization_min"], meta["normalization_max"]
            else:
                scales = image_config["scales"]
                coeff, _ = pywt.cwt(signal, scales, "morl", sampling_period=dt)
                magnitude = np.abs(coeff)
                low, high = float(magnitude.min()), float(magnitude.max())
                values = (magnitude-low)/(high-low) if high > low else np.zeros_like(magnitude)
            rel = Path("images") / key / f"{'D'+str(level) if level else 'direct'}.png"
            path = out / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            image_from_values(values, image_config).save(path)
            image_sha = digest(path)
            for rep, levels in VIEWS.items():
                if level in levels:
                    images.append(dict(representation=rep, image_path=rel.as_posix(), image_sha256=image_sha,
                                       recording_id=key, group_id=parent["group_id"], source=parent["source"],
                                       source_sha256=parent["source_sha256"], material=parent["material"],
                                       electrode=parent["electrode"], partition=parent["partition"],
                                       validation_fold=parent["validation_fold"],
                                       wavelet="db2" if level else "", true_dwt_level=level or "",
                                       cwt_input_dt_seconds=dt * 2**level, normalization_min=low,
                                       normalization_max=high, generation_config_sha256=settings_hash))
        return images

    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, derived in enumerate(pool.map(render_parent, parents), 1):
            rows.extend(derived)
            if i % 50 == 0:
                print(f"Rendered {i}/{len(parents)} parents", flush=True)
    write_rows(out / "image_manifest.csv", rows)
    return rows


def verify(parents, images):
    boundaries = {}
    for fold in range(6):
        train = {r["recording_id"] for r in parents if r["partition"] == "development"
                 and r["validation_fold"] != fold}
        test = {r["recording_id"] for r in parents if
                (r["validation_fold"] == fold if fold else r["partition"] == "holdout")}
        checks = {}
        for name, rows in (("source_sha256", parents), ("ch1_sha256", parents),
                           ("group_id", parents), ("image_sha256", images)):
            left = {r[name] for r in rows if r["recording_id"] in train}
            right = {r[name] for r in rows if r["recording_id"] in test}
            checks[name] = len(left & right)
        boundaries["holdout" if not fold else f"fold_{fold}"] = dict(
            train_parents=len(train), evaluation_parents=len(test),
            overlaps=dict(recording_id=len(train & test), **checks))
    lookup = {r["recording_id"]: r for r in parents}
    consistent = all((r["partition"], r["validation_fold"], r["group_id"]) ==
                     tuple(lookup[r["recording_id"]][k] for k in ("partition", "validation_fold", "group_id"))
                     for r in images)
    complete = Counter((r["recording_id"], r["representation"]) for r in images) == {
        (p["recording_id"], rep): len(levels) for p in parents for rep, levels in VIEWS.items()}
    return dict(passed=consistent and complete and
                all(not any(v["overlaps"].values()) for v in boundaries.values()),
                all_children_follow_parent=consistent, representation_counts_complete=complete,
                boundaries=boundaries)


def shortcuts(out, parents, images):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    dev = [r for r in parents if r["partition"] == "development"]
    render_bounds = {r["recording_id"]: r["normalization_max"] for r in images
                     if r["representation"] == "C"}
    views = {
        "acquisition_only": [[r["dt_seconds"]*1e9, r["source_start_s"]*1e6] for r in dev],
        "baseline_only": [[r["baseline_offset_removed_v"], r["baseline_rms"]] for r in dev],
        "rendering_bound_only": [[render_bounds[r["recording_id"]]] for r in dev],
    }
    y = np.array([int(r["material"] == "Teflon") for r in dev])
    fold_id = np.array([r["validation_fold"] for r in dev])
    scores = {}
    for name, features in views.items():
        x = np.array(features)
        yhat = np.empty_like(y)
        for i in range(1, 6):
            train = fold_id != i
            model = make_pipeline(StandardScaler(), LogisticRegression()).fit(x[train], y[train])
            yhat[~train] = model.predict(x[~train])
        scores[name] = float(balanced_accuracy_score(y, yhat))
    save_json(out / "shortcut_screen.json", dict(development_oof_balanced_accuracy=scores,
              note="Rendering bound is signal-derived. Scores flag separability; they do not establish a causal shortcut."))
    return scores


def report(out, parents, signals, audit, images, leakage, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for cell in CELLS:
        raw = [r for r in audit if r["cell"] == cell]
        cohort = [r for r in parents if r["cell"] == cell]
        record = dict(cell=cell, raw=len(raw), **Counter(r["status"] for r in raw))
        record.update(development=sum(r["partition"] == "development" for r in cohort),
                      holdout=sum(r["partition"] == "holdout" for r in cohort),
                      **{f"fold_{i}": sum(r["validation_fold"] == i for r in cohort) for i in range(1, 6)},
                      **{f"images_{rep}": len(cohort)*len(levels) for rep, levels in VIEWS.items()})
        rows.append(record)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    write_csv(out / "distribution.csv", rows, fields)
    fig, axes = plt.subplots(4, 4, figsize=(11, 8), layout="constrained")
    for cell, ax in zip(CELLS, axes, strict=True):
        row = next(r for r in parents if r["cell"] == cell and r["partition"] == "development")
        key = row["recording_id"]
        time, wave = signals[key]
        ax[0].plot(time*1e6, wave, lw=.6)
        ax[0].set(ylabel=f"{cell} (V)", xlabel="Time (µs)")
        for panel, file, label in zip(ax[1:], ("D1", "D5", "direct"),
                                      ("db2 D1", "db2 D5", "Direct Morlet"), strict=True):
            panel.imshow(plt.imread(out / "images" / key / f"{file}.png"))
            panel.set_title(label)
            panel.axis("off")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"representative_waveforms_and_scalograms.{ext}", dpi=200)
    plt.close(fig)
    text = [
        "# Waveform-grouped CNN dataset recovery", "",
        f"Verified {len(audit)} source files and retained {len(parents)} common-grid parents. "
        f"The generator created {len({r['image_path'] for r in images})} unique image files "
        f"and {len(images)} representation-membership rows. A and B share D1–D4 PNGs.", "",
        f"Leakage verification passed: **{leakage['passed']}**. The holdout and all five development "
        "boundaries were checked for parent, source file, waveform, common-grid group and exact PNG overlap.", "",
        "## Dataset counts", "",
        "| Configuration | Eligible | Development | Holdout | A | B | C |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        text.append(f"| {r['cell']} | {r.get('eligible', 0)} | {r['development']} | {r['holdout']} | "
                    f"{r['images_A']} | {r['images_B']} | {r['images_C']} |")
    text += ["", "## Shortcut screen", "",
             "Development-only out-of-fold balanced accuracy with single feature families:",
             "", *[f"- {key.replace('_', ' ')} — {score:.2%}" for key, score in scores.items()],
             "", "Nomex-pointed was the only configuration acquired at 0.4 ns. Common-grid conversion "
             "matches the analysis sampling rate but acquisition signatures can persist. Baseline and display "
             "statistics may reflect acquisition or waveform differences. Per-image magnitude normalization "
             "uses the same rule for every capture. No verified specimen or session identifiers were available. "
             "This is internal source-grouped validation.", "", "## Review gate", "",
             "Dataset preparation only. Review the distributions, shortcut screen and example images before "
             "training a CNN. A and B use one rendering per included detail level. C uses waveform Morlet CWT. "
             "Scale rows in DWT–CWT images refer to the decimated coefficient sequence.", "",
             "- [Raw audit](raw_verification.csv)", "- [Eligible parents](raw_manifest.csv)",
             "- [Grouped split](grouped_split.csv)", "- [Image provenance](image_manifest.csv)",
             "- [Distribution table](distribution.csv)", "- [Preprocessing configuration](preprocessing.json)",
             "- [Leakage checks](leakage_verification.json)", "- [Shortcut screen](shortcut_screen.json)",
             "- [Representative common-grid waveforms and scalograms](representative_waveforms_and_scalograms.pdf)",
             "- [Representative original waveforms](representative_original_waveforms.pdf)"]
    (out / "RESULTS.md").write_text("\n".join(text)+"\n", encoding="utf-8")


def plot_native_waveforms(out, raw, parents):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for cell, ax in zip(CELLS, axes.ravel(), strict=True):
        row = next(r for r in parents if r["cell"] == cell and r["partition"] == "development")
        time, voltage, dt = read_capture(raw / row["source"])
        ax.plot(time*1e6, voltage, lw=.7)
        ax.set(title=f"{cell} · {dt*1e9:g} ns sampling", xlabel="Time (µs)", ylabel="CH1 voltage (V)")
    fig.suptitle("Original development waveforms")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"representative_original_waveforms.{ext}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT.parent / "Data for Classification/Data for Classification")
    parser.add_argument("--mg", type=Path, default=ROOT.parent / "mg-pd-robustness-study/study_workflow")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str(args.out / "matplotlib-cache"))
    sys.path.insert(0, str(args.mg.resolve()))
    from signal_pipeline import common_sample
    source = args.mg / "study_config.json"
    full = json.loads(source.read_text(encoding="utf-8"))
    common = {k: full[k] for k in ("analysis_window_s", "baseline_window_s",
                                  "target_sample_rate_hz", "sampling_implementation")}
    inventory = ROOT / "analysis/waveform_factorial/waveform_inventory.csv"
    config = dict(DEFAULT_CONFIG, wavelets=["db2"], levels=list(range(1, 6)),
                  denoising=False, representation_definitions=VIEWS)
    save_json(args.out / "preprocessing.json", dict(common_grid=common, image=config,
              raw_inventory_sha256=digest(inventory), mg_signal_pipeline_sha256=digest(args.mg/"signal_pipeline.py"),
              seed=42, fold_seed=43))
    parents, signals, raw = prepare_parents(args.raw, inventory, common, common_sample, args.out)
    partition(parents)
    write_rows(args.out / "raw_manifest.csv", parents)
    fields = ["recording_id", "group_id", "material", "electrode", "cell", "partition", "validation_fold"]
    write_rows(args.out / "grouped_split.csv", [{k: row[k] for k in fields} for row in parents])
    print(f"Verified and partitioned {len(parents)} common-grid parents", flush=True)
    images = render(args.out, parents, signals, config)
    leakage = verify(parents, images)
    save_json(args.out / "leakage_verification.json", leakage)
    scores = shortcuts(args.out, parents, images)
    report(args.out, parents, signals, raw, images, leakage, scores)
    plot_native_waveforms(args.out, args.raw, parents)
    if not leakage["passed"]:
        raise RuntimeError("Inspect leakage_verification.json before using this dataset")


if __name__ == "__main__":
    main()

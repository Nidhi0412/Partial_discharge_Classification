"""Compare replacement heads on the existing final fits and locked holdout."""

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path, PureWindowsPath
from shutil import copy2

from dataset_manifest import CLASS_NAMES, digest, validate_split, write_csv
from training_pipeline import binary_metrics, make_dataset, prediction_summary, save_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Classifications_data" / "Classifications_data" / "Insulation_classifier"
HEADS = ("gnostic", "centroid", "geometric_median", "logistic", "svm", "random_forest")
HEAD_LABELS = {
    "original_cnn": "Original CNN",
    "gnostic": "Gnostic centroid",
    "centroid": "Mean centroid",
    "geometric_median": "Geometric median",
    "logistic": "Logistic regression",
    "svm": "SVM",
    "random_forest": "Random forest",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def load_membership(manifest, image_root):
    split = read_json(manifest.with_name("split_config.json"))
    if digest(manifest) != split["split_sha256"]:
        raise ValueError("Split manifest hash mismatch")
    rows = read_csv(manifest)
    validate_split(rows, split["group_by"])
    rows = [row for row in rows if row["fold"] == "1"]
    for row in rows:
        parts = PureWindowsPath(row["image_path"]).parts
        index = parts.index("Insulation_classifier")
        image = image_root.joinpath(*parts[index + 1:]).resolve()
        if not image.is_relative_to(image_root.resolve()) or digest(image) != row["image_sha256"]:
            raise ValueError(f"Image does not match the locked manifest: {image}")
        row["image_path"] = str(image)
    development = [r for r in rows if r["partition"] in {"train", "validation"}]
    holdout = [r for r in rows if r["partition"] == "test"]
    for key in ("image_id", "image_sha256", "recording_id", split["group_by"]):
        if {r[key] for r in development} & {r[key] for r in holdout}:
            raise ValueError(f"Cross-partition overlap in {key}")
    return development, holdout, split


def normalized_embeddings(encoder, rows, config):
    import numpy as np
    from sklearn.preprocessing import normalize

    dataset, ordered = make_dataset(rows, config)
    embeddings = np.concatenate([encoder(images, training=False).numpy() for images, _ in dataset])
    if not np.isfinite(embeddings).all():
        raise ValueError("Nonfinite embeddings")
    return normalize(embeddings).astype("float64"), ordered


def prototype(points, method):
    import numpy as np
    from scipy.linalg import norm

    center = points.mean(axis=0)
    if method == "centroid":
        return center
    residual = norm(points - center, axis=1)
    positive = residual[residual > 1e-8]
    scale = max(float(np.median(positive)), 1e-8) if len(positive) else 1.0
    for _ in range(200):
        residual = norm(points - center, axis=1)
        if method == "gnostic":
            # Numerically stable sech(2 * residual / scale).
            decay = np.exp(-2 * residual / scale)
            weights = np.maximum(2 * decay / (1 + decay ** 2), 1e-12)
        else:
            weights = 1 / np.maximum(residual, 1e-8)
        updated = np.average(points, weights=weights, axis=0)
        if norm(updated - center) < 1e-7:
            return updated
        center = updated
    return center


def score_heads(train, labels, test, seed):
    import numpy as np
    from scipy.special import expit
    from scipy.spatial.distance import cdist
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    for name in HEADS[:3]:
        centers = [prototype(train[labels == label], name) for label in (0, 1)]
        distances = cdist(test, centers, metric="euclidean")
        yield name, expit(distances[:, 0] - distances[:, 1])
    estimators = {
        "logistic": LogisticRegression(max_iter=2000),
        "svm": SVC(),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=seed),
    }
    for name, estimator in estimators.items():
        estimator.fit(train, labels)
        scores = (expit(estimator.decision_function(test)) if name == "svm"
                  else estimator.predict_proba(test)[:, 1])
        yield name, scores


def export_comparison(destination, comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    names = list(comparisons)
    bars = axes[0].barh([HEAD_LABELS[n] for n in names],
                        [comparisons[n][0]["macro"]["f1"] for n in names])
    axes[0].bar_label(bars, fmt="%.3f", padding=-32, color="white")
    axes[0].set(xlim=(0, 1), xlabel="Macro-F1")
    axes[0].invert_yaxis()
    for name, (metrics, records) in comparisons.items():
        fpr, tpr, _ = roc_curve([r["y_true"] for r in records], [r["p_teflon"] for r in records])
        axes[1].plot(fpr, tpr, label=f"{HEAD_LABELS[name]} ({metrics['auc']:.3f})")
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Locked holdout · recording level")
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"head_comparison.{extension}", dpi=300)
    plt.close(fig)


def robustness_experiment(destination, train_x, train_y, train_rows, test_x, test_rows, repeats, seed):
    import numpy as np
    import matplotlib.pyplot as plt

    recordings = np.array([r["recording_id"] for r in train_rows])
    by_class = [np.unique(recordings[train_y == label]) for label in (0, 1)]
    if np.intersect1d(*by_class).size or min(map(len, by_class)) < 25:
        raise ValueError("Robustness experiment needs 25 consistently labeled recordings per class")
    records = []
    for repeat in range(repeats):
        rng = np.random.default_rng(seed + repeat)
        shuffled = [rng.permutation(group) for group in by_class]
        for budget in (5, 10, 25):
            chosen = [group[:budget] for group in shuffled]
            included = np.isin(recordings, np.concatenate(chosen))
            for noise in (0, 20, 40):
                flip_count = budget * noise // 100
                flipped = np.concatenate([group[:flip_count] for group in chosen])
                labels = train_y[included] ^ np.isin(recordings[included], flipped).astype(int)
                for head, scores in score_heads(train_x[included], labels, test_x, seed + repeat):
                    prediction = [
                        dict(row, y_true=CLASS_NAMES.index(row["material"]), p_teflon=float(score))
                        for row, score in zip(test_rows, scores, strict=True)
                    ]
                    metrics, _ = prediction_summary(prediction)
                    result = metrics["recording"]
                    records.append(dict(repeat=repeat, recordings_per_class=budget, noise_percent=noise,
                                        head=head, macro_f1=result["macro"]["f1"], auc=result["auc"]))
    write_csv(destination / "robustness_results.csv", records, list(records[0]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for budget, ax in zip((5, 10, 25), axes, strict=True):
        for head in HEADS:
            values = [[r["macro_f1"] for r in records if
                       (r["head"], r["recordings_per_class"], r["noise_percent"]) == (head, budget, rate)]
                      for rate in (0, 20, 40)]
            ax.errorbar([0, 20, 40], np.mean(values, axis=1), yerr=np.std(values, axis=1),
                        marker="o", label=HEAD_LABELS[head])
        ax.set(title=f"{budget} recordings per class", xlabel="Training labels flipped (%)",
               xticks=[0, 20, 40], ylim=(0, 1.05))
    axes[0].set_ylabel("Holdout recording macro-F1")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"label_noise.{extension}", dpi=300)
    plt.close(fig)


def run_backbone(name, destination, development, holdout, split, batch_size, repeats):
    import numpy as np
    import tensorflow as tf
    from inference import MODEL_SPECS, load_final_model
    from training_artifacts import export_figures

    checkpoint = MODEL_SPECS[name]["path"]
    run = checkpoint.parent
    config = read_json(run / "run_config.json")
    if (config["split_sha256"] != split["split_sha256"] or config["purpose"] != "final_fit"
            or read_json(run / "status.json")["status"] != "COMPLETE"
            or not config["fine_tuning"]):
        raise ValueError(f"{name} is not a completed fine-tuned final fit for the locked split")
    config.update(batch_size=batch_size)
    cnn = load_final_model(name)
    pool = [layer for layer in cnn.layers if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D)]
    if len(pool) != 1:
        raise ValueError(f"Expected one global pooling layer for {name}")
    encoder = tf.keras.Model(cnn.input, pool[0].output)
    train_x, train_rows = normalized_embeddings(encoder, development, config)
    test_x, test_rows = normalized_embeddings(encoder, holdout, config)
    train_y = np.array([CLASS_NAMES.index(row["material"]) for row in train_rows])
    if set(train_y) != {0, 1} or {r["material"] for r in test_rows} != set(CLASS_NAMES):
        raise ValueError("Both classes are required in development and holdout")

    original = run / "holdout_evaluation"
    archived_rows = read_csv(original / "predictions.csv")
    archived = {row["image_id"]: row for row in archived_rows}
    if len(archived_rows) != len(archived) or set(archived) != {row["image_id"] for row in test_rows}:
        raise ValueError("Archived CNN predictions do not cover the same holdout")
    for row in test_rows:
        previous = archived[row["image_id"]]
        if (previous["checkpoint_sha256"] != MODEL_SPECS[name]["sha256"]
                or previous["split_sha256"] != split["split_sha256"]
                or previous["image_sha256"] != row["image_sha256"]
                or previous["recording_id"] != row["recording_id"]
                or previous["group_id"] != row["group_id"]
                or int(previous["y_true"]) != CLASS_NAMES.index(row["material"])):
            raise ValueError("Archived CNN prediction provenance does not match")

    destination.mkdir()
    original_figures = destination / "original_cnn_figures"
    original_figures.mkdir()
    for directory in (run, original):
        for figure in directory.glob("*.png"):
            copy2(figure, original_figures / figure.name)
    comparisons = {}
    summary = []
    original_scores = [float(archived[row["image_id"]]["p_teflon"]) for row in test_rows]
    new_heads = score_heads(train_x, train_y, test_x, config["seed"])
    for head, scores in [("original_cnn", original_scores), *new_heads]:
        out = destination / head
        out.mkdir()
        rows = [
            dict(image_id=row["image_id"], recording_id=row["recording_id"],
                 group_id=row["group_id"], fold=row["fold"], y_true=CLASS_NAMES.index(row["material"]),
                 p_teflon=float(score), y_pred=int(score >= .5))
            for row, score in zip(test_rows, scores, strict=True)
        ]
        metrics, records = prediction_summary(rows, bootstrap=1000, seed=config["seed"],
                                              group_by=split["group_by"])
        write_csv(out / "predictions.csv", rows, list(rows[0]))
        write_csv(out / "recording_predictions.csv", records, list(records[0]))
        save_json(out / "metrics.json", metrics)
        export_figures(out, predictions=rows, scope=f"{name} / {HEAD_LABELS[head]} / image holdout")
        comparisons[head] = (metrics["recording"], records)
        for unit in ("image", "recording"):
            result = metrics[unit]
            summary.append(dict(backbone=name, head=head, unit=unit, samples=result["samples"],
                                accuracy=result["accuracy"], macro_f1=result["macro"]["f1"],
                                auc=result["auc"]))
    export_comparison(destination, comparisons)
    if repeats:
        robustness_experiment(destination, train_x, train_y, train_rows, test_x, test_rows,
                              repeats, config["seed"])
    save_json(destination / "provenance.json", dict(
        backbone=name, checkpoint=str(checkpoint), checkpoint_sha256=MODEL_SPECS[name]["sha256"],
        split_sha256=split["split_sha256"], preprocessing=config.get("preprocessing_profile", "unit_scale"),
        embedding_layer=pool[0].name, embedding_dimension=train_x.shape[1],
        development_images=len(train_rows), holdout_images=len(test_rows),
        robustness_repeats=repeats,
        seed=config["seed"],
        packages={package: version(package) for package in
                  ("tensorflow", "numpy", "scipy", "scikit-learn", "matplotlib")},
        fit="Fixed head parameters; all development images; frozen final checkpoint",
        scores="Centroid and SVM scores are sigmoid-transformed margins, not calibrated probabilities",
    ))
    tf.keras.backend.clear_session()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=ROOT / "splits" / "run01" / "splits.csv")
    parser.add_argument("--image-root", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--backbones", nargs="+", choices=("VGG16", "ResNet50"),
                        default=["VGG16", "ResNet50"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--robustness-repeats", type=int, default=0)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or len(set(args.backbones)) != len(args.backbones):
        parser.error("Provide a positive batch size and unique backbones")
    if args.robustness_repeats < 0 or (not args.verify_only and args.output_dir is None):
        parser.error("Provide an output directory for evaluation and a nonnegative repeat count")
    development, holdout, split = load_membership(args.splits, args.image_root)
    print(f"Verified {len(development)} development and {len(holdout)} holdout images", flush=True)
    if args.verify_only:
        return
    import tensorflow as tf
    from training_safety import configure_runtime

    configure_runtime(tf, {})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results = []
    for name in args.backbones:
        print(f"Extracting embeddings and evaluating {name}", flush=True)
        results.extend(run_backbone(name, args.output_dir / name, development, holdout, split,
                                    args.batch_size, args.robustness_repeats))
        write_csv(args.output_dir / "holdout_summary.csv", results, list(results[0]))


if __name__ == "__main__":
    main()

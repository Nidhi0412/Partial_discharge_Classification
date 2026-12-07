"""Evaluate equal-parent original/noisy mixtures with the frozen pilot encoder."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize

from compare_embedding_heads import HEAD_LABELS, prototype, score_heads
from dataset_manifest import write_csv
from run_waveform_noise_pilot import LEVELS, SEED, SEEDS
from training_safety import configure_runtime


def weight_diagnostics(original, noisy, labels, parents, ratio, seed):
    for label in (0, 1):
        selected = labels == label
        clean, corrupted = original[selected], noisy[selected]
        points = np.concatenate([clean, corrupted])
        initial = np.linalg.norm(points - points.mean(axis=0), axis=1)
        positive = initial[initial > 1e-8]
        scale = max(float(np.median(positive)), 1e-8) if len(positive) else 1.
        center = prototype(points, "gnostic")
        decay = np.exp(-2 * np.linalg.norm(points - center, axis=1) / scale)
        clean_weights, noisy_weights = np.split(np.maximum(2 * decay / (1 + decay**2), 1e-12), 2)
        displacement = np.linalg.norm(clean - corrupted, axis=1)
        for parent, a, b, distance in zip(parents[selected], clean_weights, noisy_weights,
                                          displacement, strict=True):
            yield dict(parent=parent, label=label, db=ratio, seed=seed, original_weight=a,
                       noisy_weight=b, embedding_displacement=distance)


def f1_samples(labels, predicted):
    scores = []
    for cls in (0, 1):
        actual, assigned = labels == cls, predicted == cls
        scores.append(2 * np.sum(actual & assigned, axis=-1) /
                      (np.sum(actual, axis=-1) + np.sum(assigned, axis=-1)))
    return (scores[0] + scores[1]) / 2


def contrasts(results, labels):
    rng = np.random.default_rng(SEED)
    by_class = [np.flatnonzero(labels == cls) for cls in (0, 1)]
    draws = np.concatenate([rng.choice(ids, (2000, len(ids)), replace=True) for ids in by_class], axis=1)
    output = []
    for ratio in LEVELS:
        for other_arm, other_head in (("mixed", "centroid"), ("mixed", "geometric_median"),
                                      ("noisy", "gnostic"), ("original", "gnostic")):
            gnostic = np.stack([results["mixed", ratio, s, "gnostic"] for s in SEEDS])
            other = np.stack([
                results[other_arm, ratio, s, other_head] if other_arm != "original"
                else results["original", None, SEED, other_head] for s in SEEDS
            ])
            deltas = (f1_samples(labels[draws], gnostic[:, draws])
                      - f1_samples(labels[draws], other[:, draws])).mean(axis=0)
            estimate = (f1_samples(labels, gnostic) - f1_samples(labels, other)).mean()
            low, high = np.quantile(deltas, [.025, .975])
            output.append(dict(db=ratio, comparison=f"mixed gnostic minus {other_arm} {other_head}",
                               delta=estimate, lower_95=low, upper_95=high))
    return output


def plot(out, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (axes, ax) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for label, arm in (("Original only", "original"), ("Noisy only", "noisy"),
                       ("Original + noisy", "mixed")):
        values = [np.mean([r["macro_f1"] for r in scores if r["partition"] == "test"
                           and r["head"] == "gnostic" and r["arm"] == arm
                           and (arm == "original" or r["db"] == db)]) for db in LEVELS]
        axes.plot([str(db) for db in LEVELS], values, marker="o", label=label)
    for head in HEAD_LABELS:
        if head == "original_cnn":
            continue
        values = [np.mean([r["macro_f1"] for r in scores if r["partition"] == "test"
                           and r["head"] == head and r["arm"] == "mixed" and r["db"] == db])
                  for db in LEVELS]
        ax.plot([str(db) for db in LEVELS], values, marker="o", label=HEAD_LABELS[head])
    for axis, title in ((axes, "Gnostic centroid by training mix"), (ax, "All heads with mixed training")):
        axis.set(title=title, xlabel="Added training noise (dB)", ylabel="Original holdout macro-F1",
                 ylim=(0.25, 1.02))
        axis.legend(fontsize=8)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"mixed_training_comparison.{extension}", dpi=300)
    plt.close(fig)


def adapt_encoder(tf, encoder, original, labels, train, validation, data, out):
    """Adapt the last residual convolutional unit using an even parent-level mix."""
    tf.keras.utils.set_random_seed(SEED)
    base = encoder.get_layer("resnet50")
    output = tf.keras.layers.Dense(1, activation="sigmoid")(encoder.output)
    model = tf.keras.Model(encoder.input, output)
    noise = np.load(data / f"train_0db_seed{SEEDS[0]}.npy")
    train_images = np.concatenate([original[train], noise])
    train_labels = np.tile(labels[train], 2)
    history = []
    for phase, epochs, rate in ((0, 3, .001), (1, 3, .00003)):
        if phase:
            encoder.trainable = True
            for layer in base.layers:
                layer.trainable = (layer.name.startswith("conv5_block3") and
                                   isinstance(layer, tf.keras.layers.Conv2D))
        model.compile(optimizer=tf.keras.optimizers.Adam(rate), loss="binary_crossentropy")
        result = model.fit(train_images, train_labels, batch_size=16, epochs=epochs, verbose=2,
                           validation_data=(original[validation], labels[validation]),
                           callbacks=[tf.keras.callbacks.EarlyStopping(
                               monitor="val_loss", patience=2, restore_best_weights=True)])
        history.append(dict(phase=phase, learning_rate=rate, history=result.history))
    encoder.trainable = False
    encoder.save(out / "adapted_encoder.keras")
    (out / "adaptation_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapt", action="store_true")
    args = parser.parse_args()

    import tensorflow as tf
    configure_runtime(tf, {})
    encoder = tf.keras.models.load_model(args.encoder, compile=False)
    encoder.trainable = False
    args.out.mkdir(parents=True, exist_ok=False)
    with np.load(args.data / "original.npz") as raw:
        images, labels = raw["images"], raw["labels"]
        train, validation, test = (raw[key] for key in ("train", "validation", "test"))
    with (args.data / "split.csv").open(newline="", encoding="utf-8") as stream:
        split = list(csv.DictReader(stream))
    parents = np.array([row["ch1_sha256"] for row in split])
    for name, indices in (("train", train), ("validation", validation), ("test", test)):
        if any(split[i]["partition"] != name or int(split[i]["label"]) != labels[i] for i in indices):
            raise ValueError("Embedded dataset does not align with the parent split")
    if args.adapt:
        adapt_encoder(tf, encoder, images, labels, train, validation, args.data, args.out)

    def embed(values):
        return normalize(encoder.predict(values, batch_size=16, verbose=0)).astype("float64")

    originals = embed(images)
    clean = originals[train]
    evaluators = np.concatenate([validation, test])
    outcome, summaries, weights, test_results = [], [], [], {}

    def evaluate(arm, ratio, seed, features, train_labels):
        for head, scores in score_heads(features, train_labels, originals[evaluators], SEED):
            predicted = (scores >= .5).astype(int)
            for name, subset, offsets in (("validation", validation, slice(None, len(validation))),
                                          ("test", test, slice(len(validation), None))):
                arm_metadata = dict(arm=arm, db=ratio, seed=seed, head=head, partition=name)
                target, decisions, margins = labels[subset], predicted[offsets], scores[offsets]
                summaries.append(dict(**arm_metadata, macro_f1=f1_score(target, decisions, average="macro")))
                for i, y, prediction, score in zip(subset, target, decisions, margins, strict=True):
                    outcome.append(dict(**arm_metadata, parent=parents[i], y_true=y,
                                        y_pred=prediction, score=score))
                if name == "test":
                    test_results[arm, ratio, seed, head] = decisions

    evaluate("original", None, SEED, clean, labels[train])
    for ratio in LEVELS:
        for seed in SEEDS:
            noisy = embed(np.load(args.data / f"train_{ratio}db_seed{seed}.npy"))
            evaluate("noisy", ratio, seed, noisy, labels[train])
            evaluate("mixed", ratio, seed, np.concatenate([clean, noisy]), np.tile(labels[train], 2))
            weights.extend(weight_diagnostics(clean, noisy, labels[train], parents[train], ratio, seed))
            print(f"Scored noisy-only and mixed arms at {ratio} dB, seed {seed}", flush=True)
    paired = contrasts(test_results, labels[test])
    for name, rows in (("head_scores", summaries), ("predictions", outcome),
                       ("gnostic_weights", weights), ("paired_contrasts", paired)):
        write_csv(args.out / f"{name}.csv", rows, list(rows[0]))
    plot(args.out, summaries)
    with args.encoder.open("rb") as stream:
        checkpoint = hashlib.file_digest(stream, "sha256").hexdigest()
    (args.out / "provenance.json").write_text(json.dumps(dict(
        encoder_sha256=checkpoint, split_sha256=hashlib.sha256((args.data / "split.csv").read_bytes()).hexdigest(),
        tensorflow=tf.__version__, ratios=LEVELS, noise_seeds=SEEDS,
        mixed_training="One original plus one noisy view per parent per seed; fixed 1:1 mixture",
        adaptation=("Final residual convolutions, 0 dB mixed training with seed 43"
                    if args.adapt else "None; frozen original pilot encoder"),
        inference="Original validation and previously inspected holdout; exploratory results"
    ), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

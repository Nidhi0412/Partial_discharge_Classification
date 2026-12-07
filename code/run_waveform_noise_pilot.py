"""Parent-split CH1 noise pilot for material classification under flat electrodes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from dataset_manifest import write_csv
from wavelet_pipeline import DEFAULT_CONFIG, image_from_values, read_signal, transform

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "analysis/waveform_factorial/waveform_inventory.csv"
SEED = 42
LEVELS = (20, 10, 0)
SEEDS = (43, 44, 45)
EVENT = (-2e-7, 8e-7)
BASELINE = (-1e-6, -5e-7)
WINDOW = (-1.5e-6, 2e-6)
SIZE = 96
PRETRAINED_MD5 = "4d473c1dd8becc155b73f8504c6f6626"


def prepare(raw, out):
    from concurrent.futures import ThreadPoolExecutor

    with INVENTORY.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["cell"] in ("NF", "TF") and not row["exclusion"] and not row["duplicate_of"]]
    rows.sort(key=lambda row: row["ch1_sha256"])
    labels = np.array([int(row["cell"] == "TF") for row in rows])
    assert len(rows) == len({row["ch1_sha256"] for row in rows}) == 192
    dev, test = train_test_split(np.arange(len(rows)), test_size=.2, stratify=labels, random_state=SEED)
    train, val = train_test_split(dev, test_size=.2, stratify=labels[dev], random_state=SEED + 1)
    for name, indices in (("train", train), ("validation", val), ("test", test)):
        for index in indices:
            rows[index].update(partition=name, label=int(labels[index]))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "split.csv", rows, list(rows[0]))
    print(f"Locked {len(train)} train, {len(val)} validation and {len(test)} test parents", flush=True)

    def load(row):
        path = raw / row["source"]
        with path.open(encoding="utf-8-sig") as stream:
            header = next(i for i, line in enumerate(stream, 1) if line.startswith("TIME,CH1,"))
        time, voltage, dt = read_signal(path, skiprows=header)
        voltage[voltage == 0] = 0
        sha = hashlib.sha256(voltage.astype("<f8").tobytes()).hexdigest()
        if sha != row["ch1_sha256"] or not np.isclose(dt, 8e-10, atol=1e-15, rtol=0):
            raise ValueError(f"Waveform hash or sampling interval changed: {path}")
        base = (time >= BASELINE[0]) & (time < BASELINE[1])
        window = (time >= WINDOW[0] - dt / 4) & (time < WINDOW[1] - dt / 4)
        event = (time[window] >= EVENT[0]) & (time[window] < EVENT[1])
        if not base.any() or np.count_nonzero(window) < 4374 or not event.any():
            raise ValueError(f"Waveform does not cover the required windows: {path}")
        return voltage[window] - np.mean(voltage[base]), dt, event

    with ThreadPoolExecutor(max_workers=4) as executor:
        signals = list(executor.map(load, rows))
    # Fit a global display bound from original training waveforms alone.
    config = dict(DEFAULT_CONFIG, image_size=SIZE, scales=list(range(2, 65)), colormap="gray")
    original = []
    for voltage, dt, _ in signals:
        scaled, _, metadata = transform(voltage, dt, "db3", 3, config)
        low, high = metadata["normalization_min"], metadata["normalization_max"]
        original.append(scaled * (high - low) + low)
    vmax = float(np.quantile(np.concatenate([original[i].ravel() for i in train]), .995))
    config.update(normalization="fixed", vmin=0., vmax=vmax)

    def render(values):
        return np.asarray(image_from_values(np.clip(values / vmax, 0, 1), config))

    clean_images = np.stack([render(values) for values in original])
    np.savez_compressed(out / "original.npz", images=clean_images, labels=labels,
                        train=train, validation=val, test=test)
    conditions = []
    for ratio in LEVELS:
        for seed in SEEDS:
            images = []
            for index in train:
                voltage, dt, event = signals[index]
                parent = rows[index]["ch1_sha256"]
                rng = np.random.default_rng([seed, int(parent[:16], 16)])
                power = np.mean(voltage[event] ** 2)
                noise = rng.normal(0, np.sqrt(power / 10**(ratio / 10)), len(voltage))
                scaled, _, _ = transform(voltage + noise, dt, "db3", 3, config)
                images.append(np.asarray(image_from_values(scaled, config)))
                conditions.append(dict(parent=parent, source=rows[index]["source"], requested_db=ratio,
                                       seed=seed, observed_event_power=power,
                                       realized_added_db=10*np.log10(power/np.mean(noise[event]**2))))
            np.save(out / f"train_{ratio}db_seed{seed}.npy", images)
            print(f"Rendered {ratio} dB training views for seed {seed}", flush=True)
    write_csv(out / "noise_manifest.csv", conditions, list(conditions[0]))
    (out / "protocol.json").write_text(json.dumps(dict(
        seed=SEED, noise_seeds=SEEDS, requested_added_db=LEVELS, event=EVENT, baseline=BASELINE,
        window=WINDOW, wavelet="db3", detail_level=3, transform=config, inventory_sha256=
        hashlib.sha256(INVENTORY.read_bytes()).hexdigest()), indent=2), encoding="utf-8")


def evaluate(data, out, weights):
    import tensorflow as tf
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import normalize
    from compare_embedding_heads import score_heads, HEADS, HEAD_LABELS
    from training_safety import configure_runtime

    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != PRETRAINED_MD5:
            raise ValueError("Expected the official ImageNet ResNet50 no-top weights")
    configure_runtime(tf, {})
    tf.keras.utils.set_random_seed(SEED)
    original = np.load(data / "original.npz")
    train, val, test = [original[name] for name in ("train", "validation", "test")]
    labels = original["labels"]
    images = original["images"]
    base = tf.keras.applications.ResNet50(include_top=False, weights=str(weights),
                                        input_shape=(SIZE, SIZE, 3), pooling="avg")
    inputs = tf.keras.Input((SIZE, SIZE, 3))
    pooled = base(tf.keras.applications.resnet50.preprocess_input(inputs), training=False)
    output = tf.keras.layers.Dense(1, activation="sigmoid")(pooled)
    model = tf.keras.Model(inputs, output)
    base.trainable = False
    fit_history = []
    for phase, epochs, lr in ((0, 5, .001), (1, 3, .00003)):
        if phase:
            base.trainable = True
            for layer in base.layers:
                layer.trainable = (layer.name.startswith("conv5_block3") and
                                   isinstance(layer, tf.keras.layers.Conv2D))
        model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy")
        history = model.fit(images[train], labels[train], batch_size=16, epochs=epochs, verbose=2,
                            validation_data=(images[val], labels[val]),
                            callbacks=[tf.keras.callbacks.EarlyStopping(
                                monitor="val_loss", patience=2, restore_best_weights=True)])
        fit_history.append(dict(phase=phase, learning_rate=lr, history=history.history))
    encoder = tf.keras.Model(inputs, pooled)
    encoder.save(out / "encoder.keras")
    (out / "training_history.json").write_text(json.dumps(fit_history, indent=2), encoding="utf-8")

    def embed(values):
        return normalize(encoder.predict(values, batch_size=16, verbose=0)).astype("float64")

    test_x = embed(images[test])
    test_y = labels[test]
    predictions, summary = [], []
    split = list(csv.DictReader((data / "split.csv").read_text(encoding="utf-8").splitlines()))
    primary = []
    for condition, seed, values in experiments(data, images[train]):
        train_x = embed(values)
        for head, scores in score_heads(train_x, labels[train], test_x, SEED):
            predicted = (scores >= .5).astype(int)
            summary.append(dict(condition=condition, seed=seed, head=head,
                                macro_f1=f1_score(test_y, predicted, average="macro")))
            if condition == "0 dB" and head in ("gnostic", "centroid"):
                primary.append((seed, head, predicted))
            for index, true, score, pred in zip(test, test_y, scores, predicted, strict=True):
                predictions.append(dict(condition=condition, seed=seed, head=head,
                                        parent=split[index]["ch1_sha256"], y_true=int(true),
                                        score=float(score), y_pred=int(pred)))
        print(f"Scored {condition}, seed {seed}", flush=True)
    write_csv(out / "head_scores.csv", summary, list(summary[0]))
    write_csv(out / "predictions.csv", predictions, list(predictions[0]))
    paired_primary(out, primary, test_y, f1_score)
    plot(out, summary, HEADS, HEAD_LABELS)


def experiments(data, originals):
    yield "Original", SEED, originals
    for ratio in LEVELS:
        for seed in SEEDS:
            yield f"{ratio} dB", seed, np.load(data / f"train_{ratio}db_seed{seed}.npy")


def paired_primary(out, rows, labels, f1_score):
    predictions = {(seed, head): values for seed, head, values in rows}

    def difference(index):
        return float(np.mean([
            f1_score(labels[index], predictions[seed, "gnostic"][index], average="macro") -
            f1_score(labels[index], predictions[seed, "centroid"][index], average="macro")
            for seed in SEEDS
        ]))

    rng = np.random.default_rng(SEED)
    by_class = [np.flatnonzero(labels == i) for i in (0, 1)]
    draws = [difference(np.concatenate([rng.choice(ids, len(ids), replace=True) for ids in by_class]))
             for _ in range(2000)]
    lower, upper = np.quantile(draws, [.025, .975])
    (out / "primary_contrast.json").write_text(json.dumps(dict(
        contrast="gnostic minus mean centroid, 0 dB", mean_delta=difference(np.arange(len(labels))),
        lower_95=lower, upper_95=upper, holdout_parents=len(labels),
        interval="Paired stratified parent bootstrap, conditional on these fitted models and seeds"
    ), indent=2), encoding="utf-8")


def plot(out, rows, heads, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conditions = ("Original", "20 dB", "10 dB", "0 dB")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for head in heads:
        values = [[r["macro_f1"] for r in rows if r["condition"] == condition and r["head"] == head]
                  for condition in conditions]
        ax.errorbar(conditions, [np.mean(v) for v in values], yerr=[np.std(v) for v in values],
                    marker="o", capsize=3, label=labels[head])
    ax.set(xlabel="Added noise in training waveforms", ylabel="Original holdout macro-F1",
           ylim=(0, 1.05), title="Flat-electrode Nomex vs. Teflon")
    ax.legend(ncol=2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"noise_comparison.{ext}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--raw", type=Path, default=ROOT.parent / "Data for Classification/Data for Classification")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.raw, args.data)
    else:
        if args.output is None or args.weights is None:
            parser.error("evaluate requires --output and --weights")
        args.output.mkdir(parents=True, exist_ok=False)
        evaluate(args.data, args.output, args.weights)


if __name__ == "__main__":
    main()

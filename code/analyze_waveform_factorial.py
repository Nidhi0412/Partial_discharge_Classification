"""Estimate material and electrode associations from original UHF waveforms."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pywt
from scipy.stats import t

from dataset_manifest import write_csv
from wavelet_pipeline import read_signal


CELLS = ("NP", "NF", "TP", "TF")
FOLDERS = dict(NP="NN100sig", NF="NF100sig", TP="TN100sig", TF="TF100sig")
WAVELETS = ("db1", "db2", "db3", "db4")
FEATURES = ("detail_energy", "entropy", *(f"D{i}_energy" for i in range(1, 6)))
CONTRASTS = {
    "material_average": (-.5, -.5, .5, .5),
    "electrode_average": (.5, -.5, .5, -.5),
    "material_x_electrode": (-1, 1, 1, -1),
    "material_pointed": (-1, 0, 1, 0),
    "material_flat": (0, -1, 0, 1),
    "electrode_nomex": (1, -1, 0, 0),
    "electrode_teflon": (0, 0, 1, -1),
}


def collect(raw, common_grid=False):
    inventory = []
    features = []
    seen = {}
    for cell, folder in FOLDERS.items():
        paths = sorted((raw / folder).glob("*.csv"))
        if not paths:
            raise ValueError(f"No CSV files in {folder}")
        for path in paths:
            source = path.relative_to(raw).as_posix()
            row = dict(source=source, cell=cell, samples="", dt_seconds="", ch1_sha256="",
                       duplicate_of="", exclusion="")
            inventory.append(row)
            try:
                with path.open(encoding="utf-8-sig") as stream:
                    header = next((i for i, line in enumerate(stream, 1)
                                   if line.strip().upper().startswith("TIME,CH1,")), None)
                if header is None:
                    raise ValueError("TIME/CH1 header absent")
                _, signal, dt = read_signal(path, skiprows=header)
                if len(signal) < 224:
                    raise ValueError("Too few samples for a five-level db4 decomposition")
            except ValueError as exc:
                row["exclusion"] = str(exc).split(" in ")[0]
                continue
            signal[signal == 0] = 0.0
            sha = hashlib.sha256(signal.astype("<f8").tobytes()).hexdigest()
            earlier = seen.get(sha)
            if earlier and (earlier["cell"] != cell or not np.isclose(earlier["dt_seconds"], dt, atol=0)):
                raise ValueError(f"Same CH1 samples have conflicting configurations or rates: {source}")
            row.update(samples=len(signal), dt_seconds=dt, ch1_sha256=sha,
                       duplicate_of=earlier["source"] if earlier else "")
            if earlier:
                continue
            seen[sha] = row
            if common_grid:
                from scipy.signal import resample_poly

                factor = round(8e-10 / dt)
                if factor not in (1, 2) or not np.isclose(factor * dt, 8e-10, atol=1e-15, rtol=0):
                    raise ValueError(f"Unexpected sample interval for common-grid analysis: {source}")
                if factor == 2:
                    signal = resample_poly(signal, up=1, down=2, padtype="line")
                if len(signal) < 5000:
                    raise ValueError(f"Common-grid analysis requires at least 5,000 samples: {source}")
                start = (len(signal) - 5000) // 2
                signal = signal[start:start + 5000]
            for wavelet in WAVELETS:
                details = pywt.wavedec(signal, wavelet, mode="symmetric", level=5)[1:][::-1]
                energy = np.array([np.dot(d, d) for d in details])
                total = energy.sum()
                if np.any(energy <= 0):
                    raise ValueError(f"Nonpositive detail energy in {source}")
                fractions = energy / total
                entropy = -np.dot(fractions, np.log2(fractions))
                features.append(dict(source=source, cell=cell, wavelet=wavelet,
                                     **dict(zip(FEATURES, (total, entropy, *energy), strict=True))))
    return inventory, features


def compare(grouped):
    descriptions = []
    results = []
    for wavelet in WAVELETS:
        for feature in FEATURES:
            original = [np.array([r[feature] for r in grouped[wavelet, cell]]) for cell in CELLS]
            for cell, values in zip(CELLS, original, strict=True):
                q1, median, q3 = np.quantile(values, [.25, .5, .75])
                descriptions.append(dict(wavelet=wavelet, feature=feature, cell=cell, n=len(values),
                                         mean=np.mean(values), sd=np.std(values, ddof=1),
                                         median=median, q1=q1, q3=q3))
            energy = feature != "entropy"
            groups = [np.log10(v) for v in original] if energy else original
            counts = np.array([len(v) for v in groups])
            means = np.array([np.mean(v) for v in groups])
            variances = np.array([np.var(v, ddof=1) for v in groups])
            for name, weights in CONTRASTS.items():
                weights = np.array(weights)
                estimate = weights @ means
                components = weights**2 * variances / counts
                variance = np.sum(components)
                df = variance**2 / np.sum(components**2 / (counts - 1))
                se = np.sqrt(variance)
                margin = t.ppf(.975, df) * se
                lower, upper = estimate - margin, estimate + margin
                results.append(dict(wavelet=wavelet, feature=feature, contrast=name,
                                    scale="ratio" if energy else "bits",
                                    estimate=10**estimate if energy else estimate,
                                    lower_95=10**lower if energy else lower,
                                    upper_95=10**upper if energy else upper,
                                    model_scale_estimate=estimate, df=df,
                                    p_raw=2*t.sf(abs(estimate/se), df)))
    order = sorted(results, key=lambda row: row["p_raw"])
    adjusted = 0.
    for i, row in enumerate(order):
        adjusted = max(adjusted, min(1., (len(order)-i)*row["p_raw"]))
        row["p_holm"] = adjusted
    return descriptions, results


def figures(out, grouped, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for col, feature in enumerate(("detail_energy", "entropy")):
        values = [np.array([r[feature] for r in grouped["db2", cell]]) for cell in CELLS]
        log = feature == "detail_energy"
        if log:
            values = [np.log10(v) for v in values]
        axes[0, col].boxplot(values)
        axes[0, col].set_xticks(range(1, len(CELLS) + 1), CELLS)
        axes[0, col].set_ylabel("Log10 detail energy" if log else "Entropy (bits)")
        for electrode, indices in (("Pointed", (0, 2)), ("Flat", (1, 3))):
            ys = [values[i] for i in indices]
            ci = [t.ppf(.975, len(v)-1) * np.std(v, ddof=1)/np.sqrt(len(v)) for v in ys]
            axes[1, col].errorbar(["Nomex", "Teflon"], [np.mean(v) for v in ys],
                                  yerr=ci, marker="o", capsize=4, label=electrode)
        axes[1, col].set_ylabel("Mean log10 detail energy" if log else "Mean entropy (bits)")
        axes[1, col].legend()
    fig.suptitle("Recording-level db2 energy and entropy")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"distributions_and_interactions.{ext}", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    lookup = {(r["contrast"], r["wavelet"], r["feature"]): r["model_scale_estimate"]
              for r in results}
    energy_features = ("detail_energy", *FEATURES[2:])
    grids = [np.array([[lookup[c, w, f] for f in energy_features] for w in WAVELETS])
             for c in ("material_average", "electrode_average")]
    vmax = max(np.abs(g).max() for g in grids)
    for ax, grid, title in zip(axes, grids, ("Teflon / Nomex", "Pointed / flat"), strict=True):
        image = ax.imshow(grid, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
        for (i, j), value in np.ndenumerate(grid):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
        ax.set(xticks=range(6), xticklabels=["Total", "D1", "D2", "D3", "D4", "D5"],
               yticks=range(4), yticklabels=WAVELETS, title=title)
    fig.colorbar(image, ax=axes, label="Log10 geometric-mean energy ratio", shrink=.8)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"energy_effect_sizes.{ext}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--common-grid", action="store_true",
                        help="Downsample 0.4 ns traces and compare centered 5,000-sample windows")
    args = parser.parse_args()
    inventory, features = collect(args.raw, args.common_grid)
    print("Source files:", dict(Counter(r["cell"] for r in inventory)), flush=True)
    print("Unique CH1 waveforms:", dict(Counter(r["cell"] for r in features if r["wavelet"] == "db2")),
          flush=True)
    grouped = defaultdict(list)
    for row in features:
        grouped[row["wavelet"], row["cell"]].append(row)
    descriptions, results = compare(grouped)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("waveform_inventory", inventory), ("recording_features", features),
                       ("descriptive_statistics", descriptions), ("factorial_contrasts", results)):
        write_csv(args.out / f"{name}.csv", rows, list(rows[0]))
    figures(args.out, grouped, results)


if __name__ == "__main__":
    main()

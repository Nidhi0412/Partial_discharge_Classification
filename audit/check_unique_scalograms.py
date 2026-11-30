"""Audit exact PNG pixel duplicates in a dataset with train/ and test/ folders."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import struct

from PIL import Image


def scan(root):
    counts = Counter()
    groups = defaultdict(list)
    errors = []
    for split in ("train", "test"):
        folder = root / split
        if not folder.is_dir():
            raise ValueError(f"Missing partition: {folder}")
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() != ".png":
                continue
            relative = path.relative_to(root).as_posix()
            try:
                with Image.open(path) as image:
                    pixels = image.convert("RGBA")
                    digest = sha256(struct.pack(">II", *pixels.size))
                    digest.update(pixels.tobytes())
            except (OSError, ValueError) as exc:
                errors.append(f"{relative}: {exc}")
                continue
            counts[split] += 1
            groups[digest.hexdigest()].append(relative)
    return counts, groups, errors


def report(root, counts, groups, errors):
    duplicates = [paths for paths in groups.values() if len(paths) > 1]
    cross_split = sum(
        len({path.split("/", 1)[0] for path in paths}) > 1
        for paths in duplicates
    )
    lines = [
        "# Scalogram exact-duplicate audit",
        "",
        f"Dataset: `{root}`",
        "",
        "Method: SHA-256 of image dimensions and decoded RGBA pixels.",
        "",
        f"- PNGs scanned successfully: {sum(counts.values())}",
        f"- Train PNGs: {counts['train']}",
        f"- Test PNGs: {counts['test']}",
        f"- Unique pixel signatures: {len(groups)}",
        f"- Exact-match groups: {len(duplicates)}",
        f"- Files in exact-match groups: {sum(map(len, duplicates))}",
        f"- Redundant copies if retaining one per group: {sum(counts.values()) - len(groups)}",
        f"- Groups spanning train and test: {cross_split}",
        f"- Unreadable PNGs: {len(errors)}",
        "",
        "Scope: on-disk train/test folders. Historical and current experiment splits require",
        "checking their saved manifests. Pixel equality alone does not identify the source",
        "CSV, and different pixel signatures do not establish recording independence.",
        "",
    ]
    for index, paths in enumerate(duplicates, 1):
        splits = sorted({path.split("/", 1)[0] for path in paths})
        lines.extend([f"## Match group {index} ({', '.join(splits)})", ""])
        lines.extend(f"- `{path}`" for path in paths)
        lines.append("")
    if errors:
        lines.extend(["## Unreadable files", ""])
        lines.extend(f"- {error}" for error in errors)
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset.resolve()
    output = args.report.resolve()
    if output.is_relative_to(root):
        parser.error("Place the report outside the dataset directory.")
    try:
        counts, groups, errors = scan(root)
        if not groups and not errors:
            parser.error("No PNG files found.")
        with output.open("x", encoding="utf-8") as handle:
            handle.write(report(root, counts, groups, errors))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Report written to {output}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

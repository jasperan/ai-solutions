#!/usr/bin/env python3
"""Label-quality checks for a YOLO detection dataset (run before every training).

Checks (errors fail the run, warnings are reported):
  ERROR  data.yaml path/split folders missing, class ids outside names, malformed lines,
         coordinates outside [0, 1], image without a label file or label without image,
         the same image (SHA-256) in more than one split (data leakage)
  WARN   empty label files, boxes smaller than --min-box of the image side, duplicate boxes
         (same class, IoU > 0.9) in one image, near-duplicate images across splits
         (64-bit difference hash, Hamming distance <= --dhash-dist), strong class imbalance

Dependencies: PyYAML, Pillow, numpy (all installed with ultralytics).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_yaml(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    names = cfg["names"]
    cfg["_names"] = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    return cfg


def split_dirs(cfg: dict, yaml_path: Path) -> dict[str, Path]:
    root = Path(cfg.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    out = {}
    for key in ("train", "val", "test"):
        if cfg.get(key):
            out[key] = (root / cfg[key]).resolve()
    return out


def dhash(path: Path) -> int:
    """64-bit difference hash: robust to re-compression and small resizes."""
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, help="path to data.yaml")
    ap.add_argument("--min-box", type=float, default=0.01, help="warn when w or h is below this fraction")
    ap.add_argument("--dhash-dist", type=int, default=4, help="near-duplicate Hamming distance")
    ap.add_argument("--json", type=Path, help="write a machine-readable report here")
    args = ap.parse_args()

    cfg = load_yaml(args.data)
    names = cfg["_names"]
    errors: list[str] = []
    warns: list[str] = []
    counts: dict[str, Counter] = {}
    sha_seen: dict[str, tuple[str, str]] = {}
    hashes: list[tuple[int, str, str]] = []  # (dhash, split, file)

    for split, img_dir in split_dirs(cfg, args.data).items():
        lbl_dir = img_dir.parent / "labels"
        if not img_dir.is_dir():
            errors.append(f"[{split}] image folder not found: {img_dir}")
            continue
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
        lbls = {p.stem for p in lbl_dir.glob("*.txt")} if lbl_dir.is_dir() else set()
        counts[split] = Counter()
        for stem in sorted(lbls - {p.stem for p in imgs}):
            errors.append(f"[{split}] label without image: {stem}.txt")
        for img in imgs:
            counts[split]["_images"] += 1
            digest = hashlib.sha256(img.read_bytes()).hexdigest()
            if digest in sha_seen:
                other_split, other = sha_seen[digest]
                msg = f"identical image in [{other_split}] {other} and [{split}] {img.name}"
                (errors if other_split != split else warns).append(msg)
            else:
                sha_seen[digest] = (split, img.name)
                hashes.append((dhash(img), split, img.name))
            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.is_file():
                errors.append(f"[{split}] image without label file: {img.name} (use an empty file for background)")
                continue
            rows = []
            for n, line in enumerate(lbl.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                parts = line.split()
                try:
                    if len(parts) != 5:
                        raise ValueError("expected 5 columns 'class cx cy w h'")
                    cls = int(parts[0])
                    box = np.array([float(v) for v in parts[1:]])
                    if not 0 <= cls < len(names):
                        raise ValueError(f"class id {cls} outside 0..{len(names) - 1}")
                    if (box < 0).any() or (box > 1).any() or box[2] == 0 or box[3] == 0:
                        raise ValueError("coordinates must be normalised to (0, 1] (x/y centres, w/h > 0)")
                except ValueError as e:
                    errors.append(f"[{split}] {lbl.name}:{n}: {e}")
                    continue
                rows.append((cls, box))
                counts[split][names[cls]] += 1
                if box[2] < args.min_box or box[3] < args.min_box:
                    warns.append(f"[{split}] {lbl.name}:{n}: tiny box {names[cls]} ({box[2]:.3f} x {box[3]:.3f})")
            if not rows:
                counts[split]["_background"] += 1
                warns.append(f"[{split}] {lbl.name}: no boxes (background image - fine only if intentional)")
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    if rows[i][0] == rows[j][0] and iou(rows[i][1], rows[j][1]) > 0.9:
                        warns.append(f"[{split}] {lbl.name}: duplicate {names[rows[i][0]]} boxes (IoU > 0.9)")

    # near duplicates across splits
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            (h1, s1, f1), (h2, s2, f2) = hashes[i], hashes[j]
            if s1 != s2 and bin(h1 ^ h2).count("1") <= args.dhash_dist:
                warns.append(f"near-duplicate across splits: [{s1}] {f1} ~ [{s2}] {f2}")

    total = Counter()
    for c in counts.values():
        total.update({k: v for k, v in c.items() if not k.startswith("_")})
    if total:
        most, least = max(total.values()), min(total.get(n, 0) for n in names)
        if least == 0 or most / least > 5:
            warns.append(
                f"class imbalance: {dict(total)} (ratio {most / max(least, 1):.1f}:1) - "
                "consider more data for the rare class and check per-class metrics"
            )

    print(f"dataset: {args.data}   classes: {dict(enumerate(names))}")
    print(f"{'split':8}{'images':>8}{'bg':>5}" + "".join(f"{n:>12}" for n in names))
    for split, c in counts.items():
        print(f"{split:8}{c['_images']:>8}{c['_background']:>5}" + "".join(f"{c[n]:>12}" for n in names))
    for w in warns:
        print("WARN ", w)
    for e in errors:
        print("ERROR", e)
    print(f"\n{len(errors)} error(s), {len(warns)} warning(s)")
    if args.json:
        args.json.write_text(json.dumps({"names": names, "counts": {k: dict(v) for k, v in counts.items()},
                                         "errors": errors, "warnings": warns}, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

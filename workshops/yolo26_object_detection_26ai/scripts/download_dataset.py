#!/usr/bin/env python3
"""Download the starter PPE / mask dataset (no login) and convert it to YOLO format.

Source: Hugging Face dataset ``Francesco/mask-wearing-608pr`` (pinned commit), the
Roboflow-100 "mask wearing" set, CC BY 4.0, 149 images at 640x640 in COCO format.
Only the Python standard library is used.

Output layout (what Ultralytics expects)::

    <out>/train/{images,labels}  <out>/valid/{images,labels}  <out>/test/{images,labels}
    <out>/data.yaml              (absolute ``path:``, class names in index order)

Class mapping is done BY NAME, never by position:
    mask      -> 0 mask
    no-mask   -> 1 no_mask
    mask-wearing is the placeholder "super class" Roboflow adds as COCO id 0. It
    has no boxes and is dropped, so the remaining ids are re-numbered.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

REVISION = "5eeeb6796fa3cf668e7c1eda2ee19845c21d8d2c"
URL = f"https://huggingface.co/datasets/Francesco/mask-wearing-608pr/resolve/{REVISION}/dataset.tar.gz"
SHA256 = "e3d69a9fe694286b9cabdac5a2c1f722b92e265dc73d9187a32909d1057d3073"

# source COCO category name -> target class name (None = drop; must have no boxes)
NAME_MAP = {"mask-wearing": None, "mask": "mask", "no-mask": "no_mask"}
TARGET_NAMES = ["mask", "no_mask"]
SPLITS = ("train", "valid", "test")


def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256_of(dest) == SHA256:
        print(f"using cached {dest}")
        return dest
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "yolo26-workshop/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    got = sha256_of(dest)
    if got != SHA256:
        dest.unlink()
        sys.exit(f"checksum mismatch for {dest.name}: expected {SHA256}, got {got}")
    return dest


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def clean_name(file_name: str) -> str:
    """Drop the Roboflow '.rf.<hash>' suffix and unsafe characters."""
    stem, dot, ext = file_name.rpartition(".")
    stem = re.sub(r"\.rf\.[0-9a-f]+$", "", stem)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_-")[:80]
    return f"{stem}.{ext.lower()}"


def convert(tar_path: Path, out: Path) -> dict:
    counts: dict[str, Counter] = {}
    with tarfile.open(tar_path) as tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        for split in SPLITS:
            ann_name = next(n for n in members if n.endswith(f"/{split}/_annotations.coco.json"))
            coco = json.load(tar.extractfile(members[ann_name]))
            cats = {c["id"]: c["name"] for c in coco["categories"]}
            unknown = set(cats.values()) - set(NAME_MAP)
            if unknown:
                sys.exit(f"unmapped source classes {sorted(unknown)}; extend NAME_MAP")
            id_to_target = {
                cid: TARGET_NAMES.index(NAME_MAP[n]) for cid, n in cats.items() if NAME_MAP[n]
            }
            dropped_ids = {cid for cid, n in cats.items() if NAME_MAP[n] is None}

            img_dir, lbl_dir = out / split / "images", out / split / "labels"
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            boxes: dict[int, list[str]] = {im["id"]: [] for im in coco["images"]}
            sizes = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
            counts[split] = Counter()
            for a in coco["annotations"]:
                if a["category_id"] in dropped_ids:
                    sys.exit(f"dropped class {cats[a['category_id']]!r} unexpectedly has boxes")
                w_img, h_img = sizes[a["image_id"]]
                x, y, w, h = a["bbox"]  # COCO: top-left x, y, width, height in pixels
                x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, w_img), min(y + h, h_img)
                if x2 <= x1 or y2 <= y1:
                    continue
                cls = id_to_target[a["category_id"]]
                boxes[a["image_id"]].append(
                    f"{cls} {(x1 + x2) / 2 / w_img:.6f} {(y1 + y2) / 2 / h_img:.6f} "
                    f"{(x2 - x1) / w_img:.6f} {(y2 - y1) / h_img:.6f}"
                )
                counts[split][TARGET_NAMES[cls]] += 1

            used: set[str] = set()
            ann_dir = ann_name.rsplit("/", 1)[0]
            for im in coco["images"]:
                name = clean_name(im["file_name"])
                while name in used:
                    name = f"{Path(name).stem}_{len(used)}{Path(name).suffix}"
                used.add(name)
                data = tar.extractfile(members[f"{ann_dir}/{im['file_name']}"]).read()
                (img_dir / name).write_bytes(data)
                (lbl_dir / f"{Path(name).stem}.txt").write_text(
                    "\n".join(boxes[im["id"]]) + ("\n" if boxes[im["id"]] else "")
                )
            counts[split]["_images"] = len(coco["images"])

    names_yaml = "\n".join(f"  {i}: {n}" for i, n in enumerate(TARGET_NAMES))
    (out / "data.yaml").write_text(
        f"# Generated by download_dataset.py - absolute path so it works from any directory\n"
        f"path: {out.resolve()}\n"
        f"train: train/images\nval: valid/images\ntest: test/images\n"
        f"nc: {len(TARGET_NAMES)}\nnames:\n{names_yaml}\n"
    )
    (out / "LICENSE.txt").write_text(
        "mask-wearing (Roboflow-100 / Hugging Face Francesco/mask-wearing-608pr)\n"
        "Original: https://universe.roboflow.com/object-detection/mask-wearing-608pr\n"
        "License: CC BY 4.0. Converted to YOLO format by download_dataset.py.\n"
    )
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("datasets/ppe_mask"), help="output dataset folder")
    ap.add_argument("--cache", type=Path, default=Path("datasets/.cache"), help="where to keep the download")
    args = ap.parse_args()
    tar_path = fetch(URL, args.cache / "mask-wearing-608pr.tar.gz")
    counts = convert(tar_path, args.out)
    print(f"\nwrote {args.out.resolve()}/data.yaml")
    print(f"{'split':8}{'images':>8}" + "".join(f"{n:>10}" for n in TARGET_NAMES))
    for s in SPLITS:
        print(f"{s:8}{counts[s]['_images']:>8}" + "".join(f"{counts[s][n]:>10}" for n in TARGET_NAMES))


if __name__ == "__main__":
    main()

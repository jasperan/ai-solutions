#!/usr/bin/env python3
"""AI-assisted pre-labelling: let a model draft YOLO labels, then review them as a human.

  python scripts/prelabel.py --weights runs/ppe_v1/weights/best.pt --images new_photos \\
        --out prelabeled --accept 0.7 --review 0.25

For every image a YOLO ``.txt`` is written to <out>/labels/ with the boxes whose confidence is >= --review.
review.csv lists each box and a decision band:
    auto    confidence >= --accept   -> spot-check only
    review  --review <= conf < --accept -> a human MUST look at it
Images with no box at all are listed as ``empty`` (is it really background, or did the model miss people?).
Upload <out>/images + <out>/labels to your labelling tool (Roboflow, Label Studio, OCI Data Labeling imports
YOLO/COCO), correct the drafts, export, then run scripts/check_labels.py.

The model that drafts labels must use the class names of your target dataset (bootstrap it by training
on a few hundred hand-labelled images first), or map names with --map MODEL_NAME=TARGET_NAME.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

from common import pick_device

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--weights", required=True)
ap.add_argument("--images", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--classes", nargs="+", help="target class names in index order (default: the model's)")
ap.add_argument("--map", action="append", default=[], metavar="MODEL_NAME=TARGET_NAME")
ap.add_argument("--accept", type=float, default=0.7)
ap.add_argument("--review", type=float, default=0.25)
ap.add_argument("--truth", type=Path, help="folder with human labels (.txt) of the same images: measures agreement per band")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--device", default="auto")
a = ap.parse_args()

model = YOLO(a.weights)
target = a.classes or [model.names[i] for i in sorted(model.names)]
rename = dict(m.split("=", 1) for m in a.map)
(a.out / "images").mkdir(parents=True, exist_ok=True)
(a.out / "labels").mkdir(parents=True, exist_ok=True)


def iou(a, b):  # boxes as (cx, cy, w, h), normalised
    ix = max(0.0, min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2))
    iy = max(0.0, min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


rows, bands, agree, human_total, human_found = [], Counter(), Counter(), 0, 0
paths = sorted(p for p in a.images.iterdir() if p.suffix.lower() in IMG_EXT)
for img in paths:
    r = model.predict(str(img), conf=a.review, imgsz=a.imgsz, device=pick_device(a.device), verbose=False)[0]
    shutil.copy2(img, a.out / "images" / img.name)
    lines, drafted = [], []
    for (cx, cy, w, h), c, p in zip(r.boxes.xywhn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        name = rename.get(model.names[int(c)], model.names[int(c)])
        if name not in target:
            continue
        band = "auto" if p >= a.accept else "review"
        bands[band] += 1
        lines.append(f"{target.index(name)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        rows.append([img.name, name, f"{p:.3f}", band])
        drafted.append((band, target.index(name), (cx, cy, w, h)))
    if a.truth:
        lbl = a.truth / f"{img.stem}.txt"
        human = [(int(r[0]), tuple(map(float, r[1:]))) for r in (ln.split() for ln in lbl.read_text().splitlines()) if r] if lbl.is_file() else []
        human_total += len(human)
        for band, cls_id, box in drafted:
            agree[(band, "boxes")] += 1
            agree[(band, "correct")] += any(hc == cls_id and iou(hb, box) >= 0.5 for hc, hb in human)
        human_found += sum(any(dc == hc and iou(db, hb) >= 0.5 for _, dc, db in drafted) for hc, hb in human)
    if not lines:
        rows.append([img.name, "", "", "empty"])
        bands["empty"] += 1
    (a.out / "labels" / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

with open(a.out / "review.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "class", "confidence", "band"])
    w.writerows(rows)
need = len({r[0] for r in rows if r[3] in ("review", "empty")})
print(f"{len(paths)} images pre-labelled -> {a.out}; boxes by band: {dict(bands)}; images needing human review: {need}")
if a.truth:
    print("agreement with human labels (same class, IoU >= 0.5):")
    for band in ("auto", "review"):
        n = agree[(band, "boxes")]
        print(f"  {band:7} {n:4d} drafted boxes, {agree[(band, 'correct')]:4d} correct ({100 * agree[(band, 'correct')] / max(n, 1):.0f} %)")
    print(f"  human boxes found by the draft: {human_found} of {human_total} ({100 * human_found / max(human_total, 1):.0f} %)")

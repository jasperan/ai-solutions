#!/usr/bin/env python3
"""Measure what data augmentation is worth: train the same model with and without it.

For every seed and every preset ("no_aug", "default") this trains a fresh Ultralytics model
with identical epochs / image size / seed, then evaluates best.pt on the validation split
(used to pick best.pt) and on the held-out test split. Results go to <project>/summary.csv
and are printed as a Markdown table (mean +/- sample std over seeds).

  python scripts/train_compare.py --data datasets/ppe_mask/data.yaml --epochs 30 --seeds 0 1 2

Small datasets give noisy numbers: look at the spread across seeds before drawing conclusions.
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
import time
from pathlib import Path

from ultralytics import YOLO

from common import pick_device

# Ultralytics detect-time augmentation switches. "default" leaves Ultralytics' own recipe untouched.
PRESETS = {
    "no_aug": dict(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, degrees=0.0, translate=0.0, scale=0.0, shear=0.0,
                   perspective=0.0, flipud=0.0, fliplr=0.0, mosaic=0.0, mixup=0.0, cutmix=0.0,
                   copy_paste=0.0, close_mosaic=0),
    "default": {},
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--presets", nargs="+", default=list(PRESETS), choices=list(PRESETS))
    ap.add_argument("--project", default="runs/aug_compare")
    args = ap.parse_args()

    device = pick_device(args.device)
    # Ultralytics nests a *relative* project under runs/detect/; an absolute path is used as given.
    args.project = str(Path(args.project).resolve())
    rows = []
    for seed in args.seeds:
        for preset in args.presets:
            name = f"{preset}_seed{seed}"
            t0 = time.time()
            model = YOLO(args.model)
            model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=device,
                        seed=seed, project=args.project, name=name, exist_ok=True, plots=False, workers=2,
                        verbose=False, **PRESETS[preset])
            train_min = (time.time() - t0) / 60
            best = YOLO(Path(model.trainer.best))
            row = {"preset": preset, "seed": seed, "train_min": round(train_min, 2)}
            for split in ("val", "test"):
                m = best.val(data=args.data, split=split, imgsz=args.imgsz, device=device, plots=False,
                             verbose=False, project=args.project, name=f"{name}_{split}", exist_ok=True)
                row[f"{split}_map50"] = round(float(m.box.map50), 4)
                row[f"{split}_map50_95"] = round(float(m.box.map), 4)
                row[f"{split}_p"] = round(float(m.box.mp), 4)
                row[f"{split}_r"] = round(float(m.box.mr), 4)
            rows.append(row)
            print(row, flush=True)

    out = Path(args.project)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def ms(vals: list[float]) -> str:
        return f"{st.mean(vals):.3f} ± {st.stdev(vals):.3f}" if len(vals) > 1 else f"{vals[0]:.3f}"

    print(f"\ndevice={device} epochs={args.epochs} imgsz={args.imgsz} seeds={args.seeds}\n")
    print("| preset | val mAP50 | val mAP50-95 | test mAP50 | test mAP50-95 | minutes/run |")
    print("|---|---|---|---|---|---|")
    for preset in args.presets:
        r = [x for x in rows if x["preset"] == preset]
        print(f"| {preset} | {ms([x['val_map50'] for x in r])} | {ms([x['val_map50_95'] for x in r])} | "
              f"{ms([x['test_map50'] for x in r])} | {ms([x['test_map50_95'] for x in r])} | "
              f"{st.mean(x['train_min'] for x in r):.1f} |")


if __name__ == "__main__":
    main()

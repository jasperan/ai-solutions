#!/usr/bin/env python3
"""Evaluate a trained model: per-class metrics plus a simple error analysis.

  python scripts/evaluate.py --weights runs/ppe_v1/weights/best.pt --data datasets/ppe_mask/data.yaml --split test

Prints precision / recall / mAP50 / mAP50-95 per class (Ultralytics validation), then matches
predictions to ground truth at IoU >= 0.5 (class-aware, greedy by confidence) and lists the images with
the most missed boxes (FN) and false alarms (FP), so you know which images to inspect or re-label.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO

from common import pick_device

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def xywhn_to_xyxy(a: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.stack([(a[:, 0] - a[:, 2] / 2) * w, (a[:, 1] - a[:, 3] / 2) * h,
                     (a[:, 0] + a[:, 2] / 2) * w, (a[:, 1] + a[:, 3] / 2) * h], 1)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="threshold for the FN/FP analysis")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--plot", type=Path, help="save the confusion matrix as a PNG here")
    args = ap.parse_args()

    device = pick_device(args.device)
    model = YOLO(args.weights)
    names = model.names
    m = model.val(data=args.data, split=args.split, imgsz=args.imgsz, device=device, plots=False, verbose=False)
    print(f"\n{args.split} split, device={device}")
    print(f"{'class':12}{'P':>8}{'R':>8}{'mAP50':>8}{'mAP50-95':>10}")
    per_class = {}
    for i, ci in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        per_class[names[int(ci)]] = dict(p=float(p), r=float(r), map50=float(ap50), map50_95=float(ap))
        print(f"{names[int(ci)]:12}{p:8.3f}{r:8.3f}{ap50:8.3f}{ap:10.3f}")
    print(f"{'all':12}{m.box.mp:8.3f}{m.box.mr:8.3f}{m.box.map50:8.3f}{m.box.map:10.3f}")

    cfg = yaml.safe_load(Path(args.data).read_text())
    root = Path(cfg.get("path", Path(args.data).parent))
    img_dir = (root / cfg[args.split]).resolve()
    lbl_dir = img_dir.parent / "labels"
    stats = {}
    nc = len(names)
    cm = np.zeros((nc + 1, nc + 1), dtype=int)  # rows: truth, columns: prediction; last index = background
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT):
        rows = [ln.split() for ln in (lbl_dir / f"{img.stem}.txt").read_text().splitlines() if ln.strip()]
        r = model.predict(str(img), conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
        h, w = r.orig_shape
        gt = np.array(rows, dtype=float).reshape(-1, 5)
        g_box, g_cls = xywhn_to_xyxy(gt[:, 1:], w, h), gt[:, 0].astype(int)
        p_box, p_cls = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
        order = np.argsort(-r.boxes.conf.cpu().numpy())
        matched, tp, wrong_cls, used_pred = set(), 0, 0, set()
        ious = iou_matrix(p_box, g_box) if len(p_box) and len(g_box) else np.zeros((len(p_box), len(g_box)))
        for pi in order:
            cand = [(ious[pi, gi], gi) for gi in range(len(g_box)) if gi not in matched and ious[pi, gi] >= 0.5]
            if not cand:
                continue
            same = [c for c in cand if g_cls[c[1]] == p_cls[pi]]
            if same:
                gi = max(same)[1]
                matched.add(gi); tp += 1
            else:
                gi = max(cand)[1]
                wrong_cls += 1
                matched.add(gi)
            used_pred.add(pi)
            cm[g_cls[gi], p_cls[pi]] += 1
        for pi in range(len(p_box)):
            if pi not in used_pred:
                cm[nc, p_cls[pi]] += 1
        for gi in range(len(g_box)):
            if gi not in matched:
                cm[g_cls[gi], nc] += 1
        stats[img.name] = dict(gt=len(g_box), tp=tp, fn=len(g_box) - len(matched), fp=len(p_box) - tp - wrong_cls,
                               wrong_class=wrong_cls)
    tot = {k: sum(s[k] for s in stats.values()) for k in ("gt", "tp", "fn", "fp", "wrong_class")}
    print(f"\nerror analysis at conf>={args.conf}, IoU>=0.5: {tot}")
    for key, title in (("fn", "most missed boxes"), ("fp", "most false alarms"), ("wrong_class", "most wrong-class boxes")):
        worst = sorted(stats.items(), key=lambda kv: -kv[1][key])[: args.top]
        listed = ", ".join(f"{n} ({s[key]})" for n, s in worst if s[key])
        print(f"{title}: {listed or 'none'}")
    labels = [names[i] for i in sorted(names)] + ["background"]
    print(f"\nconfusion matrix at conf>={args.conf} (rows = truth, columns = prediction)")
    print(f"{'':12}" + "".join(f"{n:>12}" for n in labels))
    for i, n in enumerate(labels):
        print(f"{n:12}" + "".join(f"{cm[i, j]:12d}" for j in range(nc + 1)))
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5), dpi=120)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(nc + 1), labels); ax.set_yticks(range(nc + 1), labels)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{args.split} split, conf >= {args.conf}, IoU >= 0.5")
        for i in range(nc + 1):
            for j in range(nc + 1):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.tight_layout()
        fig.savefig(args.plot)
        print(f"saved {args.plot}")
    if args.json:
        args.json.write_text(json.dumps({"per_class": per_class, "all": dict(map50=float(m.box.map50), map50_95=float(m.box.map)),
                                         "errors": tot, "confusion_matrix": cm.tolist(), "per_image": stats}, indent=2))


if __name__ == "__main__":
    main()

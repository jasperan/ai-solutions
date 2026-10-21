#!/usr/bin/env python3
"""Rename / merge / reorder classes of a YOLO dataset BY NAME and rewrite its labels.

Editing ``names:`` in data.yaml only relabels the numbers. If the class order of your
export differs from the order you want (exports are often alphabetical), every box gets
the wrong class and nothing fails. This script maps old NAME -> new NAME instead:

  python scripts/remap_classes.py datasets/export/data.yaml datasets/merged \\
      --names mask no_mask --map NoMask=no_mask --map "No Mask=no_mask" --map Mask=mask

* ``--names`` is the final class list in index order.
* ``--map OLD=NEW`` is optional for classes whose name is already in ``--names``.
  Several OLD names may map to one NEW name (merge). ``OLD=`` (empty) drops the class.
* Images are copied, labels are rewritten, and a data.yaml with an absolute ``path:`` is written.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src_yaml", type=Path)
    ap.add_argument("dst", type=Path, help="output dataset folder (created)")
    ap.add_argument("--names", nargs="+", required=True, help="final class names in index order")
    ap.add_argument("--map", action="append", default=[], metavar="OLD=NEW")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.src_yaml.read_text())
    n = cfg["names"]
    old_names = [n[i] for i in sorted(n)] if isinstance(n, dict) else list(n)
    renames = dict(m.split("=", 1) for m in args.map)

    index: dict[int, int | None] = {}
    for old_id, old in enumerate(old_names):
        new = renames.get(old, old)
        if new == "":
            index[old_id] = None
        elif new in args.names:
            index[old_id] = args.names.index(new)
        else:
            sys.exit(f"source class {old!r} -> {new!r} is not in --names {args.names}; add a --map for it")
    print("class remap:", {f"{i}:{old_names[i]}": (None if j is None else f"{j}:{args.names[j]}") for i, j in index.items()})

    root = Path(cfg.get("path", args.src_yaml.parent))
    if not root.is_absolute():
        root = (args.src_yaml.parent / root).resolve()
    args.dst.mkdir(parents=True, exist_ok=True)
    out_cfg = {"path": str(args.dst.resolve())}
    totals: Counter = Counter()
    for key in ("train", "val", "test"):
        if not cfg.get(key):
            continue
        src_img = (root / cfg[key]).resolve()
        src_lbl = src_img.parent / "labels"
        split = src_img.parent.name
        (args.dst / split / "images").mkdir(parents=True, exist_ok=True)
        (args.dst / split / "labels").mkdir(parents=True, exist_ok=True)
        for img in sorted(p for p in src_img.iterdir() if p.suffix.lower() in IMG_EXT):
            shutil.copy2(img, args.dst / split / "images" / img.name)
            rows = []
            lbl = src_lbl / f"{img.stem}.txt"
            for line in lbl.read_text().splitlines() if lbl.is_file() else []:
                parts = line.split()
                if not parts:
                    continue
                new_id = index[int(parts[0])]
                if new_id is not None:
                    rows.append(" ".join([str(new_id), *parts[1:]]))
                    totals[args.names[new_id]] += 1
            (args.dst / split / "labels" / f"{img.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        out_cfg[key] = f"{split}/images"
    out_cfg["nc"] = len(args.names)
    out_cfg["names"] = dict(enumerate(args.names))
    (args.dst / "data.yaml").write_text(yaml.safe_dump(out_cfg, sort_keys=False))
    print(f"wrote {args.dst / 'data.yaml'}; boxes per class: {dict(totals)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

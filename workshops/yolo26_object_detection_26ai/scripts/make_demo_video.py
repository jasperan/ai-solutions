#!/usr/bin/env python3
"""Build a short demo video from a folder of images (a stand-in when you have no webcam).

  python scripts/make_demo_video.py datasets/ppe_mask/test/images demo.mp4 --seconds-per-image 1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("images", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--seconds-per-image", type=float, default=1.0)
ap.add_argument("--fps", type=int, default=25)
ap.add_argument("--size", type=int, default=640)
a = ap.parse_args()

paths = sorted(p for p in a.images.iterdir() if p.suffix.lower() in IMG_EXT)
if not paths:
    raise SystemExit(f"no images in {a.images}")
writer = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (a.size, a.size))
for p in paths:
    img = cv2.resize(cv2.imread(str(p)), (a.size, a.size))
    for _ in range(max(1, round(a.seconds_per_image * a.fps))):
        writer.write(img)
writer.release()
print(f"wrote {a.out} ({len(paths)} images, {a.size}x{a.size} @ {a.fps} fps)")

#!/usr/bin/env python3
"""Real-time object detection with a trained Ultralytics YOLO model.

  python scripts/infer.py --weights best.pt --source 0                 # webcam 0 (needs --show or --save)
  python scripts/infer.py --weights best.pt --source clip.mp4 --save out.mp4
  python scripts/infer.py --weights best.pt --source datasets/ppe_mask/test/images --save out_images

Colour handling: OpenCV (cv2) frames are BGR and Ultralytics expects BGR for numpy input, so
frames go to the model untouched; box colours are BGR tuples (see common.PALETTE_BGR).

FPS is the wall-clock rate of the whole loop (capture + inference + drawing + display), averaged
over the last 30 frames; "inf" is the model time per frame reported by Ultralytics.

Optional --events FILE writes one JSON line per frame (input of db/store_events.py).
Only needs: ultralytics, opencv-python, numpy (all installed by requirements.txt).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common import PALETTE_BGR, pick_device

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def draw(frame: np.ndarray, boxes: np.ndarray, cls: np.ndarray, conf: np.ndarray, names: dict, hud: list[str]) -> np.ndarray:
    for (x1, y1, x2, y2), c, p in zip(boxes.astype(int), cls.astype(int), conf):
        color = PALETTE_BGR[c % len(PALETTE_BGR)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{names[c]} {p:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y1 - th - base, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 4, top + th + base), color, -1)
        cv2.putText(frame, label, (x1 + 2, top + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if hud:  # drawn every frame, also when nothing is detected
        box_w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0] for t in hud) + 16
        box_h = 8 + 22 * len(hud)
        roi = frame[0:box_h, 0:box_w]
        frame[0:box_h, 0:box_w] = (roi * 0.35).astype(frame.dtype)  # darken a panel behind the text
        for i, line in enumerate(hud):
            cv2.putText(frame, line, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def frames(source: str):
    """Yield (frame_no, name, BGR frame) from a webcam index, a video file, an image or a folder."""
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        label = f"webcam{source}"
    elif Path(source).is_dir() or Path(source).suffix.lower() in IMG_EXT:
        paths = sorted(p for p in Path(source).iterdir() if p.suffix.lower() in IMG_EXT) if Path(source).is_dir() else [Path(source)]
        for n, p in enumerate(paths):
            img = cv2.imread(str(p))
            if img is None:
                print(f"skipping unreadable image {p}", file=sys.stderr)
                continue
            yield n, str(p), img
        return
    else:
        cap = cv2.VideoCapture(source)
        label = Path(source).name
    if not cap.isOpened():
        sys.exit(
            f"cannot open source {source!r}. For a webcam check the index (0, 1, ...) and, on macOS, that your "
            "terminal is allowed to use the camera (System Settings > Privacy & Security > Camera)."
        )
    n = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield n, label, img
            n += 1
    finally:
        cap.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", default="0", help="webcam index, video file, image file or image folder")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--show", action="store_true", help="open a window (press q to quit)")
    ap.add_argument("--save", help="output .mp4 for video/webcam sources, output folder for images")
    ap.add_argument("--events", help="write per-frame detections as JSON lines")
    ap.add_argument("--save-frames", help="folder for raw frames referenced by --events")
    ap.add_argument("--frame-every", type=int, default=1, help="with --save-frames: keep every Nth frame")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
    ap.add_argument("--stop-after", type=float, default=0, help="stop after N seconds (webcam demos)")
    args = ap.parse_args()

    is_images = not args.source.isdigit() and (Path(args.source).is_dir() or Path(args.source).suffix.lower() in IMG_EXT)
    if args.source.isdigit() and not (args.show or args.save or args.events):
        sys.exit("a webcam source needs --show, --save or --events, otherwise the output would be discarded")

    device = pick_device(args.device)
    model = YOLO(args.weights)
    names = model.names
    print(f"model={args.weights} classes={names} device={device} source={args.source}")

    writer = None
    out_dir = None
    if args.save and is_images:
        out_dir = Path(args.save)
        out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_frames:
        Path(args.save_frames).mkdir(parents=True, exist_ok=True)
    events = open(args.events, "w") if args.events else None

    totals: Counter = Counter()
    loop_times: deque[float] = deque(maxlen=30)
    inf_ms: list[float] = []
    n_frames = 0
    t_start = t_prev = time.perf_counter()
    for frame_no, name, frame in frames(args.source):
        r = model.predict(frame, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        inf_ms.append(r.speed["inference"])
        per_frame = Counter(names[int(c)] for c in cls)
        totals.update(per_frame)

        if events:
            frame_file = name if is_images else None
            if args.save_frames and not is_images and frame_no % args.frame_every == 0:
                frame_file = str(Path(args.save_frames) / f"{Path(name).stem}_{frame_no:06d}.jpg")
                cv2.imwrite(frame_file, frame)
            h, w = frame.shape[:2]
            events.write(json.dumps({
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "source": name, "frame_no": frame_no, "frame_file": frame_file, "width": w, "height": h,
                "detections": [
                    {"class": names[int(c)], "confidence": round(float(p), 4), "box": [round(float(v), 1) for v in b]}
                    for b, c, p in zip(boxes, cls, conf)
                ],
            }) + "\n")

        now = time.perf_counter()
        loop_times.append(now - t_prev)
        t_prev = now
        fps = len(loop_times) / sum(loop_times) if sum(loop_times) > 0 else 0.0
        hud = [f"FPS {fps:4.1f}  inf {r.speed['inference']:.0f} ms"] + [f"{names[i]}: {per_frame.get(names[i], 0)}" for i in sorted(names)]
        out = draw(frame.copy(), boxes, cls, conf, names, hud)

        if out_dir is not None:
            cv2.imwrite(str(out_dir / Path(name).name), out)
        elif args.save:
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
            writer.write(out)
        if args.show:
            cv2.imshow("YOLO26 detections (q to quit)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n_frames += 1
        if (args.max_frames and n_frames >= args.max_frames) or (args.stop_after and now - t_start >= args.stop_after):
            break

    elapsed = time.perf_counter() - t_start
    if writer:
        writer.release()
    if events:
        events.close()
    if args.show:
        cv2.destroyAllWindows()
    if n_frames == 0:
        sys.exit("no frames were read from the source")
    print(f"frames={n_frames} wall={elapsed:.2f}s avg_fps={n_frames / elapsed:.1f} "
          f"avg_inference_ms={np.mean(inf_ms):.1f} detections={dict(totals)}")


if __name__ == "__main__":
    main()

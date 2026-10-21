#!/usr/bin/env python3
"""Load detection events (from scripts/infer.py --events) into Oracle AI Database 26ai.

  python db/store_events.py --events events.jsonl --weights runs/ppe_v1/weights/best.pt

Per frame it inserts one FRAMES row (with a float32 embedding of the frame computed by the same YOLO model,
L2-normalised) and one DETECTIONS row per box. Frames without a saved image file are stored without embedding.
"""
from __future__ import annotations

import argparse
import array
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import oracledb
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import pick_device  # noqa: E402
from dbconn import connect  # noqa: E402


def embed_frames(model: YOLO, files: list[str], imgsz: int, device: str, batch: int = 16) -> list[array.array]:
    out = []
    for i in range(0, len(files), batch):
        for v in model.embed(files[i : i + batch], imgsz=imgsz, device=device, verbose=False):
            v = v.cpu().numpy().astype(np.float32).ravel()
            out.append(array.array("f", (v / (np.linalg.norm(v) + 1e-12)).tolist()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--weights", required=True, help="model used for the embeddings (use the one that made the events)")
    ap.add_argument("--conf", type=float, help="confidence threshold used for the run (stored for reference)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    events = [json.loads(ln) for ln in a.events.read_text().splitlines() if ln.strip()]
    if not events:
        sys.exit("no events in file")
    model = YOLO(a.weights)
    with_file = [i for i, e in enumerate(events) if e.get("frame_file") and Path(e["frame_file"]).is_file()]
    vectors = dict(zip(with_file, embed_frames(model, [events[i]["frame_file"] for i in with_file], a.imgsz, pick_device(a.device))))
    print(f"{len(events)} frames, {len(vectors)} embeddings computed ({len(next(iter(vectors.values()))) if vectors else 0} dims)")

    with connect() as conn, conn.cursor() as cur:
        run_id = cur.var(int)
        cur.execute(
            "insert into detection_runs (model_name, source_name, conf_threshold) values (:m, :s, :c) "
            "returning run_id into :rid",
            m=Path(a.weights).name, s=events[0]["source"], c=a.conf, rid=run_id,
        )
        rid = run_id.getvalue()[0]
        n_det = 0
        for i, e in enumerate(events):
            fid = cur.var(int)
            cur.setinputsizes(emb=oracledb.DB_TYPE_VECTOR)
            cur.execute(
                "insert into frames (run_id, source_name, frame_no, captured_at, frame_file, width, height, embedding) "
                "values (:r, :s, :n, :t, :f, :w, :h, :emb) returning frame_id into :fid",
                r=rid, s=e["source"], n=e["frame_no"], t=datetime.fromisoformat(e["ts"]), f=e.get("frame_file"),
                w=e["width"], h=e["height"], emb=vectors.get(i), fid=fid,
            )
            rows = [(fid.getvalue()[0], d["class"], d["confidence"], *d["box"]) for d in e["detections"]]
            if rows:
                cur.executemany(
                    "insert into detections (frame_id, class_name, confidence, x1, y1, x2, y2) "
                    "values (:1, :2, :3, :4, :5, :6, :7)", rows)
                n_det += len(rows)
        conn.commit()
    print(f"stored run {rid}: {len(events)} frames, {n_det} detections")


if __name__ == "__main__":
    main()

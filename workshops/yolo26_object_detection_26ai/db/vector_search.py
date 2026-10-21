#!/usr/bin/env python3
"""AI Vector Search over stored frame embeddings.

  python db/vector_search.py --weights best.pt --image query.jpg --top 5
  python db/vector_search.py --weights best.pt --image query.jpg --class-name no_mask   # similar AND has a no_mask box
  python db/vector_search.py --duplicates 0.02                                          # near-identical frame pairs

The query image is embedded with the same model that embedded the stored frames (cosine distance,
0 = identical direction). With a few hundred frames exact search is instant; for millions create a vector index.
"""
from __future__ import annotations

import argparse
import array
import sys
from pathlib import Path

import numpy as np
import oracledb
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import pick_device  # noqa: E402
from dbconn import connect  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights")
    ap.add_argument("--image", type=Path)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--class-name", help="only frames that contain at least one detection of this class")
    ap.add_argument("--duplicates", type=float, metavar="MAX_DISTANCE", help="list frame pairs closer than this")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    with connect() as conn, conn.cursor() as cur:
        if a.duplicates is not None:
            cur.execute(
                """select x.frame_id, x.source_name, y.frame_id, y.source_name,
                          round(vector_distance(x.embedding, y.embedding, cosine), 4) as dist
                     from frames x join frames y on x.frame_id < y.frame_id
                    where vector_distance(x.embedding, y.embedding, cosine) < :t
                    order by dist fetch first 20 rows only""", t=a.duplicates)
            print("frame_a | source_a | frame_b | source_b | cosine_distance")
            for r in cur:
                print(" | ".join(map(str, r)))
            return
        if not (a.weights and a.image):
            sys.exit("--weights and --image are required unless --duplicates is used")
        v = YOLO(a.weights).embed(str(a.image), imgsz=a.imgsz, device=pick_device(a.device), verbose=False)[0]
        v = v.cpu().numpy().astype(np.float32).ravel()
        q = array.array("f", (v / (np.linalg.norm(v) + 1e-12)).tolist())
        cur.setinputsizes(q=oracledb.DB_TYPE_VECTOR)
        cur.execute(
            """select f.frame_id, f.source_name, f.frame_no, f.frame_file,
                      round(vector_distance(f.embedding, :q, cosine), 4) as dist
                 from frames f
                where f.embedding is not null
                  and (:cls is null or exists (select 1 from detections d
                                                where d.frame_id = f.frame_id and d.class_name = :cls))
                order by vector_distance(f.embedding, :q, cosine)
                fetch first :k rows only""", q=q, cls=a.class_name, k=a.top)
        print("frame_id | source | frame_no | frame_file | cosine_distance")
        for r in cur:
            print(" | ".join(map(str, r)))


if __name__ == "__main__":
    main()

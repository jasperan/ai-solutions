#!/usr/bin/env bash
# CI-friendly smoke test of the whole core path on the real (tiny) dataset. CPU only, a few minutes.
# Needs internet once (dataset from Hugging Face, yolo26n.pt from GitHub). No API keys.
# Database steps run only when DB_DSN and DB_PASSWORD point at an Oracle AI Database with db/schema.sql applied or
# applicable (a local Free container is fine); otherwise they are skipped and say so.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=smoke_out
rm -rf "$OUT" && mkdir -p "$OUT"

echo "== 1. dataset"
$PY scripts/download_dataset.py --out "$OUT/ds" --cache datasets/.cache
echo "== 2. label checks (must pass), then a deliberately broken copy (must fail)"
$PY scripts/check_labels.py "$OUT/ds/data.yaml"
cp -r "$OUT/ds" "$OUT/ds_bad"
sed -i.bak "s#^path: .*#path: $PWD/$OUT/ds_bad#" "$OUT/ds_bad/data.yaml"
echo "7 0.5 0.5 0.1 0.1" >> "$OUT/ds_bad/train/labels/$(ls "$OUT/ds_bad/train/labels" | head -1)"
if $PY scripts/check_labels.py "$OUT/ds_bad/data.yaml" >/dev/null; then echo "check_labels missed a bad class id"; exit 1; fi
echo "   broken copy correctly rejected"
echo "== 3. train (1 epoch, 320 px, CPU)"
$PY - <<PYEOF
from ultralytics import YOLO
YOLO("yolo26n.pt").train(data="$OUT/ds/data.yaml", epochs=1, imgsz=320, batch=16, device="cpu", workers=2,
                         project="$PWD/$OUT/runs", name="smoke", exist_ok=True, plots=False, verbose=False)
PYEOF
W="$OUT/runs/smoke/weights/best.pt"
echo "== 4. evaluate"
$PY scripts/evaluate.py --weights "$W" --data "$OUT/ds/data.yaml" --split test --imgsz 320 --conf 0.05 --device cpu --json "$OUT/eval.json"
echo "== 5. augmentation comparison (1 epoch each)"
$PY scripts/train_compare.py --data "$OUT/ds/data.yaml" --epochs 1 --imgsz 320 --device cpu --project "$OUT/aug"
echo "== 6. inference: images, video, events"
$PY scripts/infer.py --weights "$W" --source "$OUT/ds/test/images" --save "$OUT/annotated" --conf 0.05 --imgsz 320 --device cpu
$PY scripts/make_demo_video.py "$OUT/ds/test/images" "$OUT/demo.mp4" --seconds-per-image 0.4
$PY scripts/infer.py --weights "$W" --source "$OUT/demo.mp4" --save "$OUT/demo_out.mp4" --conf 0.05 --imgsz 320 \
  --device cpu --events "$OUT/events.jsonl" --save-frames "$OUT/frames" --frame-every 5
echo "== 7. AI-assisted pre-labelling"
$PY scripts/prelabel.py --weights "$W" --images "$OUT/ds/test/images" --out "$OUT/prelabeled" --accept 0.5 --review 0.05 --imgsz 320 --device cpu
if [ -n "${DB_DSN:-}" ] && [ -n "${DB_PASSWORD:-}" ]; then
  echo "== 8. Oracle AI Database: schema, events, vector search, analytics"
  $PY db/run_sql.py db/drop_schema.sql --keep-going >/dev/null 2>&1 || true
  $PY db/run_sql.py db/schema.sql --define DIM=256 >/dev/null
  $PY db/store_events.py --events "$OUT/events.jsonl" --weights "$W" --conf 0.05 --imgsz 320 --device cpu
  Q=$(ls "$OUT"/frames/*.jpg | head -1)
  $PY db/vector_search.py --weights "$W" --image "$Q" --top 3 --imgsz 320 --device cpu
  $PY db/vector_search.py --duplicates 0.05
  $PY db/run_sql.py db/analytics_queries.sql
  $PY db/genai_summary.py --dry-run | head -5
else
  echo "== 8. database steps skipped (set DB_DSN and DB_PASSWORD to run them)"
fi
echo "SMOKE OK"

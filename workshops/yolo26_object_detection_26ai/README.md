# Build a Real-Time Object Detector with YOLO26, OCI and Oracle AI Database 26ai

Code for the LiveLabs workshop of the same name (guide: `object-detection-yolo26-26ai` in
[oracle-livelabs/analytics-ai](https://github.com/oracle-livelabs/analytics-ai)). It replaces the two older
workshops in this repository, `mask_detection_labeling` (WMS 11413) and `mask_detection_training` (WMS 11414), which
used YOLOv5 and a dataset that required a Roboflow login.

You will take a small, ready-made dataset (people with and without a face mask, framed as a PPE / safety-compliance
check), check and extend its labels, fine-tune Ultralytics **YOLO26**, measure what data augmentation is worth, run
real-time detection on a webcam, video or images, and store the detections in **Oracle AI Database 26ai** where you
ask questions in plain English (Select AI) and search frames by similarity (AI Vector Search).

## Layout

| Path | What it does |
| --- | --- |
| `scripts/download_dataset.py` | Downloads the public dataset (no login, pinned revision, SHA-256 checked) and converts it to YOLO format with an absolute-path `data.yaml` |
| `scripts/check_labels.py` | Label-quality gate: class ids, coordinates, missing/orphan labels, duplicates, train/val/test leakage, imbalance |
| `scripts/remap_classes.py` | Renames, merges and reorders classes by name (never by position) when you combine or import datasets |
| `scripts/prelabel.py` | AI-assisted pre-labelling with confidence bands for human review |
| `scripts/train_compare.py` | Trains with and without augmentation over several seeds and prints a results table |
| `scripts/evaluate.py` | Per-class metrics and an error analysis (missed boxes, false alarms, wrong class) |
| `scripts/infer.py` | Webcam / video / image detection with correct colours, real FPS and an optional event log |
| `scripts/make_demo_video.py` | Builds a test video from images when you have no webcam |
| `scripts/smoke.sh` | End-to-end test of everything above (and the database steps when a database is configured) |
| `db/` | Schema, event loader, vector search, analytics SQL, Select AI scripts, optional GenAI summary |

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_dataset.py            # -> datasets/ppe_mask
python scripts/check_labels.py datasets/ppe_mask/data.yaml
yolo detect train model=yolo26n.pt data=$PWD/datasets/ppe_mask/data.yaml epochs=50 imgsz=640 batch=16 \
     device=mps project=$PWD/runs name=ppe_v1        # device=0 on an NVIDIA GPU, device=cpu otherwise
python scripts/infer.py --weights runs/ppe_v1/weights/best.pt --source 0 --show   # webcam
```

Use `device=cpu` and `epochs=1 imgsz=320` for a one-minute sanity check.

## Smoke test

```bash
bash scripts/smoke.sh                       # no database
DB_DSN=localhost:15210/FREEPDB1 DB_PASSWORD=... bash scripts/smoke.sh   # also exercises the database scripts
```

A local Oracle AI Database Free container is enough for everything in `db/` except Select AI, which needs an
Autonomous AI Database and an OCI Generative AI key:

```bash
docker run -d --name yolo26-free -p 15210:1521 -e ORACLE_PASSWORD=<admin-pw> \
  -e APP_USER=yolo26 -e APP_USER_PASSWORD=<app-pw> gvenzl/oracle-free:23.26.3-slim-faststart
```

## Dataset and licence

`mask-wearing-608pr` from the Roboflow-100 benchmark, mirrored on Hugging Face as
`Francesco/mask-wearing-608pr` (CC BY 4.0, 149 images: 105 train / 29 valid / 15 test; 2 classes after dropping the
empty Roboflow placeholder class). It is small on purpose, so the workshop runs on a laptop; expect modest accuracy.

## Platform notes

* Tested with Python 3.12, `ultralytics 8.4.183`, `torch 2.14.1` on macOS arm64. The pins are plain PyPI releases that also exist for Linux x86_64 (not run there in this build).
* Ultralytics resolves a **relative** `project=` under `runs/detect/`. Pass an absolute path (`project=$PWD/runs`).
* The scripts use only the packages in `requirements.txt`. No API key is needed except for the optional
  Select AI and GenAI summary labs.

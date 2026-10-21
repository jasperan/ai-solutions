# Core path of the workshop. `make smoke` needs internet once (dataset + yolo26n.pt) and no API keys.
PY ?= python
DATA ?= datasets/ppe_mask/data.yaml

.PHONY: data check smoke clean
data:
	$(PY) scripts/download_dataset.py
check: data
	$(PY) scripts/check_labels.py $(DATA)
smoke:
	bash scripts/smoke.sh
clean:
	rm -rf runs smoke_out

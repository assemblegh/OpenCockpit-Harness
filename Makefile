.PHONY: install sim test lint data eval-v3 pipeline

PYTHON ?= python3
PORT ?= 8802
MODEL ?= mai-gym-9b-lora
PLANNER ?= hybrid
WORKERS ?= 4

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m playwright install chromium

sim:
	@echo "Opening OpenCockpit Smart HMI Simulator at http://127.0.0.1:8765"
	$(PYTHON) -m http.server 8765 --directory sim/hmi

lint:
	$(PYTHON) -m py_compile carbench/*.py harness/*.py scripts/serve_hf.py tests/*.py

test: lint
	$(PYTHON) -m unittest discover -s tests -v

data:
	$(PYTHON) carbench/gen_eval_screens.py --html sim/hmi/index.html --out data/eval_screens
	$(PYTHON) carbench/gen_train_data.py --html sim/hmi/index.html --out data/sft_v1 --num-screens 1200 --workers 8

eval-v3:
	BASE_URL=http://127.0.0.1:$(PORT)/v1 MODEL=$(MODEL) PLANNER=$(PLANNER) WORKERS=$(WORKERS) bash scripts/run_v3_bench.sh

pipeline:
	bash scripts/run_all.sh

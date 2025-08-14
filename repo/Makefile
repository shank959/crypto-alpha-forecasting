.PHONY: install lint format precommit freeze clean-venv run phase2 features externals full_features peek p2csv train_xgb run_all tune_xgb ensemble tune_lgbm

PY := $(shell command -v python3 2>/dev/null || echo python)
PIP := $(PY) -m pip
VENV := .venv
ACT := . $(VENV)/bin/activate;

install:
	$(PY) -m venv $(VENV)
	$(VENV)/bin/python -m pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt
	$(VENV)/bin/pre-commit install

lint:
	$(VENV)/bin/ruff check .
	$(VENV)/bin/black --check .
	$(VENV)/bin/isort --check-only .

format:
	$(VENV)/bin/ruff check --fix .
	$(VENV)/bin/black .
	$(VENV)/bin/isort .

precommit:
	$(VENV)/bin/pre-commit run --all-files

freeze:
	$(VENV)/bin/pip freeze | sed '/^\-e /d' > requirements.freeze.txt

clean-venv:
	rm -rf $(VENV)

run:
	$(VENV)/bin/python run.py --config config/run.yaml

phase2:
	$(VENV)/bin/python -m features.dataset_builder --config config/run.yaml

features:
	$(VENV)/bin/python -m features.feature_engineering --config config/run.yaml

externals:
	$(VENV)/bin/python -m external_data.pipeline --config config/run.yaml

full_features:
	$(VENV)/bin/python -m features.full_features --config config/run.yaml

peek:
	$(VENV)/bin/python tools/peek_parquet.py --path $(FILE) --limit $(LIMIT)

phase10:
	$(VENV)/bin/python -m reports.evaluate --config config/run.yaml

p2csv:
	$(VENV)/bin/python tools/parquet_to_csv.py --input $(IN) --output $(OUT) --compression $(COMP)

train_xgb:
	$(VENV)/bin/python -m models.xgb_reg --config config/run.yaml --data artifacts/phase5/full_features.parquet

train_lgbm_rank:
	$(VENV)/bin/python -m models.lgbm_rank --config config/run.yaml --data artifacts/phase5

run_all:
	$(VENV)/bin/python scripts/run_all.py --config config/run.yaml --all

ensemble:
	$(VENV)/bin/python -m models.ensemble --config config/run.yaml

# Hyperparameter tuning
 tune_xgb:
	$(VENV)/bin/python -m models.xgb_reg --config config/run.yaml --data artifacts/phase5/full_features.parquet --tune --tune-trials 24 --seed 42

 tune_lgbm:
	$(VENV)/bin/python -m models.lgbm_rank --config config/run.yaml --data artifacts/phase5 --tune --tune-trials 24 --seed 42

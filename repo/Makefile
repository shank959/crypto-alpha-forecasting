.PHONY: install lint format precommit freeze clean-venv run phase2 features externals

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

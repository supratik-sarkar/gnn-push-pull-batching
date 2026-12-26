PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: help demo test lint bench

help:
	@echo "make demo   update a made-up network, offline (about 3 seconds)"
	@echo "make test   check every way against starting again and against PyTorch Geometric"
	@echo "make lint   style and type checks"
	@echo "make bench  download 117 MB once, measure and draw the figures (about 6 minutes)"

$(BIN)/.ready: pyproject.toml
	@$(PYTHON) -c "import sys; sys.exit(sys.version_info < (3, 12) and 'Python 3.12 or newer is needed, for example: make demo PYTHON=python3.12')"
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -q -e ".[dev]"
	@touch $@

demo: $(BIN)/.ready
	@$(BIN)/pushpull demo

test: $(BIN)/.ready
	$(BIN)/python -m pytest -q tests

lint: $(BIN)/.ready
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .
	$(BIN)/mypy

bench: $(BIN)/.ready
	$(BIN)/pushpull bench
	$(BIN)/pushpull plot

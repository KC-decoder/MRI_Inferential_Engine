SHELL := /bin/bash
VENV ?= .venv
PY := $(VENV)/bin/python
export PYTHONPATH := $(CURDIR)
export TOTALSEG_HOME_DIR := $(CURDIR)/data/weights/totalsegmentator

.PHONY: env check venv weights data build up down ps logs test test-unit test-integration smoke bench monitoring

env:            ## create .env with a random Orthanc password
	bash scripts/make_env.sh

check:          ## inspect GPUs, docker, ports
	bash scripts/check_environment.sh

venv:           ## local dev environment (host)
	bash scripts/make_venv.sh

weights:
	bash scripts/download_models.sh

data:
	bash scripts/download_sample_data.sh

build: env
	bash scripts/build.sh

up: env
	bash scripts/compose.sh up -d

monitoring: env
	bash scripts/compose.sh --profile monitoring up -d

down:
	bash scripts/compose.sh --profile monitoring down

ps:
	bash scripts/compose.sh ps

logs:
	bash scripts/compose.sh logs -f --tail=100

test-unit:
	$(PY) -m pytest -q tests/unit

test-integration:   ## requires `make up`
	$(PY) -m pytest -q tests/integration

test: test-unit
	$(PY) -m pytest -q tests/regression

smoke:
	bash scripts/smoke_test.sh

bench:
	bash scripts/benchmark.sh

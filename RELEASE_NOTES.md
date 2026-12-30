# ThermoVS v0.1.0

Release date: 2026-11-27

This is the source release of ThermoVS, a thermodynamics-informed multi-scale
virtual screening platform. It contains the software implementation, training
and evaluation scripts, tests, configuration templates, and WebUI source.

## Contents

- `thermovs/` — core package (M1-M6 modules, pipeline, data, utilities)
- `scripts/` — training, evaluation, benchmarking, screening, and export commands
- `tests/` — automated test suite
- `configs/` — default, benchmark, target, and pocket-reranking configuration
- `webui/` — FastAPI backend and React/TypeScript frontend source
- `Dockerfile`, `docker-compose.yml` — container deployment
- `environment.yml`, `requirements.txt`, `pyproject.toml` — installation

## Validation

- `pytest tests -q`: 148 passed
- `python scripts/smoke_test.py --device cpu`: install and inference smoke test

## Version markers

- `VERSION`: 0.1.0
- `pyproject.toml`: version = "0.1.0"
- `thermovs/__init__.py`: `__version__ = "0.1.0"`

## Not included

Datasets, pretrained checkpoints, generated screening results, and manuscript
files are not bundled in this source release. Use the data preparation and
training scripts to recreate inputs and models locally.

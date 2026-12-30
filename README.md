# ThermoVS: Thermodynamics-Informed Multi-Scale Virtual Screening Platform

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Version](https://img.shields.io/badge/version-0.1.0-green)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

ThermoVS is an open-source deep-learning platform for virtual screening that
combines ligand representation learning, protein-pocket encoding, conformer
ensemble modeling, thermodynamic readout heads, and few-shot adaptation.

## Key features

- Multi-scale ligand representation learning with 2D graph and 3D geometry channels
- Protein-pocket encoding at sequence, residue-graph, and atom levels
- Distance-biased ligand-pocket interface attention
- Flow-matching conformer ensemble generation and conformational entropy estimation
- Joint prediction of dG, dH, and -TdS with a physics-consistent thermodynamic readout
- Few-shot adaptation and active learning utilities
- Command-line screening, benchmarking, export, and WebUI/API components

## Architecture

```text
ThermoVS
|- ThermoMol (M1)       Dual-channel 2D/3D molecular representation model
|- ThermoPocket (M2)    Three-level protein-pocket encoding
|- ThermoInterface (M3) Ligand-pocket interaction and affinity model
|- ThermoFlow (M4)      Flow-matching conformer ensemble + entropy
|- ThermoHeads (M5)     dG / dH / -TdS thermodynamic readout
`- ThermoLearn (M6)     Few-shot adaptation + active learning
```

## Installation

### Conda environment

```bash
git clone https://github.com/weixuphd/thermoVS.git
cd thermoVS
conda env create -f environment.yml
conda activate thermovs
pip install -e .
```

### Docker

```bash
docker compose up -d
# API/WebUI: http://localhost:8000
```

### Verify installation

```bash
python scripts/smoke_test.py --device cpu
pytest tests -q
```

## Data and checkpoints

Datasets, pretrained checkpoints, and generated result files are intentionally not
bundled in the source release. Download or prepare benchmark data with:

```bash
python scripts/prepare_benchmarks.py --dataset dude --output data/benchmarks
```

Training data configuration is in `configs/default.yaml`; target-specific
configuration uses `configs/targets/template.yaml`. A trained ThermoMol
checkpoint can be produced with `scripts/train_ddp.py`.

## Quick screening example

```bash
python scripts/run_screening.py \
    --library data/lib.smi \
    --checkpoint checkpoints/thermomol_ddp/checkpoint_best.pt \
    --target-config configs/targets/template.yaml \
    --mode accurate --top-k 500
```

Pocket-conditioned re-ranking is optional and configured with
`configs/pocket_rerank/template.yaml`. It computes pocket-ligand contact features
from generated ligand conformers, fits a target-specific model, and combines the
contact score with the ligand score.

## WebUI and API

Start the API/WebUI with Docker or run the FastAPI application directly:

```bash
uvicorn webui.backend.app:create_app --host 0.0.0.0 --port 8000 --factory
```

The REST API is mounted at `/api/v1/` and includes health, prediction,
screening, job-status, result, and target-registration endpoints. The React
frontend source is in `webui/frontend/`.

## Configuration

Model and training defaults are in `configs/default.yaml`. Benchmark-specific
files are under `configs/benchmarks/`; target templates and pocket-reranking
templates are under `configs/targets/` and `configs/pocket_rerank/`.

## Tests

```bash
pytest tests -q
```

The v0.1.0 release passes 148 automated tests on Python 3.11 with the
dependencies in `requirements.txt`.

## Repository layout

```text
thermovs/          Core Python package
scripts/           Training, evaluation, screening, and export commands
configs/           YAML configuration files
webui/             FastAPI backend and React frontend source
tests/             Automated tests
Dockerfile         Container build
docker-compose.yml Multi-service deployment
environment.yml    Conda environment definition
pyproject.toml     Package metadata
CITATION.cff       Software citation metadata
```

## License and citation

ThermoVS is released under the MIT License; see `LICENSE`. Citation metadata are
provided in `CITATION.cff`. Please cite the ThermoVS software release and the
associated manuscript when using the platform.

## Contact

Open an issue on GitHub or contact the corresponding author, Wei Xu
(xuwei3322@smu.edu.cn).

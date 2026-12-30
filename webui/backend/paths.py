"""Repository-anchored path resolution for the backend.

The API, the Celery worker and the tests may all be launched from different
working directories (``uvicorn`` from ``/app`` in Docker, ``celery`` from the
repo root, ``pytest`` from anywhere).  Any path that points at a repo asset
(scripts, configs, checkpoints) or at an output directory under ``results/``
must therefore be anchored to the repository root instead of ``os.getcwd()``.
"""

import os
from pathlib import Path

# webui/backend/paths.py -> webui -> repository root
REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_path(*parts: str) -> str:
    """Absolute path inside the repository (parents are not created)."""
    return str(REPO_ROOT.joinpath(*parts))


def results_path(*parts: str) -> str:
    """Absolute path for a generated artefact, honouring ``THERMOVS_RESULTS_DIR``.

    Defaults to ``<repo>/results`` so Docker and local runs agree, but tests and
    read-only deployments can redirect all generated files elsewhere.
    """
    root = os.environ.get("THERMOVS_RESULTS_DIR") or repo_path("results")
    return os.path.join(os.path.abspath(root), *parts)


def resolve_path(path: str) -> str:
    """Resolve ``path`` against the repository root when it is relative.

    Order of preference: absolute path, then an existing repo-relative file,
    then an existing CWD-relative file (explicit user input), and finally the
    repo-relative location so error messages point at the canonical place.
    """
    if not path:
        return path
    p = Path(path)
    if p.is_absolute():
        return str(p)
    repo_candidate = REPO_ROOT / p
    if repo_candidate.exists():
        return str(repo_candidate)
    if p.exists():
        return str(p.resolve())
    return str(repo_candidate)

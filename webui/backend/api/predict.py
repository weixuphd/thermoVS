"""Prediction endpoint for single-molecule binding affinity (real model).

dG is reported **only** when a calibrated thermodynamic head checkpoint is
available.  Without one, the endpoint returns the encoder embedding norm and an
explicit ``note`` instead of inventing a number.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

_DEFAULT_ENCODER = "checkpoints/thermomol_ddp/checkpoint_best.pt"
_DEFAULT_DG_HEAD = "checkpoints/thermo_heads/dG.pt"


class PredictReq(BaseModel):
    smiles: str
    target_name: str = "default"
    checkpoint: str = _DEFAULT_ENCODER
    # Optional calibrated head checkpoints; empty string = auto-detect.
    dg_head: str = ""
    dH_head: str = ""
    TdS_head: str = ""


class PredictResp(BaseModel):
    smiles: str
    target_name: str
    method: str
    embedding_norm: float
    dG_cal: Optional[float] = None
    dH_cal: Optional[float] = None
    TdS_cal: Optional[float] = None
    confidence: float
    note: str = ""


@lru_cache(maxsize=4)
def _load_model(checkpoint: str):
    from scripts.evaluate import load_model

    model = load_model(checkpoint, device="cpu")
    model.eval()
    return model


def _first_existing(explicit: str, env_var: str, default: str) -> Optional[str]:
    from webui.backend.paths import resolve_path

    for cand in (explicit, os.environ.get(env_var, ""), default):
        if not cand:
            continue
        resolved = resolve_path(cand)
        if Path(resolved).is_file():
            return resolved
    return None


def _build_head_module(state: dict):
    """Instantiate heads matching ``state``'s shapes and load it strictly."""
    from thermovs.thermoheads.heads import ThermodynamicPredictionHeads

    w = state.get("dG_head.0.weight")
    if w is None:
        raise ValueError(
            "checkpoint does not look like ThermodynamicPredictionHeads weights "
            f"(missing 'dG_head.0.weight'; keys e.g. {sorted(state)[:5]})"
        )
    d_fused = int(w.shape[1])
    tox = state.get("toxicity_head.6.weight")
    n_tox = int(tox.shape[0]) if tox is not None else 6
    head = ThermodynamicPredictionHeads(d_fused=d_fused, n_toxicity=n_tox)
    head.load_state_dict(state, strict=True)  # never silently random-initialize
    head.eval()
    return head


def _build_proj_module(state: dict):
    """Rebuild the input projection used by ``scripts/train_heads.py``."""
    import torch.nn as nn

    w = state.get("0.weight")
    if w is None:
        raise ValueError("projection state dict missing '0.weight'")
    d_in = int(w.shape[1])
    d_out = int(w.shape[0])
    proj = nn.Sequential(nn.Linear(d_in, d_out), nn.GELU(), nn.LayerNorm(d_out))
    proj.load_state_dict(state, strict=True)
    proj.eval()
    return proj


@lru_cache(maxsize=8)
def _load_head(path: str):
    """Load a calibrated head bundle from ``path``.

    Supported formats (all produced by ``scripts/train_heads.py`` or an
    equivalent trainer):

    * ``{"proj": state_dict, "heads": state_dict}`` — the canonical artifact
      (normalized frozen embedding -> Linear/GELU/LayerNorm -> heads);
    * ``{"head": state_dict}`` / ``{"model": state_dict}``;
    * a bare :class:`ThermodynamicPredictionHeads` state dict.

    Returns ``(proj, head)``; ``proj`` is ``None`` for the bare-head formats.
    """
    import torch

    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise ValueError(f"unsupported checkpoint object: {type(ckpt).__name__}")

    if "heads" in ckpt:
        proj_state = ckpt.get("proj")
        proj = _build_proj_module(proj_state) if proj_state is not None else None
        return proj, _build_head_module(ckpt["heads"])

    state = ckpt.get("head") or ckpt.get("model") or ckpt
    if not isinstance(state, dict):
        raise ValueError(f"unsupported checkpoint payload in {path}")
    return None, _build_head_module(state)


def _embed(model: Any, smiles: str) -> Any:
    """Encode one SMILES with the 2D (MPNN) path; returns the (d,) tensor."""
    import torch
    from torch.utils.data import DataLoader
    from thermovs.data.dataset import MoleculeDataset
    from thermovs.data.collate import molecule_collate

    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".smi", delete=False) as tf:
        tf.write(smiles + "\n")
        tmp = tf.name
    try:
        ds = MoleculeDataset(tmp, generate_conformers=False)
        if len(ds) == 0:
            raise HTTPException(400, f"could not featurize SMILES: {smiles!r}")
        loader = DataLoader(
            ds, batch_size=1, num_workers=0, collate_fn=molecule_collate
        )
        with torch.no_grad():
            for batch in loader:
                out = model(batch, mode="encode_2d")
                return out["h"][0]
        raise HTTPException(400, f"could not featurize SMILES: {smiles!r}")
    finally:
        os.unlink(tmp)


@router.post("/predict/single", response_model=PredictResp)
def predict_single(req: PredictReq):
    """Score one molecule.  Declared sync so Starlette runs it in a threadpool."""
    try:
        from rdkit import Chem
    except ImportError:
        raise HTTPException(500, "RDKit not installed")
    if Chem.MolFromSmiles(req.smiles) is None:
        raise HTTPException(400, f"invalid SMILES: {req.smiles!r}")

    try:
        import torch
        from torch.nn import functional as F
    except ImportError as e:
        raise HTTPException(500, f"dependency missing: {e}")

    try:
        model = _load_model(req.checkpoint)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ImportError as e:
        raise HTTPException(500, f"dependency missing: {e}")

    h = _embed(model, req.smiles)
    d = int(h.shape[-1])

    # dG requires a calibrated head; without one we do not invent a value.
    dg_path = _first_existing(req.dg_head, "THERMOVS_DG_HEAD", _DEFAULT_DG_HEAD)
    if dg_path is None:
        return PredictResp(
            smiles=req.smiles,
            target_name=req.target_name,
            method="encoder_embedding_only",
            embedding_norm=round(float(h.norm()), 4),
            dG_cal=None,
            confidence=0.0,
            note=(
                "No calibrated thermodynamic head checkpoint found; dG is not "
                "reported. Provide dg_head=... or set THERMOVS_DG_HEAD."
            ),
        )

    head = _load_head(dg_path)
    proj, head_mod = head
    if proj is None:
        # Bare heads state dict: expects the raw (d,) embedding as input.
        x = h.reshape(1, d).float()
        d_head = int(head_mod.dG_head[0].weight.shape[1])
        if d_head != d:
            raise HTTPException(
                400,
                f"head expects {d_head}-d input but encoder produced {d}; this "
                "checkpoint was trained through a projection head (pass a "
                "'proj'+'heads' bundle) or from a different encoder.",
            )
    else:
        d_in = int(proj[0].weight.shape[1])
        if d_in != d:
            raise HTTPException(
                400,
                f"checkpoint/encoder mismatch: head expects {d_in}-d features, "
                f"encoder {req.checkpoint!r} produced {d}. Pass a matching "
                "checkpoint or head.",
            )
        # Training (scripts/train_heads.py) L2-normalizes the frozen embedding.
        x = F.normalize(h.reshape(1, d).float(), dim=-1)
        x = proj(x)
    with torch.no_grad():
        out = head_mod(x)
    dg = float(out["dG"].reshape(-1)[0])
    dH = float(out["dH"].reshape(-1)[0])
    TdS = float(out["TdS"].reshape(-1)[0])
    var = float(out["epistemic_var"].reshape(-1)[0])
    # Heuristic confidence in [0, 1] from the epistemic variance head.
    confidence = 1.0 / (1.0 + var**0.5)

    return PredictResp(
        smiles=req.smiles,
        target_name=req.target_name,
        method="fused_head",
        embedding_norm=round(float(h.norm()), 4),
        dG_cal=round(dg, 3),
        dH_cal=round(dH, 3),
        TdS_cal=round(TdS, 3),
        confidence=round(confidence, 4),
        note="dG_cal is a model estimate from the calibrated head, not a measurement.",
    )

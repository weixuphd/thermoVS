"""Pilot: does a thermodynamic readout improve ligand-based screening?

Compares, on the same targets and CV folds:
  - ECFP4-LR (ChemProp-class ligand fingerprint baseline)
  - ThermoMol embedding-LR
  - ECFP4 + embedding (fused)
  - ECFP4 + embedding + ThermoHeads (dG, dH, -TdS, log variance)
  - ECFP4 + ThermoHeads
  - a thermo re-ranking of the fused score (exploratory alpha grid)

Every number is measured on the data passed at run time; nothing is hard-coded.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate import (  # noqa: E402
    _ecfp4,
    _embed,
    _fps_to_numpy,
    _lr_cv_predict,
    _read_smiles,
    load_model,
)
from thermovs.pipeline.evaluator import compute_metrics  # noqa: E402
from thermovs.thermoheads.heads import ThermodynamicPredictionHeads  # noqa: E402

MAX_DECOYS = 2000


def load_heads(path: str, d_in: int, device: str):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    proj = nn.Sequential(
        nn.Linear(d_in, 256), nn.GELU(), nn.LayerNorm(256)
    ).to(device)
    heads = ThermodynamicPredictionHeads(d_fused=256).to(device)
    proj.load_state_dict(ckpt["proj"])
    heads.load_state_dict(ckpt["heads"])
    proj.eval()
    heads.eval()
    return proj, heads


@torch.no_grad()
def thermo_features(proj, heads, emb: torch.Tensor) -> np.ndarray:
    x = F.normalize(emb.float(), dim=-1)
    out = heads(proj(x))
    return torch.stack(
        [
            out["dG"].reshape(-1),
            out["dH"].reshape(-1),
            out["TdS"].reshape(-1),
            torch.log(out["epistemic_var"].reshape(-1).clamp(min=1e-8)),
        ],
        dim=1,
    ).cpu().numpy()


def thermo_features_linear(emb: torch.Tensor, bundle: dict) -> np.ndarray:
    x = F.normalize(emb.float(), dim=-1).cpu().numpy().astype(np.float64)
    coef = np.asarray(bundle["coef"], dtype=np.float64)          # (3, d)
    intercept = np.asarray(bundle["intercept"], dtype=np.float64)
    mean = np.asarray(bundle["feature_mean"], dtype=np.float64)
    scale = np.asarray(bundle["feature_scale"], dtype=np.float64)
    return ((x - mean) / scale) @ coef.T + intercept


def zscore(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-8)


def evaluate_target(
    model, thermo_fn, act_path: Path, dec_path: Path, device: str, seed: int
) -> dict:
    act = _read_smiles(act_path)
    dec = _read_smiles(dec_path)
    if len(dec) > MAX_DECOYS:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(dec), MAX_DECOYS, replace=False)
        dec = [dec[i] for i in sorted(idx)]

    fps_a, va = _ecfp4(act)
    fps_d, vd = _ecfp4(dec)
    act_v = [act[i] for i in va]
    dec_v = [dec[i] for i in vd]
    if not act_v or not dec_v:
        return {}
    smiles = act_v + dec_v
    y = np.concatenate([np.ones(len(act_v)), np.zeros(len(dec_v))])

    fps = fps_a + fps_d
    x_ecfp = _fps_to_numpy(fps)
    emb_dev = _embed(model, smiles, device, "encode_2d")
    x_emb = emb_dev.cpu().numpy()
    x_thermo = thermo_fn(emb_dev)

    candidates = {
        "ecfp4_lr": x_ecfp,
        "embedding_lr": x_emb,
        "fused_ecfp4_embedding": np.hstack([x_ecfp, x_emb]),
        "thermo_fused": np.hstack([x_ecfp, x_emb, x_thermo]),
        "ecfp4_thermo": np.hstack([x_ecfp, x_thermo]),
        "thermo_only": x_thermo,
    }
    out = {"target": act_path.stem, "n_actives": len(act_v), "n_decoys": len(dec_v)}
    preds = {}
    for name, X in candidates.items():
        p = _lr_cv_predict(X, y, folds=5, seed=seed)
        preds[name] = p
        m = compute_metrics(y, p)
        out[name] = {
            "AUROC": float(m["AUROC"]),
            "EF_1%": float(m["EF_1%"]),
            "BEDROC": float(m["BEDROC"]),
        }

    # Exploratory thermo re-ranking of the fused score. Not used for model
    # selection; alpha is fixed, not tuned on the test labels.
    lr_z = zscore(preds["fused_ecfp4_embedding"])
    dg_z = zscore(-x_thermo[:, 0])  # more negative predicted dG = better
    for alpha in (0.1, 0.25, 0.5, 1.0):
        s = lr_z + alpha * dg_z
        m = compute_metrics(y, s)
        out[f"rerank_alpha{alpha}"] = {
            "AUROC": float(m["AUROC"]),
            "EF_1%": float(m["EF_1%"]),
            "BEDROC": float(m["BEDROC"]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/benchmarks")
    ap.add_argument("--benchmark", default="dude")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--head-ckpt", default=None)
    ap.add_argument("--linear-bundle", default=None)
    ap.add_argument("--n-targets", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model = load_model(args.checkpoint, args.device)
    model.eval()
    d_in = int(model.d_model)
    if args.linear_bundle:
        bundle = json.loads(Path(args.linear_bundle).read_text())
        thermo_fn = lambda emb: thermo_features_linear(emb, bundle)
    elif args.head_ckpt:
        proj, heads = load_heads(args.head_ckpt, d_in, args.device)
        thermo_fn = lambda emb: thermo_features(proj, heads, emb)
    else:
        raise SystemExit("pass --head-ckpt or --linear-bundle")

    act_dir = Path(args.data_dir) / args.benchmark / "actives"
    dec_dir = Path(args.data_dir) / args.benchmark / "decoys"
    rows = []
    for af in sorted(act_dir.glob("*.smi"))[: args.n_targets]:
        df = dec_dir / af.name
        if not df.exists():
            continue
        r = evaluate_target(model, thermo_fn, af, df, args.device, args.seed)
        if r:
            rows.append(r)
            print(
                f"[{len(rows)}] {r['target']}: "
                f"ecfp4={r['ecfp4_lr']['AUROC']:.3f} "
                f"emb={r['embedding_lr']['AUROC']:.3f} "
                f"fused={r['fused_ecfp4_embedding']['AUROC']:.3f} "
                f"thermo_fused={r['thermo_fused']['AUROC']:.3f} "
                f"rerank+.25={r['rerank_alpha0.25']['AUROC']:.3f}",
                flush=True,
            )

    if not rows:
        raise SystemExit("no targets evaluated")

    methods = [
        k
        for k in rows[0]
        if isinstance(rows[0][k], dict) and "AUROC" in rows[0][k]
    ]
    means = {
        m: {
            metric: float(np.mean([r[m][metric] for r in rows]))
            for metric in ("AUROC", "EF_1%", "BEDROC")
        }
        for m in methods
    }
    payload = {
        "measured": True,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": (
            "Measured by scripts/thermo_fused_pilot.py on the targets passed "
            "at run time; 5-fold CV logistic regression per target; decoys "
            "subsampled to 2000/target."
        ),
        "benchmark": args.benchmark,
        "n_targets": len(rows),
        "methods": means,
        "per_target": rows,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print("\nMethod                         AUROC    EF1%   BEDROC")
    print("-" * 55)
    for m, v in sorted(means.items(), key=lambda kv: -kv[1]["AUROC"]):
        print(f"{m:<30}{v['AUROC']:>8.3f}{v['EF_1%']:>8.2f}{v['BEDROC']:>8.3f}")
    print(f"\nSaved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

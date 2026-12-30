"""Ensemble ThermoVS ligand scores with ChemProp on identical DUD-E splits.

Compares ECFP4-LR, ThermoVS embedding/fused LR, ChemProp 2.2.1, and
rank/z-score ensembles of these on the same train/test molecules.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate import _ecfp4, _embed, _fps_to_numpy, load_model  # noqa: E402
from thermovs.pipeline.evaluator import compute_metrics  # noqa: E402


def read_split(path: Path):
    smiles, y = [], []
    with open(path) as f:
        header = f.readline().strip().split(",")
        si, ti = header.index("smiles"), header.index("target")
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) <= max(si, ti):
                continue
            smiles.append(p[si])
            y.append(int(float(p[ti])))
    return smiles, np.array(y)


def read_preds(path: Path):
    out = {}
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        si = header.index("smiles")
        ti = header.index("target")
        for row in r:
            if len(row) > max(si, ti):
                out[row[si]] = float(row[ti])
    return out


def z(a):
    return (a - a.mean()) / (a.std() + 1e-8)


def rank(a):
    return rankdata(a) / len(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="results/dude_splits")
    ap.add_argument("--chemprop-dir", default="/tmp/chemprop_dude")
    ap.add_argument("--thermo-ckpt", default="checkpoints/thermomol_ddp/checkpoint_best.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression

    model = load_model(args.thermo_ckpt, args.device)
    model.eval()
    rows = []
    for train_csv in sorted(Path(args.split_dir).glob("*_train.csv")):
        target = train_csv.name[: -len("_train.csv")]
        test_csv = Path(args.split_dir) / f"{target}_test.csv"
        cp_csv = Path(args.chemprop_dir) / f"{target}_preds.csv"
        if not (test_csv.exists() and cp_csv.exists()):
            continue
        s_tr, y_tr = read_split(train_csv)
        s_te, y_te = read_split(test_csv)
        smiles = s_tr + s_te
        y = np.concatenate([y_tr, y_te])
        n_tr = len(s_tr)

        fps, valid = _ecfp4(smiles)
        if len(valid) != len(smiles):
            old = n_tr
            smiles = [smiles[i] for i in valid]
            y = y[valid]
            n_tr = sum(1 for i in valid if i < old)
        x_ecfp = _fps_to_numpy(fps)
        emb = _embed(model, smiles, args.device, "encode_2d").cpu().numpy()
        x_fused = np.hstack([x_ecfp, emb])

        cp = read_preds(cp_csv)
        cp_te = np.array([cp[s] for s in smiles[n_tr:]])

        preds = {}
        for name, X in (("ecfp4", x_ecfp), ("fused", x_fused)):
            clf = LogisticRegression(
                max_iter=300, C=1.0, class_weight="balanced", solver="liblinear"
            ).fit(X[:n_tr], y[:n_tr])
            preds[name] = clf.predict_proba(X[n_tr:])[:, 1]

        combos = {
            "ecfp4": preds["ecfp4"],
            "fused": preds["fused"],
            "chemprop": cp_te,
            "ecfp4+chemprop_z": z(preds["ecfp4"]) + z(cp_te),
            "fused+chemprop_z": z(preds["fused"]) + z(cp_te),
            "ecfp4+fused+chemprop_z": z(preds["ecfp4"]) + z(preds["fused"]) + z(cp_te),
            "ecfp4+chemprop_rank": rank(preds["ecfp4"]) + rank(cp_te),
            "fused+chemprop_rank": rank(preds["fused"]) + rank(cp_te),
            "ecfp4+fused+chemprop_rank": rank(preds["ecfp4"]) + rank(preds["fused"]) + rank(cp_te),
        }
        row = {"target": target, "n_test": int(len(y_te))}
        for name, s in combos.items():
            row[name] = float(compute_metrics(y_te, s)["AUROC"])
        rows.append(row)
        print(
            f"[{len(rows)}] {target}: ECFP4={row['ecfp4']:.3f} "
            f"fused={row['fused']:.3f} ChemProp={row['chemprop']:.3f} "
            f"ens(z)={row['ecfp4+fused+chemprop_z']:.3f}",
            flush=True,
        )

    if not rows:
        raise SystemExit("no targets evaluated")
    methods = [k for k in rows[0] if k not in ("target", "n_test")]
    means = {k: float(np.mean([r[k] for r in rows])) for k in methods}
    payload = {
        "measured": True,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": (
            "Measured by scripts/ensemble_chemprop_dude.py on identical DUD-E "
            "train/test splits; ChemProp 2.2.1 predictions from "
            "results/chemprop_dude_2026-11-24.json."
        ),
        "n_targets": len(rows),
        "means": means,
        "per_target": rows,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print("\nMean AUROC (10 DUD-E targets):")
    for k, v in sorted(means.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<28} {v:.4f}")
    print(f"Saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

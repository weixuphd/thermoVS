"""Evaluate ligand-only baselines on an existing train/test split directory.

Used to put ChemProp, ECFP4-LR, ThermoVS embedding-LR, fused-LR and the
pocket re-ranker on exactly the same molecules/split.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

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


def auroc(y, s):
    return float(compute_metrics(y, s)["AUROC"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--thermo-ckpt", default="checkpoints/thermomol_ddp/checkpoint_best.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", required=True)
    ap.add_argument("--train-suffix", default="_train")
    ap.add_argument("--test-suffix", default="_test")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression

    model = load_model(args.thermo_ckpt, args.device)
    model.eval()
    rows = []
    for train_csv in sorted(Path(args.split_dir).glob(f"*{args.train_suffix}.csv")):
        target = train_csv.name[: -len(f"{args.train_suffix}.csv")]
        test_csv = Path(args.split_dir) / f"{target}{args.test_suffix}.csv"
        if not test_csv.exists():
            continue
        s_tr, y_tr = read_split(train_csv)
        s_te, y_te = read_split(test_csv)
        smiles = s_tr + s_te
        y = np.concatenate([y_tr, y_te])
        n_tr = len(s_tr)

        fps, valid = _ecfp4(smiles)
        if len(valid) != len(smiles):
            old_n_tr = n_tr
            keep = set(valid)
            smiles = [s for i, s in enumerate(smiles) if i in keep]
            y = y[valid]
            n_tr = sum(1 for i in valid if i < old_n_tr)
        x_ecfp = _fps_to_numpy(fps)
        emb = _embed(model, smiles, args.device, "encode_2d").cpu().numpy()
        x_fused = np.hstack([x_ecfp, emb])

        out = {"target": target, "n_train": int(n_tr), "n_test": int(len(y) - n_tr)}
        for name, X in (
            ("ecfp4_lr", x_ecfp),
            ("embedding_lr", emb),
            ("fused_lr", x_fused),
        ):
            clf = LogisticRegression(
                max_iter=300, C=1.0, class_weight="balanced", solver="liblinear"
            ).fit(X[:n_tr], y[:n_tr])
            p = clf.predict_proba(X[n_tr:])[:, 1]
            out[name] = auroc(y[n_tr:], p)
        rows.append(out)
        print(
            f"[{len(rows)}] {target}: ECFP4={out['ecfp4_lr']:.3f} "
            f"emb={out['embedding_lr']:.3f} fused={out['fused_lr']:.3f}",
            flush=True,
        )

    if not rows:
        raise SystemExit("no splits evaluated")
    means = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("ecfp4_lr", "embedding_lr", "fused_lr")
    }
    payload = {
        "measured": True,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": (
            "Measured by scripts/eval_split_baselines.py on the exact CSVs in "
            f"{args.split_dir}; frozen ThermoMol embedding + logistic regression."
        ),
        "n_targets": len(rows),
        "means": means,
        "per_target": rows,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print("\nMean AUROC:")
    for k, v in means.items():
        print(f"  {k:<14} {v:.4f}")
    print(f"Saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

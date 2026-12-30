"""Head-to-head ChemProp 2.x run on the exact DUD-E re-ranking splits.

The split CSVs are written by scripts/dude_pocket_rerank.py, so ChemProp,
ECFP4-LR and the pocket re-ranker all see the same train/test molecules.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def read_csv(path: Path, cast_int: bool = False):
    smiles, y = [], []
    with open(path) as f:
        header = f.readline().strip().split(",")
        si = header.index("smiles")
        ti = header.index("target")
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) <= max(si, ti):
                continue
            smiles.append(p[si])
            y.append(int(float(p[ti])) if cast_int else float(p[ti]))
    return smiles, np.array(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="results/dude_rerank_splits")
    ap.add_argument("--out-dir", default="/tmp/chemprop_dude")
    ap.add_argument(
        "--chemprop-bin", default="chemprop"
    )
    ap.add_argument("--targets", default=None)
    ap.add_argument("--gpu", default="3")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    split_dir = Path(args.split_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    targets = (
        [t.strip() for t in args.targets.split(",") if t.strip()]
        if args.targets
        else sorted(p.name[: -len("_train.csv")] for p in split_dir.glob("*_train.csv"))
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"

    rows = []
    for target in targets:
        train_csv = split_dir / f"{target}_train.csv"
        test_csv = split_dir / f"{target}_test.csv"
        if not (train_csv.exists() and test_csv.exists()):
            print(f"[{target}] skipped (missing split)")
            continue
        out = out_root / target
        preds_csv = out_root / f"{target}_preds.csv"
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            args.chemprop_bin, "train",
            "-i", str(train_csv), "-o", str(out),
            "-t", "classification", "--target-columns", "target",
            "--epochs", str(args.epochs), "--warmup-epochs", "0",
            "--patience", "10", "--batch-size", str(args.batch_size),
            "--accelerator", "gpu", "--devices", "1",
            "--split-sizes", "0.85", "0.15", "0.0",
            "--metrics", "roc", "--ensemble-size", "1",
            "--data-seed", "42", "--pytorch-seed", "42",
        ]
        log = out / "train.log"
        print(f"[{target}] training ChemProp ...", flush=True)
        with open(log, "w") as f:
            r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        model = out / "model_0" / "best.pt"
        if r.returncode != 0 or not model.exists():
            print(f"[{target}] ChemProp training failed (see {log})")
            continue
        cmd = [
            args.chemprop_bin, "predict",
            "-i", str(test_csv), "--model-paths", str(model),
            "-o", str(preds_csv),
        ]
        with open(out / "predict.log", "w") as f:
            r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode != 0 or not preds_csv.exists():
            print(f"[{target}] ChemProp prediction failed")
            continue

        smiles, y = read_csv(test_csv, cast_int=True)
        pred_smiles, pred = read_csv(preds_csv)
        if len(pred) != len(y):
            print(f"[{target}] row mismatch {len(pred)} vs {len(y)}")
            continue
        auc = float(roc_auc_score(y, pred))
        rows.append({"target": target, "n_test": len(y), "chemprop_auroc": auc})
        print(f"[{target}] ChemProp AUROC={auc:.4f} (n={len(y)})", flush=True)

    if not rows:
        raise SystemExit("no ChemProp targets completed")
    means = {"chemprop_auroc": float(np.mean([r["chemprop_auroc"] for r in rows]))}
    payload = {
        "measured": True,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": (
            "Measured by scripts/run_chemprop_dude.py using ChemProp 2.2.1 "
            "(conda env chemprop) on the exact DUD-E train/test splits written "
            "by scripts/dude_pocket_rerank.py."
        ),
        "chemprop_version": subprocess.run(
            [
                str(Path(args.chemprop_bin).with_name("python")),
                "-c",
                "import chemprop; print(chemprop.__version__)",
            ],
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "n_targets": len(rows),
        "means": means,
        "per_target": rows,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print(f"\nMean ChemProp AUROC = {means['chemprop_auroc']:.4f} over {len(rows)} targets")
    print(f"Saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

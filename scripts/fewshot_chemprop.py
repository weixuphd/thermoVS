"""Few-shot comparison: ThermoVS prototypical vs ChemProp fine-tuning.

Each target gets 24 actives + 24 decoys as support; the remaining molecules
are the query set. ThermoVS scores queries by prototype distance; ChemProp is
trained on the 48 support molecules. Same support/query CSVs for every method.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate import _ecfp4, _embed, _fps_to_numpy, _read_smiles, load_model  # noqa: E402
from scripts.fewshot_screening import prototypical_scores  # noqa: E402
from thermovs.pipeline.evaluator import compute_metrics  # noqa: E402

MAX_DECOYS = 2000


def read_preds(path: Path):
    d = {}
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        si, ti = header.index("smiles"), header.index("target")
        for row in r:
            if len(row) > max(si, ti):
                d[row[si]] = float(row[ti])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/benchmarks/dude")
    ap.add_argument("--targets", default="aa2ar,abl1,ace,aces,ada,ada17,adrb1,adrb2,akt1,akt2")
    ap.add_argument("--n-support", type=int, default=24)
    ap.add_argument("--max-decoys", type=int, default=MAX_DECOYS)
    ap.add_argument("--chemprop-bin", default="chemprop")
    ap.add_argument("--gpu", default="4")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--thermo-ckpt", default="checkpoints/thermomol_ddp/checkpoint_best.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", required=True)
    ap.add_argument("--split-dir", default="results/fewshot_splits")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression

    model = load_model(args.thermo_ckpt, args.device)
    model.eval()
    split_dir = Path(args.split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu

    rows = []
    for target in [t.strip() for t in args.targets.split(",") if t.strip()]:
        af = Path(args.data_dir) / "actives" / f"{target}.smi"
        df = Path(args.data_dir) / "decoys" / f"{target}.smi"
        if not (af.exists() and df.exists()):
            continue
        act, dec = _read_smiles(af), _read_smiles(df)
        rng = np.random.default_rng(42)
        if len(dec) > args.max_decoys:
            dec = [dec[i] for i in sorted(rng.choice(len(dec), args.max_decoys, replace=False))]
        # ECFP4-valid only.
        act = [act[i] for i in _ecfp4(act)[1]]
        dec = [dec[i] for i in _ecfp4(dec)[1]]
        a_perm = rng.permutation(len(act))
        d_perm = rng.permutation(len(dec))
        sup_a = [act[i] for i in a_perm[: args.n_support]]
        sup_d = [dec[i] for i in d_perm[: args.n_support]]
        q_a = [act[i] for i in a_perm[args.n_support :]]
        q_d = [dec[i] for i in d_perm[args.n_support :]]
        if len(sup_a) < 4 or len(sup_d) < 4 or not q_a or not q_d:
            continue
        for name, aa, dd in (("support", sup_a, sup_d), ("query", q_a, q_d)):
            with open(split_dir / f"{target}_{name}.csv", "w") as f:
                f.write("smiles,target\n")
                for s in aa:
                    f.write(f"{s},1\n")
                for s in dd:
                    f.write(f"{s},0\n")

        # ThermoVS prototypical.
        sup_smiles = sup_a + sup_d
        q_smiles = q_a + q_d
        h_sup = _embed(model, sup_smiles, args.device, "encode_2d").cpu()
        h_q = _embed(model, q_smiles, args.device, "encode_2d").cpu()
        y_sup = torch.cat([torch.ones(len(sup_a)), torch.zeros(len(sup_d))])
        y_q = np.concatenate([np.ones(len(q_a)), np.zeros(len(q_d))])
        s_proto = prototypical_scores(h_q, h_sup, y_sup).numpy()
        a_proto = float(compute_metrics(y_q, s_proto)["AUROC"])

        # ECFP4-LR on the same support.
        fps, valid = _ecfp4(sup_smiles + q_smiles)
        X = _fps_to_numpy(fps)
        n_sup = len(sup_smiles)
        clf = LogisticRegression(
            max_iter=300, C=1.0, class_weight="balanced", solver="liblinear"
        ).fit(X[:n_sup], y_sup.numpy().astype(int))
        a_ecfp = float(compute_metrics(y_q, clf.predict_proba(X[n_sup:])[:, 1])["AUROC"])

        # ChemProp on the same support/query CSVs.
        out = split_dir / f"{target}_chemprop"
        out.mkdir(exist_ok=True)
        cmd = [
            args.chemprop_bin, "train",
            "-i", str(split_dir / f"{target}_support.csv"), "-o", str(out),
            "-t", "classification", "--target-columns", "target",
            "--epochs", str(args.epochs), "--warmup-epochs", "0",
            "--patience", "10", "--batch-size", "16",
            "--accelerator", "gpu", "--devices", "1",
            "--split-sizes", "0.8", "0.2", "0.0", "--metrics", "roc",
            "--data-seed", "42", "--pytorch-seed", "42",
        ]
        with open(out / "train.log", "w") as f:
            r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        ckpt = out / "model_0" / "best.pt"
        if r.returncode != 0 or not ckpt.exists():
            print(f"[{target}] ChemProp failed")
            continue
        preds = out / "preds.csv"
        cmd = [
            args.chemprop_bin, "predict",
            "-i", str(split_dir / f"{target}_query.csv"),
            "--model-paths", str(ckpt), "-o", str(preds),
        ]
        with open(out / "predict.log", "w") as f:
            r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        if not preds.exists():
            print(f"[{target}] ChemProp predict failed")
            continue
        cp = read_preds(preds)
        cp_scores = np.array([cp[s] for s in q_smiles])
        a_cp = float(compute_metrics(y_q, cp_scores)["AUROC"])

        rows.append(
            {
                "target": target,
                "n_query": len(q_smiles),
                "thermovs_proto": a_proto,
                "ecfp4_lr": a_ecfp,
                "chemprop": a_cp,
            }
        )
        print(
            f"[{len(rows)}] {target}: proto={a_proto:.3f} "
            f"ECFP4={a_ecfp:.3f} ChemProp={a_cp:.3f}",
            flush=True,
        )

    if not rows:
        raise SystemExit("no targets completed")
    means = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("thermovs_proto", "ecfp4_lr", "chemprop")
    }
    payload = {
        "measured": True,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": (
            "Measured by scripts/fewshot_chemprop.py: 24 actives + 24 decoys "
            "support, remaining molecules query, identical CSVs for ThermoVS "
            "prototypical, ECFP4-LR and ChemProp 2.2.1."
        ),
        "n_targets": len(rows),
        "means": means,
        "per_target": rows,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print("\nMean AUROC (few-shot):")
    for k, v in means.items():
        print(f"  {k:<16} {v:.4f}")
    print(f"Saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

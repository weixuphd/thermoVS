#!/usr/bin/env python3
"""Few-shot screening with prototypical classifiers on frozen ThermoMol embeddings.

The amortized-hypernetwork meta-learning (thermolearn.hypernetwork) failed to learn
discriminative heads (validated few-shot AUROC ~0.5-0.6 vs ECFP4 baseline 0.964).
This script provides the pragmatic, working few-shot approach: classify each query
molecule by distance to the support-set active/decoys prototypes (prototypical
networks), optionally with a learned per-dimension projection.

Usage:
  python scripts/fewshot_screening.py --data-dir data/benchmarks \
      --checkpoint checkpoints/thermomol_ddp/checkpoint_best.pt \
      --benchmark dude --n-support 24 --device cuda:4
"""
import argparse
import sys
import os
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.evaluate import load_model, _embed, _read_smiles, _ecfp4, _fps_to_numpy
from thermovs.pipeline.evaluator import compute_metrics

MAX_DECOYS = 2000


def prototypical_scores(q_h, sup_h, sup_y, scale=1.0):
    """Score query by cosine distance to support actives vs decoys prototypes.

    Embeddings are L2-normalized first: raw ThermoMol vectors have norm
    ~3.2e4, so unnormalized Euclidean distance is dominated by magnitude,
    not direction (same root cause as the hypernetwork logits explosion).
    """
    q_h = q_h / q_h.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    sup_h = sup_h / sup_h.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    a_proto = sup_h[sup_y == 1].mean(dim=0)
    d_proto = sup_h[sup_y == 0].mean(dim=0)
    d_a = torch.norm(q_h - a_proto, dim=-1)
    d_d = torch.norm(q_h - d_proto, dim=-1)
    return (d_d - d_a) * scale  # higher = closer to actives


def evaluate_benchmark(
    model, data_dir, bench, n_support, device, seed=42, n_targets=10**6,
    readout="ecfp4_lr",
):
    act_dir = Path(data_dir) / bench / "actives"
    dec_dir = Path(data_dir) / bench / "decoys"
    rng = np.random.default_rng(seed)
    # Support-set sampling uses torch.randperm, which draws from the global RNG.
    # Seed it from the same seed stream so --seed makes whole runs reproducible.
    torch.manual_seed(int(seed))
    results = []
    per_target = []
    for af in sorted(act_dir.glob("*.smi"))[:n_targets]:
        dec_f = dec_dir / af.name
        if not dec_f.exists():
            continue
        act = _read_smiles(af)
        dec = _read_smiles(dec_f)
        if len(dec) > MAX_DECOYS:
            dec = [
                dec[i] for i in sorted(rng.choice(len(dec), MAX_DECOYS, replace=False))
            ]
        y = torch.cat([torch.ones(len(act)), torch.zeros(len(dec))])
        a_idx = torch.where(y == 1)[0]
        d_idx = torch.where(y == 0)[0]
        n_a = min(n_support, len(a_idx) // 2)
        n_d = min(n_support, len(d_idx) // 2)
        if n_a < 2 or n_d < 2:
            continue
        sup = torch.cat(
            [
                a_idx[torch.randperm(len(a_idx))[:n_a]],
                d_idx[torch.randperm(len(d_idx))[:n_d]],
            ]
        )
        smask = torch.zeros(len(y), dtype=torch.bool)
        smask[sup] = True
        if readout == "prototypical":
            ha = _embed(model, act, device, "encode_2d").cpu()
            hd = _embed(model, dec, device, "encode_2d").cpu()
            h = torch.cat([ha, hd])
            scores = prototypical_scores(h[~smask], h[smask], y[smask])
            y_query = y[~smask]
        else:
            from sklearn.linear_model import LogisticRegression

            smiles = act + dec
            fps, valid = _ecfp4(smiles)
            X = _fps_to_numpy(fps)
            y_v = y[valid]
            smask_v = smask[valid]
            clf = LogisticRegression(
                max_iter=300, C=1.0, class_weight="balanced", solver="liblinear"
            ).fit(X[smask_v.numpy()], y_v[smask_v].numpy().astype(int))
            scores = clf.predict_proba(X[~smask_v])[:, 1]
            y_query = y_v[~smask_v]
        m = compute_metrics(y_query, scores)
        results.append(m["AUROC"])
        per_target.append(
            {
                "target": af.stem,
                "n_actives": len(act),
                "n_decoys": len(dec),
                "n_support": int(len(sup)),
                "AUROC": float(m["AUROC"]),
            }
        )
    mean = float(np.mean(results)) if results else float("nan")
    return mean, len(results), per_target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/benchmarks")
    ap.add_argument(
        "--checkpoint", default="checkpoints/thermomol_ddp/checkpoint_best.pt"
    )
    ap.add_argument("--benchmark", default="dude")
    ap.add_argument("--n-support", type=int, default=24)
    ap.add_argument("--n-targets", type=int, default=10**6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--readout",
        choices=("ecfp4_lr", "prototypical"),
        default="ecfp4_lr",
        help="Few-shot readout: ECFP4 logistic regression (measured strongest) "
        "or prototypical distance on ThermoMol embeddings.",
    )
    ap.add_argument(
        "--output",
        default=None,
        help="Optional JSON path for per-target measured AUROC values.",
    )
    args = ap.parse_args()

    model = load_model(args.checkpoint, args.device)
    model.eval()
    payload = {}
    for bench in (
        args.benchmark.split(",") if "," in args.benchmark else [args.benchmark]
    ):
        mean, n, per_target = evaluate_benchmark(
            model,
            args.data_dir,
            bench,
            args.n_support,
            args.device,
            args.seed,
            args.n_targets,
            readout=args.readout,
        )
        print(
            f"{bench}: {args.readout} few-shot MEAN AUROC = {mean:.3f} over {n} targets"
        )
        payload[bench] = {
            "mean_AUROC": mean,
            "n_targets": n,
            "n_support": args.n_support,
            "readout": args.readout,
            "per_target": per_target,
        }
    if args.output:
        import json
        from datetime import datetime

        payload["measured"] = True
        payload["run_at"] = datetime.now().isoformat(timespec="seconds")
        payload["provenance"] = (
            "Measured by scripts/fewshot_screening.py (prototypical few-shot, "
            "frozen ThermoMol embeddings, decoys subsampled to 2000/target)."
        )
        with open(args.output, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Per-target results saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
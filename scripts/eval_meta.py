#!/usr/bin/env python3
"""Evaluate a trained hypernetwork meta-learner on few-shot screening tasks.

Loads TaskEncoder + BayesianHypernetwork checkpoints, generates per-target
classifier heads from support sets, and reports mean query AUROC over all
DUD-E / DEKOIS / MUV targets (frozen, L2-normalized ThermoMol embeddings).

Two scorers:
  - deterministic: use the MAP head (mu).
  - bayes: average logits over `--n-samples` head draws from q(mu, logvar).

Usage:
  python scripts/eval_meta.py --checkpoint checkpoints/thermolearn_v5/meta_e150.pt \
      --cache-dir results/meta_embeddings/ --device cuda:3
"""
import argparse
import sys
import os
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_meta import (normalize_emb, build_head, apply_head,
                                sample_split, HEAD_SHAPES)
from thermovs.pipeline.evaluator import compute_metrics
from thermovs.thermolearn.task_encoder import TaskEncoder
from thermovs.thermolearn.hypernetwork import BayesianHypernetwork


def load_tasks(cache_dir):
    tasks = []
    for bench in ["dude", "dekois", "muv"]:
        for cf in sorted(Path(cache_dir).glob(f"{bench}_*.npz")):
            d = np.load(cf)
            tasks.append((cf.stem, normalize_emb(d["h"]), d["y"]))
    return tasks


def score_task(task_encoder, hypernet, h, y, sup_idx, q_idx, device, n_samples):
    h_t = torch.tensor(h, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    sup_h, sup_y = h_t[sup_idx], y_t[sup_idx]
    q_h = h_t[q_idx]
    z_task = task_encoder(sup_h, sup_y)
    dists, _ = hypernet(z_task)

    def logits_from(mu):
        params = build_head(mu, device)
        return apply_head(params, q_h)

    if n_samples <= 1:
        return logits_from(dists["dG_head"][0])
    mu, logvar = dists["dG_head"]
    acc = None
    for _ in range(n_samples):
        w = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        lg = logits_from(w)
        acc = lg if acc is None else acc + lg
    return acc / n_samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--cache-dir", default="results/meta_embeddings/")
    ap.add_argument("--n-support", type=int, default=24)
    ap.add_argument("--n-samples", type=int, default=1,
                    help="1 = deterministic MAP head; >1 = Bayesian logit averaging")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    task_encoder = TaskEncoder(d_molecule=512, d_task=128).to(args.device)
    hypernet = BayesianHypernetwork(d_task=128).to(args.device)
    task_encoder.load_state_dict(ckpt["task_encoder"])
    hypernet.load_state_dict(ckpt["hypernet"])
    task_encoder.eval(); hypernet.eval()

    tasks = load_tasks(args.cache_dir)
    print(f"{len(tasks)} tasks loaded from {args.cache_dir}")

    per_bench = {}
    for name, h, y in tasks:
        bench = name.split("_")[0]
        aurocs = []
        for s in range(args.seeds):
            split = sample_split(h, y, args.n_support, seed=42 + s)
            if split is None:
                continue
            sup_idx, q_idx = split
            with torch.no_grad():
                scores = score_task(task_encoder, hypernet, h, y,
                                    sup_idx, q_idx, args.device, args.n_samples).cpu()
            m = compute_metrics(torch.tensor(y[q_idx]), scores)
            aurocs.append(m["AUROC"])
        per_bench.setdefault(bench, []).append(float(np.mean(aurocs)))
        print(f"  {name}: AUROC={np.mean(aurocs):.3f} ({len(aurocs)} seeds)")

    print("\n== Summary (mean over targets) ==")
    for bench, vals in per_bench.items():
        print(f"{bench}: hypernetwork few-shot AUROC = {np.mean(vals):.3f} over {len(vals)} targets")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""ThermoLearn: few-shot meta-learning for virtual screening across benchmark tasks.

Amortized hypernetwork meta-learning: a TaskEncoder maps a small support set of
actives/decoys to a task embedding; a BayesianHypernetwork generates a per-task
binary classifier head from that embedding. Trained by minimizing the BCE on
held-out query molecules across ~200 DUD-E/DEKOIS/MUV targets (frozen ThermoMol
2D embeddings).

Usage:
  python scripts/train_meta.py --data-dir data/benchmarks \
      --checkpoint checkpoints/thermomol_ddp/checkpoint_best.pt \
      --checkpoint-dir checkpoints/thermolearn/ --device cuda:3
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thermovs.thermolearn.task_encoder import TaskEncoder
from thermovs.thermolearn.hypernetwork import BayesianHypernetwork
from scripts.evaluate import load_model, _read_smiles

MAX_DECOYS = 2000
# Linear generated head (512->1) with bias: (out,in)=weight, (n,)=bias
HEAD_SHAPES = [(1, 512), (1,)]


def normalize_emb(h):
    """L2-normalize molecule embeddings to unit norm.

    ThermoMol encode_2d returns raw vectors with L2 norm ~3.2e4. The
    hypernetwork head computes h@W^T + b; with such magnitudes the logits
    reach ~1e5-1e13, BCE saturates to constant gradients, and the loss only
    decays as Adam slowly shrinks W (1e13 -> 46 over 100 epochs, useless
    heads). Cosine-normalizing first bounds logits by ||W||.
    """
    return h / (np.linalg.norm(h, axis=-1, keepdims=True) + 1e-8)


def embed_target(model, actives, decoys, device):
    from scripts.evaluate import _embed
    if len(decoys) > MAX_DECOYS:
        rng = np.random.default_rng(0)
        decoys = [decoys[i] for i in sorted(rng.choice(len(decoys), MAX_DECOYS, replace=False))]
    ha = _embed(model, actives, device, "encode_2d").cpu().numpy()
    hd = _embed(model, decoys, device, "encode_2d").cpu().numpy()
    return normalize_emb(np.concatenate([ha, hd])), np.concatenate([np.ones(len(ha)), np.zeros(len(hd))])


def precompute_tasks(model, data_dir, cache_dir, device):
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for bench in ["dude", "dekois", "muv"]:
        act_dir = Path(data_dir) / bench / "actives"
        dec_dir = Path(data_dir) / bench / "decoys"
        if not act_dir.is_dir():
            continue
        for af in sorted(act_dir.glob("*.smi")):
            name = f"{bench}_{af.stem}"
            cache_file = cache_dir / f"{name}.npz"
            if cache_file.exists():
                d = np.load(cache_file)
                tasks.append((name, normalize_emb(d["h"]), d["y"]))
                continue
            dec_f = dec_dir / af.name
            if not dec_f.exists():
                continue
            act, dec = _read_smiles(af), _read_smiles(dec_f)
            if not act or not dec:
                continue
            h, y = embed_target(model, act, dec, device)
            np.savez(cache_file, h=h, y=y)
            tasks.append((name, h, y))
            print(f"  embedded {name}: {h.shape[0]} mols ({len(act)} act)", flush=True)
    return tasks


def build_head(mu, device):
    """Reshape flattened generated weights into head parameters."""
    params, idx = [], 0
    for shape in HEAD_SHAPES:
        if len(shape) == 2:
            out_f, in_f = shape
            W = mu[idx: idx + out_f * in_f].reshape(out_f, in_f).to(device)
            idx += out_f * in_f
            params.append(W)
        else:
            b = mu[idx: idx + shape[0]].to(device)
            idx += shape[0]
            params.append(b)
    return params


def apply_head(params, h):
    x = h
    n_layers = len(HEAD_SHAPES) // 2
    for i in range(n_layers):
        W = params[2 * i]
        b = params[2 * i + 1]
        x = x @ W.t() + b
        if i < n_layers - 1:
            x = F.gelu(x)
    return x.squeeze(-1)


def sample_split(h, y, n_sup, seed):
    """Stratified support + BALANCED query (equal actives/decoys) so the
    BCE meta-loss cannot be minimized by predicting the imbalanced base rate."""
    rng = np.random.default_rng(seed)
    a_idx = np.where(y == 1)[0]
    d_idx = np.where(y == 0)[0]
    n_a = min(n_sup, len(a_idx) // 2)
    n_d = min(n_sup, len(d_idx) // 2)
    if n_a < 2 or n_d < 2:
        return None
    sup_a = rng.choice(a_idx, n_a, replace=False)
    sup_d = rng.choice(d_idx, n_d, replace=False)
    sup = np.concatenate([sup_a, sup_d])
    rest_a = np.setdiff1d(a_idx, sup_a)
    rest_d = np.setdiff1d(d_idx, sup_d)
    if len(rest_a) < 4 or len(rest_d) < 4:
        return None
    n_q = 64
    q_a = rng.choice(rest_a, min(n_q, len(rest_a)), replace=False)
    q_d = rng.choice(rest_d, min(n_q, len(rest_d)), replace=False)
    q = np.concatenate([q_a, q_d])
    return sup, q


def meta_step(model_enc, task_encoder, hypernet, h, y, sup_idx, q_idx, device, kl_w=0.0):
    h_t = torch.tensor(h, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    sup_h, sup_y = h_t[sup_idx], y_t[sup_idx]
    q_h, q_y = h_t[q_idx], y_t[q_idx]

    z_task = task_encoder(sup_h, sup_y)
    dists, kl = hypernet(z_task)
    params = build_head(dists["dG_head"][0], device)

    q_logits = apply_head(params, q_h)
    s_logits = apply_head(params, sup_h)
    q_loss = F.binary_cross_entropy_with_logits(q_logits, q_y)
    s_loss = F.binary_cross_entropy_with_logits(s_logits, sup_y)
    return q_loss + s_loss + kl_w * kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/benchmarks")
    ap.add_argument("--checkpoint", default="checkpoints/thermomol_ddp/checkpoint_best.pt")
    ap.add_argument("--cache-dir", default="results/meta_embeddings/")
    ap.add_argument("--checkpoint-dir", default="checkpoints/thermolearn/")
    ap.add_argument("--log-dir", default="logs/meta/")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--tasks-per-step", type=int, default=8)
    ap.add_argument("--n-support", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kl-w", type=float, default=0.0,
                    help="Weight on the z_task KL regularizer (0 disables; the default 0.01 "
                         "earlier collapsed z_task->0, giving random few-shot AUROC).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    log_dir = Path(args.log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(log_dir / "train.log"), logging.StreamHandler()])
    logger = logging.getLogger("meta")
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    logger.info("Loading frozen ThermoMol …")
    model_enc = load_model(args.checkpoint, args.device)
    model_enc.eval()

    logger.info("Precomputing task embeddings …")
    tasks = precompute_tasks(model_enc, args.data_dir, args.cache_dir, args.device)
    logger.info(f"{len(tasks)} tasks loaded")

    task_encoder = TaskEncoder(d_molecule=512, d_task=128).to(args.device)
    hypernet = BayesianHypernetwork(d_task=128).to(args.device)
    optimizer = torch.optim.AdamW(
        list(task_encoder.parameters()) + list(hypernet.parameters()), lr=args.lr, weight_decay=1e-4)

    n_steps = args.epochs * max(1, len(tasks) // args.tasks_per_step)
    step = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time(); tot = 0.0; n = 0
        order = np.random.default_rng(args.seed + epoch).permutation(len(tasks))
        for batch_start in range(0, len(order), args.tasks_per_step):
            task_idxs = order[batch_start: batch_start + args.tasks_per_step]
            optimizer.zero_grad()
            loss = torch.zeros((), device=args.device)
            for ti in task_idxs:
                name, h, y = tasks[ti]
                split = sample_split(h, y, args.n_support, args.seed + step)
                if split is None:
                    continue
                sup_idx, q_idx = split
                loss = loss + meta_step(model_enc, task_encoder, hypernet, h, y,
                                        sup_idx, q_idx, args.device, kl_w=args.kl_w)
            if loss.item() == 0:
                continue
            loss = loss / len(task_idxs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(task_encoder.parameters()) + list(hypernet.parameters()), 1.0)
            optimizer.step()
            tot += loss.item(); n += 1; step += 1
            if n % 25 == 0:
                logger.info(f"E{epoch} step {n} | loss={tot/n:.4f}")
        avg = tot / max(n, 1)
        logger.info(f"Epoch {epoch}/{args.epochs} | loss={avg:.4f} | time={time.time()-t0:.1f}s")
        torch.save({"task_encoder": task_encoder.state_dict(),
                    "hypernet": hypernet.state_dict(), "epoch": epoch, "loss": avg},
                   ckpt_dir / f"meta_e{epoch}.pt")
    logger.info("Training complete")


if __name__ == "__main__":
    main()
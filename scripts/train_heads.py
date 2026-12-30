#!/usr/bin/env python3
"""Train ThermoHeads (dG/dH/-TdS decomposition heads) on ITC thermodynamics.

Feature = frozen ThermoMol 2D embedding (or ECFP4) of the ligand, projected to
d_fused; targets are the three thermodynamic labels. The multi-task loss also
enforces the physics identity  dG == dH - TdS.

Data (real): data/itc.tsv with columns smiles, dG, dH, TdS (kcal/mol) — see
scripts/prepare_itc.py for the accepted raw formats and acquisition sources.

--synthetic: no labels required; generates internally consistent labels
(dH ~ N(-9, 3), TdS ~ N(4.5, 3), dG = dH - TdS) on random or real-molecule
features. Use it to smoke-test the loop: an honest model should reach
near-zero dG/dH/TdS error AND satisfy dG == dH - TdS by construction.

Usage:
  python scripts/train_heads.py --data data/itc.tsv \
      --checkpoint checkpoints/thermomol_ddp/checkpoint_best.pt --device cuda:4
  python scripts/train_heads.py --synthetic --n 4000 --device cuda:4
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

from thermovs.thermoheads.heads import ThermodynamicPredictionHeads
from thermovs.thermoheads.losses import ThermoMultiTaskLoss

DTYPES = {"dG": torch.float32, "dH": torch.float32, "TdS": torch.float32}


def load_real_data(path, model, device):
    """smiles,dG[,dH,TdS] -> (features, targets).

    dG is required; dH/TdS may be empty (dG-anchored PDBBind data) — in that
    case only the dG regression + physics identity supervise those heads.

    `path` may be a single file or a comma-separated list of files for joint
    training (e.g. PDBBind dG-anchored + PLBD triplets). Rows are concatenated;
    per-row label presence is tracked so the loss can mask missing heads.

    Returns:
        feats, targets dict, smiles list, mask dict (key -> bool tensor).
    """
    from scripts.evaluate import _embed  # deferred: rdkit needed
    paths = [p.strip() for p in str(path).split(",") if p.strip()]
    rows = []
    for one in paths:
        with open(one) as f:
            header = f.readline().split()
            assert header[0].lower() in ("smiles", "smile"), f"bad header in {one}"
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 2 or not p[0].strip():
                    continue
                try:
                    dg = float(p[1])
                except ValueError:
                    continue
                dh = TdS = None
                if len(p) >= 4:
                    try:
                        dh, TdS = float(p[2]), float(p[3])
                    except ValueError:
                        pass
                rows.append((p[0], dg, dh, TdS, one))
    if not rows:
        raise SystemExit("No valid dG entries found. Check input columns (smiles,dG[,dH,TdS]).")
    smis = [r[0] for r in rows]
    feats = _embed(model, smis, device, "encode_2d").cpu()
    t = {"dG": torch.tensor([r[1] for r in rows], dtype=torch.float32),
         "dH": torch.tensor([r[2] if r[2] is not None else 0.0 for r in rows],
                            dtype=torch.float32),
         "TdS": torch.tensor([r[3] if r[3] is not None else 0.0 for r in rows],
                             dtype=torch.float32)}
    m = {"dG": torch.ones(len(rows), dtype=torch.bool),
         "dH": torch.tensor([r[2] is not None for r in rows]),
         "TdS": torch.tensor([r[3] is not None for r in rows])}
    n_sup = {k: int(v.sum()) for k, v in m.items()}
    print(f"  supervision: {n_sup} / {len(rows)} rows from {len(paths)} file(s)")
    return feats, t, smis, m


def synthetic_data(n, seed=0):
    """Internally consistent labels with a LEARNABLE feature->label link:
    dH and TdS are linear functions of two feature directions plus noise, and
    dG = dH - TdS exactly. A correct trainer should recover r(dG) -> ~0.9 and
    dG == dH - TdS on held-out data."""
    rng = np.random.default_rng(seed)
    feats = torch.tensor(rng.standard_normal((n, 512)), dtype=torch.float32)
    dH = torch.tensor(-9.0 + 3.0 * rng.standard_normal(n) +
                      2.5 * feats[:, 0].numpy(), dtype=torch.float32)
    TdS = torch.tensor(4.5 + 3.0 * rng.standard_normal(n) +
                       2.5 * feats[:, 1].numpy(), dtype=torch.float32)
    dG = dH - TdS
    return feats, {"dG": dG, "dH": dH, "TdS": TdS}


def pearson(y, p):
    y = y - y.mean(); p = p - p.mean()
    return float((y * p).sum() / (y.norm() * p.norm() + 1e-8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="data/itc.tsv (smiles dG dH TdS)")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--checkpoint", default="checkpoints/thermomol_ddp/checkpoint_best.pt")
    ap.add_argument("--out-dir", default="checkpoints/thermoheads/")
    ap.add_argument("--log-dir", default="logs/thermoheads/")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--upsample-triplets", type=int, default=0,
                    help="Repeat fully-labeled (dG+dH+TdS) rows N extra times so "
                         "the small PLBD triplet set is not drowned by dG-only rows "
                         "(0 = no upsampling).")
    ap.add_argument("--physics-weight", type=float, default=0.5,
                    help="Weight of the dG == dH - TdS identity (default 0.5; "
                         "lower it if the constraint fights dG regression on "
                         "mixed dG-only + triplet data).")
    ap.add_argument("--freeze-dg-epochs", type=int, default=0,
                    help="Two-stage training: freeze the dG head for the first N "
                         "epochs so the dH/TdS heads settle first (or vice versa "
                         "via --freeze-h-ts; for mixed dG-only + triplet data).")
    ap.add_argument("--freeze-h-ts", action="store_true",
                    help="With --freeze-dg-epochs N: freeze dH/TdS heads instead, "
                         "letting the dG head converge on the broad set first.")
    ap.add_argument("--standardize-targets", action="store_true",
                    help="Z-score dG/dH/TdS targets (stats from train split) for "
                         "joint training across datasets with different label "
                         "scales; predictions are de-standardized for metrics.")
    args = ap.parse_args()
    assert args.synthetic or args.data, "need --data itc.tsv or --synthetic"

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(log_dir / "train.log"), logging.StreamHandler()])
    logger = logging.getLogger("heads")
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    # ---- features + targets ----
    masks = None
    if args.synthetic:
        X, y = synthetic_data(args.n)
        logger.info(f"synthetic {args.n} samples (real feature manifold: use --data)")
    else:
        from scripts.evaluate import load_model
        model_enc = load_model(args.checkpoint, args.device)
        model_enc.eval()
        X, y, smis, masks = load_real_data(args.data, model_enc, args.device)
        logger.info(f"real ITC data: {len(smis)} entries")
        if args.upsample_triplets > 0 and masks is not None:
            full = masks["dH"] & masks["TdS"]
            n_full = int(full.sum())
            if n_full > 0:
                rep_idx = torch.where(full)[0].repeat(args.upsample_triplets)
                X = torch.cat([X, X[rep_idx].clone()], dim=0)
                y = {k: torch.cat([v, v[rep_idx].clone()]) for k, v in y.items()}
                masks = {k: torch.cat([v, v[rep_idx].clone()]) for k, v in masks.items()}
                smis = smis + [smis[i] for i in rep_idx.tolist()]
                logger.info(f"upsampled {n_full} triplets x{args.upsample_triplets} "
                            f"-> {len(X)} rows")
    n = len(X)
    X = F.normalize(X, dim=-1)
    if masks is not None:
        # Stratified split: triplet rows (dH-labeled) spread across
        # train/val/test so every split supervises all three heads.
        full = (masks["dH"] & masks["TdS"]).cpu()
        full_idx = torch.where(full)[0]
        rest_idx = torch.where(~full)[0]
        g = torch.Generator().manual_seed(args.seed)
        full_perm = full_idx[torch.randperm(len(full_idx), generator=g)]
        rest_perm = rest_idx[torch.randperm(len(rest_idx), generator=g)]
        def _split(idx, n=n):
            n_tr, n_va = int(len(idx) * 0.8), int(len(idx) * 0.1)
            return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
        f_tr, f_va, f_te = _split(full_perm)
        r_tr, r_va, r_te = _split(rest_perm)
        tr = torch.cat([f_tr, r_tr])[torch.randperm(len(f_tr) + len(r_tr), generator=g)]
        va = torch.cat([f_va, r_va])
        te = torch.cat([f_te, r_te])
        logger.info(f"stratified split: triplets train/val/test = "
                    f"{len(f_tr)}/{len(f_va)}/{len(f_te)}")
    else:
        idx = torch.randperm(n)
        n_tr = int(n * 0.8); n_va = int(n * 0.1)
        tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
    X, y = X.to(args.device), {k: v.to(args.device) for k, v in y.items()}
    if masks is not None:
        masks = {k: v.to(args.device) for k, v in masks.items()}

    # Optional target standardization (joint training across label scales).
    tstats = {}
    if args.standardize_targets and not args.synthetic:
        for k in ["dG", "dH", "TdS"]:
            if k in y and (masks is None or masks[k].float().sum() > 1):
                ref = y[k][tr] if masks is None else y[k][tr][masks[k][tr]]
                mu, sd = ref.mean(), ref.std().clamp(min=1e-6)
                tstats[k] = (mu, sd)
                y[k] = (y[k] - mu) / sd
        logger.info("target stats: " +
                    ", ".join(f"{k}=(mu={float(mu):.2f},sd={float(sd):.2f})"
                              for k, (mu, sd) in tstats.items()))

    proj = nn.Sequential(nn.Linear(X.shape[1], 256), nn.GELU(), nn.LayerNorm(256)).to(args.device)
    heads = ThermodynamicPredictionHeads(d_fused=256).to(args.device)
    loss_fn = ThermoMultiTaskLoss()
    if args.physics_weight != 0.5:
        loss_fn.weights["physics"] = args.physics_weight
        logger.info(f"physics weight overridden -> {args.physics_weight}")
    opt = torch.optim.AdamW(list(proj.parameters()) + list(heads.parameters()),
                            lr=args.lr, weight_decay=1e-4)

    def run(split, train=False):
        if train: proj.train(); heads.train()
        else: proj.eval(); heads.eval()
        tot = {"dG": 0.0, "dH": 0.0, "TdS": 0.0, "total": 0.0}
        n_ = 0
        with torch.set_grad_enabled(train):
            for s in range(0, len(split), args.batch_size):
                b = split[s:s + args.batch_size]
                h = heads(proj(X[b]))
                h = {k: (v.squeeze(-1) if k in ("dG", "dH", "TdS", "selectivity")
                         else v) for k, v in h.items()}
                tgt = {k: v[b] for k, v in y.items()}
                bmask = {k: v[b] for k, v in masks.items()} if masks else None
                losses = loss_fn(h, tgt, bmask)
                if train:
                    opt.zero_grad(); losses["total"].backward(); opt.step()
                for k in tot:
                    tot[k] += losses.get(k, torch.zeros((), device=args.device)).item() * len(b)
                n_ += len(b)
        return {k: v / n_ for k, v in tot.items()}

    def destd(h, k):
        if k in tstats:
            mu, sd = tstats[k]
            return h * sd + mu
        return h

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if args.freeze_dg_epochs > 0:
            freeze_dg = (epoch <= args.freeze_dg_epochs) != args.freeze_h_ts
            for p in heads.dG_head.parameters():
                p.requires_grad = not freeze_dg
            for p in list(heads.dH_head.parameters()) + list(heads.TdS_head.parameters()):
                p.requires_grad = freeze_dg
            if epoch == 1 or epoch == args.freeze_dg_epochs + 1:
                frozen = "dG" if freeze_dg else "dH/TdS"
                logger.info(f"stage: {frozen} head(s) frozen")
        run(tr, train=True)
        m = run(va)
        # consistency check on validation predictions
        heads.eval()
        with torch.no_grad():
            h = heads(proj(X[va]))
            h = {k: (v.squeeze(-1) if k in ("dG", "dH", "TdS", "selectivity")
                     else v) for k, v in h.items()}
            phys = F.mse_loss(destd(h["dG"], "dG"),
                              destd(h["dH"], "dH") - destd(h["TdS"], "TdS")).item()
            rdG = pearson(destd(y["dG"][va], "dG"), destd(h["dG"], "dG"))
        logger.info(f"E{epoch} va_dG={m['dG']:.4f} va_dH={m['dH']:.4f} va_TdS={m['TdS']:.4f} "
                    f"total={m['total']:.4f} phys_consist={phys:.4f} r(dG)={rdG:.3f} "
                    f"({time.time()-t0:.0f}s)")
        torch.save({"proj": proj.state_dict(), "heads": heads.state_dict(),
                    "epoch": epoch, "loss": m["total"]}, out / f"heads_e{epoch}.pt")

    # test
    m = run(te)
    heads.eval()
    with torch.no_grad():
        h = heads(proj(X[te]))
        h = {k: (v.squeeze(-1) if k in ("dG", "dH", "TdS", "selectivity")
                 else v) for k, v in h.items()}
        phys = F.mse_loss(destd(h["dG"], "dG"),
                          destd(h["dH"], "dH") - destd(h["TdS"], "TdS")).item()
        rdG = pearson(destd(y["dG"][te], "dG"), destd(h["dG"], "dG"))
        print(f"TEST dG_mse={m['dG']:.4f} dH_mse={m['dH']:.4f} TdS_mse={m['TdS']:.4f} "
              f"physics_consistency={phys:.4f} r(dG)={rdG:.3f}")


if __name__ == "__main__":
    main()

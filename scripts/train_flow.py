#!/usr/bin/env python3
"""ThermoFlow: flow-matching training for 3D conformer generation + entropy.

Objective (flow matching / velocity matching):
  x0 ~ N(0, 3^2), x1 = conformer coords, xt = (1-t)x0 + t x1
  target velocity = x1 - x0;  loss = MSE(v_theta(xt, t), x1 - x0)

Note: the ThermoFlow velocity field is a per-atom MLP (no inter-atom
interaction), so generated "conformers" are point-cloud approximations.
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
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thermovs.thermoflow.model import ThermoFlow
from thermovs.data.dataset import MoleculeDataset
from thermovs.data.collate import molecule_collate


class GraphCondition(nn.Module):
    """Per-molecule condition: mean-pool atom features -> d_model."""

    def __init__(self, d_in: int = 55, d_model: int = 512):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_in, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.d_model = d_model

    def forward(self, atom_features, batch_idx):
        h = self.proj(atom_features)  # (N, d_model)
        num_mol = batch_idx.max().item() + 1
        out = torch.zeros(num_mol, self.d_model, device=h.device)
        out.scatter_add_(0, batch_idx.unsqueeze(-1).expand(-1, self.d_model), h)
        counts = torch.zeros(num_mol, device=h.device)
        counts.scatter_add_(0, batch_idx, torch.ones(h.shape[0], device=h.device))
        return out / counts.clamp(min=1).unsqueeze(-1)


def flow_loss(model, graph_cond_net, atom_features, coords, batch_idx, noise_std=3.0):
    """Velocity-matching loss over molecules in the batch (per-molecule forward)."""
    num_mol = batch_idx.max().item() + 1
    cond = graph_cond_net(atom_features, batch_idx)  # (num_mol, d_model)
    protein_cond = torch.zeros(model.d_model, device=coords.device)  # 1-D (d_model,)
    total = torch.zeros((), device=coords.device)
    n = 0
    for mol in range(num_mol):
        mask = batch_idx == mol
        x1 = coords[mask]  # (n_atoms, 3)
        if x1.shape[0] == 0 or x1.norm(dim=-1).max() < 1e-6:
            continue  # no conformer
        t = torch.rand(1, device=coords.device)
        x0 = torch.randn_like(x1) * noise_std
        xt = (1 - t) * x0 + t * x1
        v_target = x1 - x0
        v_pred = model(xt, t, atom_features[mask],
                       protein_cond, cond[mol])  # cond[mol] is 1-D (d_model,)
        total = total + F.mse_loss(v_pred, v_target)
        n += 1
    return (total / max(n, 1)), n


def main():
    ap = argparse.ArgumentParser(description="ThermoFlow flow-matching training")
    ap.add_argument("--data", default="data/pretrain/train_1m.smi")
    ap.add_argument("--sample-frac", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--checkpoint-dir", default="checkpoints/thermoflow/")
    ap.add_argument("--log-dir", default="logs/flow/")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    log_dir = Path(args.log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_dir / "train.log"), logging.StreamHandler()],
    )
    logger = logging.getLogger("flow")

    torch.manual_seed(args.seed); np.random.seed(args.seed)

    device = args.device
    model = ThermoFlow(d_model=args.d_model, num_ipa_blocks=args.blocks,
                       num_conformers=100).to(device)
    cond_net = GraphCondition(d_model=args.d_model).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(cond_net.parameters()), lr=args.lr, weight_decay=1e-4
    )

    dataset = MoleculeDataset(args.data, generate_conformers=True, num_conformers=5)
    if args.sample_frac < 1.0:
        indices = np.random.default_rng(args.seed).choice(len(dataset),
                                                          int(len(dataset) * args.sample_frac),
                                                          replace=False)
        dataset = torch.utils.data.Subset(dataset, indices)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                        shuffle=True, persistent_workers=(args.num_workers > 0),
                        collate_fn=lambda b: molecule_collate(b))
    logger.info(f"Data: {len(dataset)} molecules, {len(loader)} batches/epoch")

    model.train(); cond_net.train()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time(); tot = 0.0; steps = 0
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            if "coords" not in batch or batch["coords"].numel() == 0:
                continue
            loss, n = flow_loss(model, cond_net, batch["atom_features_flat"],
                                batch["coords"], batch["batch_idx_flat"])
            if n == 0:
                continue
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(cond_net.parameters()), 1.0)
            optimizer.step()
            tot += loss.item(); steps += 1
            if steps % 20 == 0:
                logger.info(f"E{epoch} step {steps} | loss={tot/steps:.4f}")
        avg = tot / max(steps, 1)
        logger.info(f"Epoch {epoch}/{args.epochs} | loss={avg:.4f} | time={time.time()-t0:.1f}s")
        torch.save({"model": model.state_dict(), "cond": cond_net.state_dict(),
                    "epoch": epoch, "loss": avg,
                    "config": {"d_model": args.d_model, "blocks": args.blocks}},
                   ckpt_dir / f"flow_e{epoch}.pt")
    logger.info("Training complete")


if __name__ == "__main__":
    main()
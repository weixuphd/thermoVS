#!/usr/bin/env python3
"""Train ThermoInterface (SE(3)-aware protein-ligand interface) on PDBBind refined.

Task: predict binding affinity (pKd) from the 3D protein-pocket / ligand complex.
The pocket AA embedding doubles as a trained ThermoPocket protein encoder.

Usage:
  python scripts/train_interface.py --data-dir data/pdbbind \
      --checkpoint-dir checkpoints/thermointerface/ --device cuda:0
"""
import argparse
import glob
import json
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

from thermovs.thermointerface.model import ThermoInterface

N_ELEM = 12   # C,N,O,S,P,F,Cl,Br,I,B,OTHER + pad
N_AA = 21     # 20 AA + pad

# Distance shells for contact histograms (Angstrom, over ligand-atom <-> C-alpha pairs).
SHELL_EDGES = [0.0, 3.5, 5.0, 6.5, 8.0, 10.0, 15.0, 1e9]
N_SHELLS = len(SHELL_EDGES) - 1
N_GLOBAL = 2 * N_SHELLS + 3   # per-shell atom/residue contact counts + n_lig + n_pock + min-dist sum


def shell_counts(dists, row_valid, col_valid):
    """Per-row histogram of pairwise distances over VALID columns.

    dists (B,Ni,Nj); returns (B,Ni,N_SHELLS) counts. Pad rows/cols are
    excluded (padded coords are zeros, whose fake 0-distance contacts must
    never be counted).
    """
    valid = row_valid.unsqueeze(2) & col_valid.unsqueeze(1)
    counts = []
    for s in range(N_SHELLS):
        in_s = (dists >= SHELL_EDGES[s]) & (dists < SHELL_EDGES[s + 1]) & valid
        counts.append(in_s.float().sum(-1))
    return torch.stack(counts, dim=-1)


def global_contact_feats(dists, lig_mask, pock_mask):
    """Compact global geometry descriptor (the shallow signal that a simple
    MLP can learn directly; provided as a head shortcut so the deep stack is
    never the only path from contacts to the prediction)."""
    valid = lig_mask.unsqueeze(2) & pock_mask.unsqueeze(1)
    feats = []
    for s in range(N_SHELLS):
        in_s = (dists >= SHELL_EDGES[s]) & (dists < SHELL_EDGES[s + 1]) & valid
        feats.append((in_s.any(-1) & lig_mask).float().sum(-1))    # lig atoms w/ contact
        feats.append((in_s.any(-2) & pock_mask).float().sum(-1))   # pocket res w/ contact
    feats.append(lig_mask.float().sum(-1))
    feats.append(pock_mask.float().sum(-1))
    min_d = dists.masked_fill(~valid, float("inf")).min(-1).values
    feats.append(min_d.masked_fill(~lig_mask, 0.0).sum(-1))
    return torch.stack(feats, dim=-1)  # (B,N_GLOBAL)


class LigandGNN(nn.Module):
    """2-layer GIN over the ligand 2D bond graph (connectivity re-perceived
    from the 3D conformer by scripts/add_bonds.py)."""

    def __init__(self, d_model, layers=2):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model)))

    def forward(self, h, adj):
        # h (B,N,D), adj (B,N,N) dense float adjacency (no self-loops)
        for blk in self.blocks:
            neigh = torch.bmm(adj, h)
            h = blk((1 + self.eps) * h + neigh)
        return h


class InterfaceAffinity(nn.Module):
    """Ligand/pocket embedding + geometry-context injection + ThermoInterface
    + affinity head.

    Token-level context: each ligand atom (pocket residue) receives the
    log1p histogram of its distances to the pocket (ligand), so contact
    geometry is present per token instead of only as a learnable attention
    bias. A global contact descriptor is also concatenated to the pooled
    representation, giving the head a direct (shallow) signal path.
    """

    def __init__(self, d_model=128, num_layers=3, num_heads=4, pocket_full=True,
                 dropout=0.1):
        super().__init__()
        self.full = pocket_full
        self.lig_emb = nn.Embedding(N_ELEM, d_model)
        self.pock_emb = nn.Embedding(N_AA, d_model)       # residue identity
        self.pock_elem_emb = nn.Embedding(N_ELEM, d_model) if pocket_full else None
        self.lig_gnn = LigandGNN(d_model, layers=2)
        self.lig_ctx = nn.Linear(N_SHELLS, d_model)
        self.pock_ctx = nn.Linear(N_SHELLS, d_model)
        self.inj_ln = nn.LayerNorm(d_model)
        self.interface = ThermoInterface(
            d_model=d_model, num_layers=num_layers, num_heads=num_heads,
            num_rbf=32, r_cutoff=8.0, dropout=dropout,
        )
        self.global_proj = nn.Sequential(nn.Linear(N_GLOBAL, d_model), nn.GELU())
        self.affinity_head = nn.Sequential(
            nn.Linear(d_model * 2, 64), nn.GELU(), nn.Linear(64, 1),
        )

    def forward(self, lig_elem, lig_coord, lig_bonds, pock_elem, pock_aa, pock_coord,
                return_features: bool = False):
        B, Nl = lig_elem.shape
        Np = pock_aa.shape[1]
        lig_mask = (lig_elem > 0).bool()
        # full mode: pock_elem holds heavy-atom element ids (pad 0);
        # ca mode: pock_elem is all zeros, mask on residue ids instead.
        pock_mask = (pock_elem > 0).bool() if self.full else (pock_aa > 0).bool()

        h_lig = self.lig_gnn(self.lig_emb(lig_elem), lig_bonds.float())  # (B,Nl,D)
        h_pock = self.pock_emb(pock_aa)                                   # (B,Np,D)
        if self.full:
            h_pock = h_pock + self.pock_elem_emb(pock_elem)

        # Pairwise ligand-pocket distances (padded rows/cols land far away).
        diff = lig_coord.unsqueeze(2) - pock_coord.unsqueeze(1)  # (B,Nl,Np,3)
        dists = diff.norm(dim=-1)                                # (B,Nl,Np)

        # Per-token contact histograms, log-scaled, injected via a projection.
        ctx_lig = torch.log1p(shell_counts(dists, lig_mask, pock_mask))          # (B,Nl,S)
        ctx_pock = torch.log1p(shell_counts(dists.transpose(1, 2), pock_mask, lig_mask))
        h_lig = self.inj_ln(h_lig + self.lig_ctx(ctx_lig))
        h_pock = self.inj_ln(h_pock + self.pock_ctx(ctx_pock))

        out = self.interface(h_lig, h_pock, lig_coord, pock_coord, lig_mask, pock_mask)

        g = torch.log1p(global_contact_feats(dists, lig_mask, pock_mask))
        g = self.global_proj(g)                   # (B,D)
        feat = torch.cat([out["h_interface"], g], dim=-1)
        if return_features:
            return feat
        return self.affinity_head(feat).squeeze(-1)


def collate(items):
    """items: list of dicts with np arrays. Pads to max sizes in batch."""
    full = "pock_elem" in items[0]
    max_lig = max(i["lig_elem"].shape[0] for i in items)
    max_pock = max(i["pock_aa"].shape[0] for i in items)
    B = len(items)
    lig_elem = torch.zeros(B, max_lig, dtype=torch.long)
    lig_coord = torch.zeros(B, max_lig, 3)
    lig_bonds = torch.zeros(B, max_lig, max_lig)
    pock_elem = torch.zeros(B, max_pock, dtype=torch.long)
    pock_aa = torch.zeros(B, max_pock, dtype=torch.long)
    pock_coord = torch.zeros(B, max_pock, 3)
    pkd = torch.zeros(B)
    for bi, it in enumerate(items):
        nl, npk = it["lig_elem"].shape[0], it["pock_aa"].shape[0]
        lig_elem[bi, :nl] = torch.tensor(it["lig_elem"] + 1)  # +1 leaves 0 as pad
        lig_coord[bi, :nl] = torch.tensor(it["lig_coord"])
        lig_bonds[bi, :nl, :nl] = torch.tensor(it["lig_bonds"])
        if full:
            pock_elem[bi, :npk] = torch.tensor(it["pock_elem"] + 1)
        pock_aa[bi, :npk] = torch.tensor(it["pock_aa"] + 1)
        pock_coord[bi, :npk] = torch.tensor(it["pock_coord"])
        pkd[bi] = it["pkd"]
    return lig_elem, lig_coord, lig_bonds, pock_elem, pock_aa, pock_coord, pkd


def load_split(data_dir, split):
    meta = json.load(open(Path(data_dir) / "meta.json"))
    items = []
    for m in meta:
        if m["split"] != split:
            continue
        p = Path(data_dir) / "complexes" / f"{m['pdbid']}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        item = {"lig_elem": d["lig_elem"], "lig_coord": d["lig_coord"],
                "lig_bonds": d["lig_bonds"],
                "pock_aa": d["pock_aa"], "pock_coord": d["pock_coord"],
                "pkd": float(d["pkd"])}
        if "pock_elem" in d.files:
            item["pock_elem"] = d["pock_elem"]
        items.append(item)
    return items


def filter_pocket_cutoff(items, cutoff):
    """Keep only pocket atoms within `cutoff` of any ligand atom (denoising)."""
    out = []
    for it in items:
        if "pock_elem" not in it:
            out.append(it)
            continue
        d = np.linalg.norm(it["lig_coord"][:, None, :] - it["pock_coord"][None, :, :], axis=-1).min(0)
        keep = np.where(d <= cutoff)[0]
        if len(keep) == 0:
            out.append(it)
            continue
        n = dict(it)
        for k in ("pock_elem", "pock_aa", "pock_coord"):
            n[k] = it[k][keep]
        out.append(n)
    return out


def pearson(y, p):
    y = y - y.mean(); p = p - p.mean()
    return float((y * p).sum() / (y.norm() * p.norm() + 1e-8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pdbbind")
    ap.add_argument("--checkpoint-dir", default="checkpoints/thermointerface/")
    ap.add_argument("--log-dir", default="logs/interface/")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--pocket-cutoff", type=float, default=None,
                    help="keep only pocket atoms within this distance (A) of the ligand")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ckpt_dir = Path(args.checkpoint_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(log_dir / "train.log"), logging.StreamHandler()])
    logger = logging.getLogger("iface")
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    train_items = load_split(args.data_dir, "train")
    val_items = load_split(args.data_dir, "val")
    test_items = load_split(args.data_dir, "test")
    if args.pocket_cutoff:
        train_items = filter_pocket_cutoff(train_items, args.pocket_cutoff)
        val_items = filter_pocket_cutoff(val_items, args.pocket_cutoff)
        test_items = filter_pocket_cutoff(test_items, args.pocket_cutoff)
        logger.info(f"pocket cutoff {args.pocket_cutoff} A -> "
                    f"median pocket atoms {int(np.median([len(i['pock_aa']) for i in train_items]))}")
    logger.info(f"train={len(train_items)} val={len(val_items)} test={len(test_items)}")
    pocket_full = "pock_elem" in train_items[0]
    logger.info(f"pocket mode: {'full-atom' if pocket_full else 'C-alpha-only'}")

    model = InterfaceAffinity(d_model=args.d_model, num_layers=args.num_layers,
                              pocket_full=pocket_full, dropout=args.dropout).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def run(items, train=False, epoch=0):
        if train:
            model.train()
        else:
            model.eval()
        preds, ys = [], []
        total = 0.0
        # Different batch composition every epoch (fixed seed otherwise lets
        # the optimizer settle on per-batch means without learning structure).
        rng = np.random.default_rng(args.seed + (epoch * 100000 if train else 0))
        order = rng.permutation(len(items))
        with torch.set_grad_enabled(train):
            for s in range(0, len(order), args.batch_size):
                batch = [items[i] for i in order[s:s + args.batch_size]]
                lig_e, lig_c, lig_b, pock_e, pock_a, pock_c, pkd = [
                    x.to(args.device) for x in collate(batch)]
                if train:
                    opt.zero_grad()
                pred = model(lig_e, lig_c, lig_b, pock_e, pock_a, pock_c)
                loss = F.mse_loss(pred, pkd)
                if train:
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                total += loss.item() * len(batch)
                preds.append(pred.detach().cpu()); ys.append(pkd.cpu())
        p = torch.cat(preds); y = torch.cat(ys)
        mse = float(F.mse_loss(p, y))
        return total / len(items), mse, mse ** 0.5, pearson(y, p)

    best_r = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_mse, _, _, _ = run(train_items, train=True, epoch=epoch)
        va_mse, _, va_rmse, va_r = run(val_items)
        logger.info(f"E{epoch} train_mse={tr_mse:.4f} val_mse={va_mse:.4f} "
                    f"val_rmse={va_rmse:.4f} val_pearson={va_r:.4f} ({time.time()-t0:.0f}s)")
        torch.save({"model": model.state_dict(), "epoch": epoch,
                    "val_pearson": va_r, "val_mse": va_mse},
                   ckpt_dir / f"interface_e{epoch}.pt")
        if va_r > best_r:
            best_r = va_r
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_pearson": va_r}, ckpt_dir / "interface_best.pt")

    # Final test eval
    model.load_state_dict(torch.load(ckpt_dir / "interface_best.pt", map_location="cpu")["model"])
    te_mse, _, te_rmse, te_r = run(test_items)
    logger.info(f"TEST: mse={te_mse:.4f} rmse={te_rmse:.4f} pearson={te_r:.4f}")


if __name__ == "__main__":
    main()
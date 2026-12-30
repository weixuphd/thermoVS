"""Fused M5 inference: broad dG head + narrow triplet heads.

Complementary supervision (joint optimization conflicts, verified):
- heads_real (PDBBind 4407 dG, R2=0.77): dG prediction (broad chemistry)
- heads_plbd (PLBD 207 triplets, R2=0.71): dH/TdS prediction (deep thermo)

Fusion: dG from the broad head; dH/TdS from the triplet heads, shifted so
that dH - TdS == dG_broad (physics identity enforced at inference).

Usage:
    python scripts/predict_fused_heads.py --smiles 'CCO' \\
        --dg-ckpt checkpoints/heads_real/heads_e60.pt \\
        --triplet-ckpt checkpoints/heads_plbd/heads_e100.pt \\
        --encoder checkpoints/thermomol_ddp/checkpoint_best.pt
"""
import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thermovs.thermoheads.heads import ThermodynamicPredictionHeads


def load_heads(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    proj = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.LayerNorm(256))
    heads = ThermodynamicPredictionHeads(d_fused=256)
    proj.load_state_dict(ckpt["proj"])
    heads.load_state_dict(ckpt["heads"])
    proj.to(device).eval()
    heads.to(device).eval()
    return proj, heads


def main():
    ap = argparse.ArgumentParser(description="Fused M5 thermodynamic prediction.")
    ap.add_argument("--smiles", required=True)
    ap.add_argument("--dg-ckpt", required=True, help="broad dG head (heads_real)")
    ap.add_argument("--triplet-ckpt", required=True, help="triplet heads (heads_plbd)")
    ap.add_argument("--encoder", default="checkpoints/thermomol_ddp/checkpoint_best.pt")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from scripts.evaluate import load_model, _embed
    enc = load_model(args.encoder, args.device)
    enc.eval()
    with torch.no_grad():
        feat = F.normalize(_embed(enc, [args.smiles], args.device, "encode_2d")).cpu()

    proj_b, heads_b = load_heads(args.dg_ckpt, args.device)
    proj_t, heads_t = load_heads(args.triplet_ckpt, args.device)
    with torch.no_grad():
        f_b = feat.to(args.device)
        dg = heads_b(proj_b(f_b))["dG"].item()
        out_t = heads_t(proj_t(f_b))
        dh, tds = out_t["dH"].item(), out_t["TdS"].item()
    # Enforce identity: shift (dH, TdS) symmetrically so dH - TdS == dG
    resid = dg - (dh - tds)
    dh += resid / 2
    tds -= resid / 2
    print(f"SMILES: {args.smiles}")
    print(f"dG  = {dg:.3f} kcal/mol  (broad head, PDBBind-4407)")
    print(f"dH  = {dh:.3f} kcal/mol  (triplet head, PLBD-207, shifted)")
    print(f"TdS = {tds:.3f} kcal/mol  (triplet head, PLBD-207, shifted)")
    print(f"check dH - TdS = {dh - tds:.3f} == dG")


if __name__ == "__main__":
    main()

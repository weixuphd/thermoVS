#!/usr/bin/env python3
"""Add ligand 2D bond adjacency to PDBBind npz caches (inferred from 3D coords).

The original ligand SDFs are no longer available, so bonds are re-perceived
from heavy-atom coordinates using covalent radii + a tolerance:
  bond if r_min < d_ij <= radius[i] + radius[j] + tol
Tolerance 0.45 A is standard practice for coordinate->graph reconstruction and
is reliable for drug-like organics (C/N/O/S/P/halogen). Output is written
in-place as `lig_bonds`: a symmetric (N,N) uint8 matrix (no self-loops), so
the 2D connectivity is available to a GNN encoder without keeping the SDF.

Usage:
  python scripts/add_bonds.py --data-dir data/pdbbind
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np

# Covalent radii (A) indexed by the raw element ids used in the npz cache
# (ELEM_ORDER = C,N,O,S,P,F,Cl,Br,I,B,OTHER).
RADII = np.array([0.76, 0.71, 0.66, 1.05, 1.07, 0.57, 1.02, 1.20, 1.39, 0.84, 0.90])
TOL = 0.45


def infer_bonds(elems, coords):
    """elems (N,) int raw ids, coords (N,3) -> (N,N) bool adjacency."""
    n = len(elems)
    if n == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    diff = coords[:, None, :] - coords[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    cutoff = RADII[elems][:, None] + RADII[elems][None, :] + TOL
    bonds = (d > 0.5) & (d <= cutoff)
    np.fill_diagonal(bonds, False)
    return bonds.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pdbbind")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "complexes", "*.npz")))
    print(f"{len(files)} complexes")
    deg_all = []
    iso, heavy = 0, 0
    for i, f in enumerate(files):
        p = Path(f)
        with np.load(f) as d:
            elems = d["lig_elem"].copy()
            coords = d["lig_coord"].copy()
        bonds = infer_bonds(elems, coords)
        deg = bonds.sum(1)
        deg_all.append(deg)
        heavy += len(elems)
        iso += int((deg == 0).sum())
        # rewrite npz with the extra field
        with np.load(f) as d:
            kw = {k: d[k] for k in d.files}
        kw["lig_bonds"] = bonds
        np.savez(p, **kw)
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)

    deg = np.concatenate(deg_all)
    print(f"done. atoms={heavy} isolated(deg0)={iso} ({100*iso/heavy:.2f}%)")
    print("degree mean/median/max:", deg.mean().round(2), np.median(deg), deg.max())
    for d_ in range(0, 7):
        print(f"  deg=={d_}: {(deg==d_).mean()*100:.1f}%")


if __name__ == "__main__":
    main()

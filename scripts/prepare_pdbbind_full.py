#!/usr/bin/env python3
"""Prepare PDBBind refined complexes with FULL-ATOM pocket info.

Caches per complex (data/pdbbind_full/complexes/<pdbid>.npz):
  - lig_elem, lig_coord, lig_bonds  (heavy atoms + TRUE bonds from the SDF)
  - pock_elem, pock_aa, pock_coord  (pocket HEAVY ATOMS: element id, residue
    amino-acid id, coordinate) — replaces the C-alpha-only cache
  - pkd
Only the complexes present in the legacy data/pdbbind/meta.json (train/val/test
splits) are reprocessed, so downstream comparisons with the C-alpha runs use
the identical train/val/test partition.

Pocket atoms are all heavy atoms of the pocket PDB; complexes whose pocket
exceeds max_pock_atoms keep the atoms closest to the ligand.

Usage:
  python scripts/prepare_pdbbind_full.py --src data/pbpp_src/pbpp-2020 \
      --legacy-meta data/pdbbind/meta.json --out data/pdbbind_full
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {aa: i for i, aa in enumerate(AA_ORDER)}
AA3 = {"ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F", "GLY": "G",
       "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L", "MET": "M", "ASN": "N",
       "PRO": "P", "GLN": "Q", "ARG": "R", "SER": "S", "THR": "T", "VAL": "V",
       "TRP": "W", "TYR": "Y"}
ELEM_ORDER = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "OTHER"]
ELEM_TO_ID = {e: i for i, e in enumerate(ELEM_ORDER)}
HEAVY = set(ELEM_ORDER)


def parse_ligand_sdf(path):
    from rdkit import Chem
    suppl = Chem.SDMolSupplier(str(path), removeHs=True)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        return None
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    elems = np.zeros(n, dtype=np.int64)
    coords = np.zeros((n, 3), dtype=np.float32)
    for a in mol.GetAtoms():
        elems[a.GetIdx()] = ELEM_TO_ID.get(a.GetSymbol(), ELEM_TO_ID["OTHER"])
        p = conf.GetAtomPosition(a.GetIdx())
        coords[a.GetIdx()] = (p.x, p.y, p.z)
    bonds = np.zeros((n, n), dtype=np.uint8)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bonds[i, j] = bonds[j, i] = 1
    return elems, coords, bonds


def parse_pocket_atoms(path):
    """All HEAVY atoms of the pocket PDB -> elems, aa per atom, coords."""
    elems, aas, coords = [], [], []
    with open(path) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            elem = line[76:78].strip() or line[12:16].strip()
            if elem == "H" or elem not in HEAVY:
                continue
            aa3 = line[17:20].strip()
            aa = AA3.get(aa3)
            if aa is None:
                aa = "G"  # non-standard residue: treat atom as generic
            elems.append(ELEM_TO_ID.get(elem, ELEM_TO_ID["OTHER"]))
            aas.append(AA_TO_ID[aa])
            coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not elems:
        return None
    return (np.array(elems, dtype=np.int64), np.array(aas, dtype=np.int64),
            np.array(coords, dtype=np.float32))


def keep_closest(coords, lig_coord, max_atoms):
    """Return indices of pocket atoms nearest the ligand (order preserved)."""
    d = np.linalg.norm(coords[:, None, :] - lig_coord[None, :, :], axis=-1).min(-1)
    idx = np.argsort(d, kind="stable")[:max_atoms]
    return np.sort(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="extracted pbpp-2020 dir")
    ap.add_argument("--legacy-meta", default="data/pdbbind/meta.json",
                    help="split authority (train/val/test per pdbid)")
    ap.add_argument("--out", default="data/pdbbind_full")
    ap.add_argument("--max-lig", type=int, default=128)
    ap.add_argument("--max-pock-atoms", type=int, default=700)
    args = ap.parse_args()

    legacy = {m["pdbid"]: m for m in json.load(open(args.legacy_meta))
              if m["split"] in ("train", "val", "test")}
    print(f"{len(legacy)} complexes in legacy split authority")

    out = Path(args.out)
    (out / "complexes").mkdir(parents=True, exist_ok=True)
    ok = skipped = 0
    manifest = []
    for pdbid, lm in legacy.items():
        cdir = Path(args.src) / pdbid
        lig_sdf = cdir / f"{pdbid}_ligand.sdf"
        pock_pdb = cdir / f"{pdbid}_pocket.pdb"
        if not lig_sdf.exists() or not pock_pdb.exists():
            skipped += 1
            continue
        lig = parse_ligand_sdf(lig_sdf)
        pock = parse_pocket_atoms(pock_pdb)
        if lig is None or pock is None:
            skipped += 1
            continue
        lig_elem, lig_coord, lig_bonds = lig
        pock_elem, pock_aa, pock_coord = pock
        if len(lig_elem) == 0 or len(pock_elem) == 0:
            skipped += 1
            continue
        if len(lig_elem) > args.max_lig:
            skipped += 1
            continue
        if len(pock_elem) > args.max_pock_atoms:
            keep = keep_closest(pock_coord, lig_coord, args.max_pock_atoms)
            pock_elem, pock_aa, pock_coord = pock_elem[keep], pock_aa[keep], pock_coord[keep]
        np.savez(out / "complexes" / f"{pdbid}.npz",
                 lig_elem=lig_elem, lig_coord=lig_coord, lig_bonds=lig_bonds,
                 pock_elem=pock_elem, pock_aa=pock_aa, pock_coord=pock_coord,
                 pkd=np.float32(lm["pkd"]))
        manifest.append({"pdbid": pdbid, "pkd": lm["pkd"], "split": lm["split"],
                         "n_lig": len(lig_elem), "n_pock": len(pock_elem)})
        ok += 1
        if ok % 500 == 0:
            print(f"  {ok} ok, {skipped} skipped", flush=True)

    with open(out / "meta.json", "w") as f:
        json.dump(manifest, f)
    import statistics as st
    npk = [m["n_pock"] for m in manifest]
    nlig = [m["n_lig"] for m in manifest]
    print(f"Done: {ok} complexes cached, {skipped} skipped -> {out}")
    print(f"n_pock atoms: min={min(npk)} med={st.median(npk)} max={max(npk)}")
    print(f"n_lig atoms: min={min(nlig)} med={st.median(nlig)} max={max(nlig)}")


if __name__ == "__main__":
    main()

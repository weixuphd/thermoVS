#!/usr/bin/env python3
"""Prepare PDBBind refined-set complexes for ThermoInterface/ThermoPocket training.

Parses each complex (ligand SDF + pocket PDB) into compact cached tensors:
  - lig_elem:  (N_lig,) integer element-type ids
  - lig_coord: (N_lig, 3) ligand heavy-atom coords
  - pock_aa:   (N_pock,) amino-acid ids
  - pock_coord:(N_pock, 3) pocket C-alpha coords
  - pkd:       scalar binding affinity (pKd)
  - seq:       full protein sequence (for ThermoPocket)

Output: data/pdbbind/complexes/<pdbid>.npz + data/pdbbind/meta.json (pdbid->pkd/split/seq)
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {aa: i for i, aa in enumerate(AA_ORDER)}

ELEM_ORDER = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "OTHER"]
ELEM_TO_ID = {e: i for i, e in enumerate(ELEM_ORDER)}


def parse_ligand_sdf(path):
    from rdkit import Chem
    suppl = Chem.SDMolSupplier(str(path), removeHs=True)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        return None
    elems, coords = [], []
    conf = mol.GetConformer()
    for atom in mol.GetAtoms():
        elems.append(ELEM_TO_ID.get(atom.GetSymbol(), ELEM_TO_ID["OTHER"]))
        p = conf.GetAtomPosition(atom.GetIdx())
        coords.append([p.x, p.y, p.z])
    return np.array(elems, dtype=np.int64), np.array(coords, dtype=np.float32)


def parse_pocket_pdb(path):
    """Extract residue amino-acid types + C-alpha coordinates."""
    res_ca = {}
    with open(path) as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                res_id = int(line[22:26].strip())
                aa = line[17:20].strip()
                one = {"ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
                       "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
                       "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
                       "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y"}.get(aa)
                if one is None:
                    continue
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                res_ca[res_id] = (one, [x, y, z])
    if not res_ca:
        return None
    # order by residue id
    ids = sorted(res_ca.keys())
    aas = np.array([AA_TO_ID.get(res_ca[i][0], 0) for i in ids], dtype=np.int64)
    coords = np.array([res_ca[i][1] for i in ids], dtype=np.float32)
    return aas, coords


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdbbind-dir", required=True, help="pbpp/pbpp-2020 extracted dir")
    ap.add_argument("--csv", required=True, help="LP_PDBBind.csv")
    ap.add_argument("--out", default="data/pdbbind")
    ap.add_argument("--max-pock", type=int, default=512)
    ap.add_argument("--max-lig", type=int, default=128)
    args = ap.parse_args()

    # Load affinity + seq meta
    meta = {}
    with open(args.csv) as f:
        for row in csv.DictReader(f):
            pdbid = row[""].strip()
            try:
                pkd = float(row["value"])
            except (TypeError, ValueError):
                continue
            meta[pdbid] = {
                "pkd": pkd, "seq": row["seq"], "split": row["new_split"],
                "smiles": row["smiles"],
            }

    out = Path(args.out)
    (out / "complexes").mkdir(parents=True, exist_ok=True)
    idx = 0
    ok, skipped = 0, 0
    manifest = []
    for pdbid in sorted(meta.keys()):
        if pdbid not in meta:
            continue
        complex_dir = Path(args.pdbbind_dir) / pdbid
        lig_sdf = complex_dir / f"{pdbid}_ligand.sdf"
        pock_pdb = complex_dir / f"{pdbid}_pocket.pdb"
        if not lig_sdf.exists() or not pock_pdb.exists():
            skipped += 1
            continue
        lig = parse_ligand_sdf(lig_sdf)
        pock = parse_pocket_pdb(pock_pdb)
        if lig is None or pock is None:
            skipped += 1
            continue
        lig_elem, lig_coord = lig
        pock_aa, pock_coord = pock
        if len(lig_elem) == 0 or len(pock_aa) == 0:
            skipped += 1
            continue
        if len(lig_elem) > args.max_lig or len(pock_aa) > args.max_pock:
            skipped += 1
            continue
        np.savez(out / "complexes" / f"{pdbid}.npz",
                 lig_elem=lig_elem, lig_coord=lig_coord,
                 pock_aa=pock_aa, pock_coord=pock_coord,
                 pkd=np.float32(meta[pdbid]["pkd"]))
        manifest.append({
            "pdbid": pdbid, "pkd": meta[pdbid]["pkd"], "split": meta[pdbid]["split"],
            "seq": meta[pdbid]["seq"], "n_lig": len(lig_elem), "n_pock": len(pock_aa),
        })
        ok += 1
        if ok % 500 == 0:
            print(f"  {ok} processed, {skipped} skipped", flush=True)

    with open(out / "meta.json", "w") as f:
        json.dump(manifest, f)
    print(f"Done: {ok} complexes cached, {skipped} skipped -> {out}")


if __name__ == "__main__":
    main()
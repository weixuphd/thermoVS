"""Build M5 training data from PDBBind refined cache (real dG labels).

Strategy (documented, honest):
- dG comes from REAL PDBBind pKd: dG = -RT ln(10) * pKd (kcal/mol).
- dH/TdS have NO public bulk source; they are left NaN and the trainer
  learns them only through the physics identity dG = dH - TdS plus the
  dG anchor. This is weaker than full ITC supervision but strictly better
  than synthetic-only training.
- Ligand SMILES are recovered from the cached conformer via RDKit
  (coordinates -> mol -> SMILES). Complexes that fail are skipped.

Output: data/itc_pdbbind.tsv with columns smiles, dG, dH, TdS
(dH/TdS empty = unsupervised, physics-constrained only).

Usage:
    python scripts/prepare_pdbbind_itc.py --data-dir data/pdbbind_full \\
        --output data/itc_pdbbind.tsv
"""
import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RT_LN10 = 0.0019872036 * 298.15 * math.log(10)  # kcal/mol per pKd unit


def main():
    ap = argparse.ArgumentParser(description="PDBBind -> M5 dG-anchored training data.")
    ap.add_argument("--data-dir", default="data/pdbbind_full")
    ap.add_argument("--sdf-dir", default="data/pbpp_src/pbpp-2020",
                    help="pbpp-2020 source with <pdbid>_ligand.sdf for real SMILES")
    ap.add_argument("--output", default="data/itc_pdbbind.tsv")
    ap.add_argument("--max-n", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    from rdkit import Chem
    data_dir = Path(args.data_dir)
    sdf_dir = Path(args.sdf_dir)
    rows, skipped = [], 0
    files = sorted((data_dir / "complexes").glob("*.npz"))
    if args.max_n:
        files = files[:args.max_n]
    for p in files:
        try:
            d = np.load(p)
            pkd = float(d["pkd"])
            pdbid = p.stem
            smi = ""
            # Real SMILES from the source SDF (preferred: true chemistry)
            sdf = sdf_dir / pdbid / f"{pdbid}_ligand.sdf"
            if sdf.exists():
                try:
                    suppl = Chem.SDMolSupplier(str(sdf), removeHs=False)
                    m0 = next((m for m in suppl if m is not None), None)
                    if m0 is not None:
                        smi = Chem.MolToSmiles(Chem.RemoveHs(m0))
                except Exception:
                    pass
            if not smi:
                skipped += 1
                continue
            dg = -RT_LN10 * pkd
            rows.append((smi, round(dg, 3), "", ""))
        except Exception:
            skipped += 1
            continue
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("smiles\tdG\tdH\tTdS\n")
        for smi, dg, dh, tds in rows:
            f.write(f"{smi}\t{dg}\t{dh}\t{tds}\n")
    print(f"Wrote {len(rows)} dG-anchored entries ({skipped} skipped) -> {out}")
    print("NOTE: dH/TdS empty = physics-constrained only, NOT supervised.")


if __name__ == "__main__":
    main()

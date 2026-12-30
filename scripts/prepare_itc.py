"""Prepare an ITC protein-ligand thermodynamics dataset for ThermoVS validation.

Validates the ThermodynamicPredictionHeads claim (ΔG → ΔH − TΔS decomposition).

Input format: a CSV/TSV with columns (case-insensitive):
    smiles, dG, dH, TdS     (kcal/mol)   — preferred (already decomposed)
    OR
    smiles, Kd (or IC50/Ki, nM), dH     — ΔG computed from Kd = RT·ln(Kd)

Sources:
  * BindingDB ITC search → "Compile Data Set for Download or QSAR"
    (http://www.bindingdb.org/rwd/jsp/dbsearch/PrimarySearch_itc.jsp) — export
    includes ΔG, ΔH, −TΔS per entry.
  * SCORPIO (https://scorpio2.biophysics.ismb.lon.ac.uk) — ΔG/ΔH/ΔS from ITC
    (site currently returns 500 errors; bulk export not available).
  * PLBD (https://plbd.org) — intrinsic thermodynamic parameters incl. ITC.

Usage:
    python scripts/prepare_itc.py --input bindingdb_itc.csv --output data/itc.tsv
"""
import argparse
import csv
import math
import sys
from pathlib import Path


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def prepare(path: Path, out: Path, Kd_from="Kd"):
    rows, skipped = [], 0
    with open(path, newline="") as f:
        # Try CSV with header; else whitespace TSV
        first = f.readline().strip().lower()
        f.seek(0)
        has_header = "smile" in first or "smiles" in first
        reader = csv.DictReader(f) if has_header else None
        if reader is not None:
            entries = list(reader)
        else:
            entries = []
            f.seek(0)
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    entries.append({"smiles": parts[0], "Kd": parts[1]})

    for r in entries:
        smi = (r.get("smiles") or r.get("SMILES") or "").strip()
        if not smi:
            continue
        dG = _float(r.get("dG") or r.get("delta_G") or r.get("dG0"))
        dH = _float(r.get("dH") or r.get("delta_H") or r.get("dH0"))
        TdS = _float(r.get("TdS") or r.get("T_delta_S") or r.get("-TdS") or r.get("dS0"))
        if dG is None and dH is not None and TdS is not None:
            dG = dH - TdS
        if dG is None and Kd_from in r:
            kd = _float(r[Kd_from])
            if kd:
                # Column unit: nM by default; Ki_uM/IC50_uM columns are in uM.
                scale = 1e-6 if Kd_from.lower().endswith(("_um", "(um)", "[um]")) else 1e-9
                dG = 0.0019872036 * 298.15 * math.log(max(kd, 1e-12) * scale)
        if dG is None or dH is None or TdS is None:
            skipped += 1
            continue
        rows.append((smi, round(dG, 3), round(dH, 3), round(TdS, 3)))

    if not rows:
        sys.exit("No valid ITC entries found. Check input columns (smiles,dG,dH,TdS).")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("smiles\tdG\tdH\tTdS\n")
        for smi, g, h, s in rows:
            f.write(f"{smi}\t{g}\t{h}\t{s}\n")
    print(f"Prepared {len(rows)} ITC entries ({skipped} skipped) -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Prepare ITC thermodynamics dataset.")
    ap.add_argument("--input", required=True, help="Raw ITC CSV/TSV (BindingDB export).")
    ap.add_argument("--output", default="data/itc.tsv")
    ap.add_argument("--kd-col", default="Kd", help="Column name for Kd/IC50 (nM) if no dG.")
    args = ap.parse_args()
    prepare(Path(args.input), Path(args.output), args.kd_col)
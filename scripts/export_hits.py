"""Export screening hits to multiple formats (CSV, SDF, PDF report).

Reads the hits CSV produced by ``run_screening.py`` and converts it into
user-friendly output formats for downstream analysis or sharing.
"""
import argparse
import csv
import json
from pathlib import Path
from typing import List, Optional

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Draw
    _RDKIT_AVAILABLE = True
except ImportError:
    _RDKIT_AVAILABLE = False


def export_csv(hits: List[dict], output_path: Path) -> None:
    """Write hits to CSV (copy of the input with extra metadata)."""
    if not hits:
        print("  CSV  → SKIPPED (no hits to export)")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=hits[0].keys() if hits else [])
        writer.writeheader()
        for row in hits:
            writer.writerow(row)
    print(f"  CSV  → {output_path}")


def export_sdf(hits: List[dict], output_path: Path) -> None:
    """Write hits to SDF format using RDKit."""
    if not _RDKIT_AVAILABLE:
        print("  SDF  → SKIPPED (RDKit not installed — run: pip install rdkit)")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(output_path))
    for hit in hits:
        mol = Chem.MolFromSmiles(hit.get("smiles", ""))
        if mol is None:
            continue
        mol.SetProp("_Name", f"hit_{hit.get('rank', '?')}")
        mol.SetProp("rank", str(hit.get("rank", "")))
        mol.SetProp("dG", str(hit.get("dG", "")))
        mol.SetProp("dH", str(hit.get("dH", "")))
        mol.SetProp("TdS", str(hit.get("TdS", "")))
        mol.SetProp("selectivity", str(hit.get("selectivity", "")))
        mol.SetProp("confidence", str(hit.get("confidence", "")))
        writer.write(mol)
    writer.close()
    print(f"  SDF  → {output_path}")


def export_json(hits: List[dict], output_path: Path) -> None:
    """Write hits to JSON for programmatic consumption."""
    if not hits:
        print("  JSON → SKIPPED (no hits to export)")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fh:
        json.dump(hits, fh, indent=2)
    print(f"  JSON → {output_path}")


def export_report(hits: List[dict], output_path: Path) -> None:
    """Write a plain-text summary report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "ThermoVS Screening Report",
        "=" * 60,
        f"Total hits: {len(hits)}",
        "",
    ]
    if hits:
        lines.append("Top 5 hits:")
        lines.append("-" * 40)
        for h in hits[:5]:
            rank = int(h.get("rank", 0))
            dg = float(h.get("dG", 0))
            dh = float(h.get("dH", 0))
            tds = float(h.get("TdS", 0))
            smiles = h.get("smiles", "")
            lines.append(
                f"  Rank {rank:>4d}  dG={dg:>7.2f}  "
                f"dH={dh:>7.2f}  TdS={tds:>7.2f}  "
                f"{smiles}"
            )

        # Basic statistics
        dg_values = [float(h["dG"]) for h in hits if "dG" in h]
        if dg_values:
            lines.append("")
            lines.append("Binding free energy statistics:")
            lines.append(f"  Mean dG:  {sum(dg_values)/len(dg_values):.2f} kcal/mol")
            lines.append(f"  Min dG:   {min(dg_values):.2f} kcal/mol")
            lines.append(f"  Max dG:   {max(dg_values):.2f} kcal/mol")

    with open(output_path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"  Report → {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Export ThermoVS screening hits to various formats."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to hits CSV produced by run_screening.py.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["csv", "sdf", "json", "report"],
        help="Output formats to generate (default: csv sdf json report).",
    )
    parser.add_argument(
        "--output-dir",
        default="results/exports",
        help="Directory for exported files (default: results/exports).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Export only the top-N hits (default: all).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        return

    # Read hits
    hits: List[dict] = []
    with open(input_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            hits.append(row)

    if args.top is not None:
        hits = hits[: args.top]

    print(f"Loaded {len(hits)} hits from {input_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    exporters = {
        "csv": export_csv,
        "sdf": export_sdf,
        "json": export_json,
        "report": export_report,
        "pdf_report": export_report,
    }

    for fmt in args.formats:
        if fmt not in exporters:
            print(f"  WARNING: Unknown format '{fmt}' — skipping")
            continue
        ext = "csv" if fmt == "csv" else fmt
        out_path = output_dir / f"hits.{ext}" if fmt != "report" else output_dir / "report.txt"
        exporters[fmt](hits, out_path)

    print(f"\nExports complete → {output_dir.resolve()}")


if __name__ == "__main__":
    main()

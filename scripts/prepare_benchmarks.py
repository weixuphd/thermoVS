"""Download and prepare benchmark datasets for ThermoVS evaluation."""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, Optional

# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------

DATASETS: Dict[str, Dict[str, Optional[str]]] = {
    "lit_pcba": {
        "url": "https://drugdesign.unistra.fr/LIT-PCBA/Files/LIT-PCBA.tar.gz",
        "sha256": None,  # fill after first download for integrity checks
        "format": "tar.gz",
        "description": "15 targets with experimentally validated actives and property-matched decoys",
    },
    "dude": {
        "url": "https://dude.docking.org/DUD-E.tar.gz",
        "sha256": None,
        "format": "tar.gz",
        "description": "102 diverse targets with decoy sets",
    },
    "dekois": {
        "url": "https://github.com/dekois/dekois2/archive/refs/heads/master.zip",
        "sha256": None,
        "format": "zip",
        "description": "DEKOIS 2.0: 81 high-quality benchmark targets",
    },
    "muv": {
        "url": "https://github.com/rdk/muv/archive/refs/heads/master.zip",
        "sha256": None,
        "format": "zip",
        "description": "MUV: 17 maximum-unbiased-validation targets",
    },
    "fsmol": {
        "url": None,  # access via torchdrug / deepchem mirrors; see docstring below
        "sha256": None,
        "format": "zip",
        "description": "FS-MOL: 20 few-shot molecular property tasks (manual download, see README)",
    },
    "moleculeace": {
        "url": "https://github.com/MoleculeACE/MoleculeACE/archive/refs/heads/main.zip",
        "sha256": None,
        "format": "zip",
        "description": "MoleculeACE: 30 activity-cliff benchmarks",
    },
}


def download_file(url: str, dest: Path, chunk_size: int = 8192) -> None:
    """Download a file with progress reporting (uses requests if available)."""
    try:
        import requests

        print(f"  Downloading {url} …")
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        downloaded = 0
        with open(dest, "wb") as fh:
            for chunk in response.iter_content(chunk_size=chunk_size):
                fh.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded / total * 100
                    print(f"\r  {downloaded / 1e6:6.1f} MB / {total / 1e6:.1f} MB ({pct:.0f}%)", end="")
        print()
    except ImportError:
        # Fallback to urllib + curl
        print(f"  Attempting download via curl: {url}")
        subprocess.run(
            ["curl", "-L", "-o", str(dest), url],
            check=True,
        )


def verify_checksum(path: Path, expected: Optional[str]) -> bool:
    """Verify SHA-256 checksum of a file (skipped when *expected* is None)."""
    if expected is None:
        return True
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha.update(chunk)
    actual = sha.hexdigest()
    ok = actual == expected
    if not ok:
        print(f"  WARNING: checksum mismatch for {path.name}")
        print(f"    expected: {expected}")
        print(f"    actual:   {actual}")
    return ok


def extract_archive(path: Path, dest_dir: Path, fmt: str) -> None:
    """Extract a tar.gz or zip archive into *dest_dir*."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Extracting {path.name} → {dest_dir} …")
    if fmt in ("tar.gz", "tgz"):
        with tarfile.open(path, "r:gz") as tf:
            tf.extractall(dest_dir)
    elif fmt == "zip":
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {fmt}")


def prepare_dataset(name: str, cfg: dict, output_root: Path, force: bool = False) -> None:
    """Download (if needed) and extract a single benchmark dataset."""
    dataset_dir = output_root / name
    if dataset_dir.exists() and not force:
        print(f"  {name}: already exists at {dataset_dir} (use --force to re-download)")
        return

    archive_name = f"{name}.{cfg['format'].replace('.', '_')}"
    archive_path = output_root / "_downloads" / archive_name
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    if not archive_path.exists() or force:
        download_file(cfg["url"], archive_path)
        verify_checksum(archive_path, cfg.get("sha256"))

    # Remove previous extraction
    if dataset_dir.exists() and force:
        shutil.rmtree(dataset_dir)

    extract_archive(archive_path, dataset_dir, cfg["format"])


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare benchmark datasets for ThermoVS."
    )
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()) + ["all"],
        default="all",
        help="Which dataset(s) to prepare (default: all).",
    )
    parser.add_argument(
        "--output",
        default="data/benchmarks",
        help="Root directory for benchmark data (default: data/benchmarks).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if data already exists.",
    )
    args = parser.parse_args()

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    datasets_to_prepare = (
        {k: v for k, v in DATASETS.items() if v["url"] is not None}
        if args.dataset == "all"
        else {args.dataset: DATASETS[args.dataset]}
    )
    if args.dataset != "all" and DATASETS[args.dataset]["url"] is None:
        print(f"ERROR: '{args.dataset}' has no automatic download URL.",
              file=sys.stderr)
        print("  Download it manually from the source site and place it under",
              file=sys.stderr)
        print(f"  {output_root / args.dataset}/ (actives.smi + decoys.smi).",
              file=sys.stderr)
        raise SystemExit(1)

    print("ThermoVS Benchmark Preparation")
    print(f"  Output directory: {output_root.resolve()}")
    print(f"  Datasets: {', '.join(datasets_to_prepare)}")
    print()

    for name, cfg in datasets_to_prepare.items():
        print(f"[{name}] {cfg['description']}")
        try:
            prepare_dataset(name, cfg, output_root, force=args.force)
        except subprocess.CalledProcessError as exc:
            print(f"  ERROR: download failed — {exc}", file=sys.stderr)
        except Exception as exc:
            print(f"  ERROR: {exc}", file=sys.stderr)
        else:
            print(f"  → {output_root / name}")

    print("\nBenchmark data preparation complete.")
    print(f"  All datasets stored under: {output_root.resolve()}")


if __name__ == "__main__":
    main()

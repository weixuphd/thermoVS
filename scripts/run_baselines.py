"""Run baseline models for comparison with ThermoVS.

Two classes of baselines are handled, and they are reported differently:

1. **In-repo baselines** (always runnable — only need rdkit/sklearn/torch):
   - ``ecfp4_sim``  — max Tanimoto similarity to training actives (ECFP4)
   - ``ecfp4_lr``   — logistic regression on ECFP4 fingerprints
   - ``dmpnn``      — ThermoVS's own :class:`~thermovs.thermomol.dmpnn.DMPNNEncoder`
                      trained with a linear classification head (ChemProp-style
                      D-MPNN, but a *different, re-trained* network)

   These are actually fit on the training split and scored on a held-out test
   split, so the numbers this script writes are measurements. No baseline result file is shipped with this source release; run this
   script to generate measured JSON output before citing any baseline values.

2. **External baselines** (``chemprop``, ``graphdta``, ``equicpi``, ``unimol2``):
   third-party code that is *not* vendored here. They are reported with a
   status only (``not_installed`` / ``unavailable``) together with the install
   command. No number is ever emitted for a baseline this script did not run —
   in particular there is no table of "literature reference" metrics, because
   uncited values silently become fake results downstream.

Data contract
-------------
``--data`` points at either

* a directory of datasets, each sub-directory being one dataset, or
* a single dataset directory.

A dataset is either

* ``actives.smi`` + ``decoys.smi`` (one SMILES per line, first whitespace field), or
* ``actives/`` and ``decoys/`` sub-directories of ``*.smi`` files (one pair per
  target — treated as one pooled dataset here), or
* ``data.csv`` with ``smiles`` and ``label`` columns (``target`` optional; rows
  are pooled).

Examples
--------
    python scripts/run_baselines.py --data data/benchmarks
    python scripts/run_baselines.py --data data/benchmarks/dude --baseline ecfp4_lr,dmpnn
    python scripts/run_baselines.py --data data/benchmarks --list-baselines
"""

import argparse
import csv
import importlib.util
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

# ---------------------------------------------------------------------------
# Baseline registry
# ---------------------------------------------------------------------------

IN_REPO_BASELINES: Dict[str, str] = {
    "ecfp4_sim": "ECFP4 max-Tanimoto similarity to training actives",
    "ecfp4_lr": "Logistic regression on ECFP4 fingerprints",
    "dmpnn": "ThermoVS D-MPNN encoder + linear head (re-trained here)",
}

# ``module`` is the importable top-level package (or None when the project is a
# plain source checkout) and ``executables`` are the console scripts / entry
# points the package installs. Detection must never rely on the first token of
# ``command_template``: ``python``/``git`` are always on PATH, which used to make
# every external baseline look installed.
EXTERNAL_BASELINES: Dict[str, Dict[str, Any]] = {
    "chemprop": {
        "repo": "chemprop/chemprop",
        "description": "ChemProp 2.2.3 — D-MPNN molecular graph baseline",
        "install": "pip install 'chemprop>=2.2.3'",
        # chemprop >= 2 exposes a single ``chemprop`` console script with
        # sub-commands; the v1 ``chemprop_train`` entry point no longer exists.
        "command_template": (
            "chemprop train --data-path {data_path} --task-type classification "
            "--epochs 50 --output-dir chemprop_out"
        ),
        "module": "chemprop",
        "executables": ["chemprop"],
    },
    "graphdta": {
        "repo": "thinng/GraphDTA",
        "description": "GraphDTA — GNN-based drug-target affinity prediction",
        "install": "git clone https://github.com/thinng/GraphDTA.git && pip install -e GraphDTA",
        "command_template": "python GraphDTA/train.py --dataset {data_path} --epochs 100",
        "module": "GraphDTA",
        "executables": [],
    },
    "equicpi": {
        "repo": "dmis-lab/EquiCPI",
        "description": "EquiCPI — SE(3)-equivariant compound-protein interaction",
        "install": "git clone https://github.com/dmis-lab/EquiCPI.git && pip install -e EquiCPI",
        "command_template": "python EquiCPI/main.py --data {data_path}",
        "module": "EquiCPI",
        "executables": [],
    },
    "unimol2": {
        "repo": "dptech-corp/Uni-Mol",
        "description": "Uni-Mol2 — 3D molecular pretraining for property prediction",
        "install": "git clone https://github.com/dptech-corp/Uni-Mol.git && pip install -e Uni-Mol",
        "command_template": "python Uni-Mol/infer.py --data-path {data_path}",
        "module": "unimol",
        "executables": [],
    },
}

ALL_BASELINE_NAMES: List[str] = list(IN_REPO_BASELINES) + list(EXTERNAL_BASELINES)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _read_smiles(path: Path) -> List[str]:
    """Read one SMILES per line (first whitespace-separated field)."""
    smiles: List[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            smiles.append(line.split()[0])
    return smiles


def _read_csv_dataset(path: Path) -> Tuple[List[str], np.ndarray]:
    smiles: List[str] = []
    labels: List[float] = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty CSV")
        cols = {c.lower().strip(): c for c in reader.fieldnames}
        smi_col = cols.get("smiles") or cols.get("smile")
        lab_col = cols.get("label") or cols.get("y") or cols.get("active")
        if smi_col is None or lab_col is None:
            raise ValueError(
                f"{path}: CSV needs 'smiles' and 'label' columns, got {reader.fieldnames}"
            )
        for row in reader:
            smi = (row.get(smi_col) or "").strip()
            lab = (row.get(lab_col) or "").strip()
            if not smi or lab == "":
                continue
            try:
                label = float(lab)
            except ValueError:
                continue
            smiles.append(smi)
            labels.append(1.0 if label > 0 else 0.0)
    return smiles, np.asarray(labels, dtype=np.float64)


def load_dataset(path: Path) -> Optional[Tuple[List[str], np.ndarray]]:
    """Load a dataset directory into (smiles, labels).

    Returns ``None`` when *path* does not look like a dataset.
    """
    actives_smi = path / "actives.smi"
    decoys_smi = path / "decoys.smi"
    if actives_smi.exists() and decoys_smi.exists():
        act = _read_smiles(actives_smi)
        dec = _read_smiles(decoys_smi)
        smiles = act + dec
        labels = np.concatenate([np.ones(len(act)), np.zeros(len(dec))])
        return smiles, labels

    data_csv = path / "data.csv"
    if data_csv.exists():
        return _read_csv_dataset(data_csv)

    act_dir, dec_dir = path / "actives", path / "decoys"
    if act_dir.is_dir() and dec_dir.is_dir():
        act_files = sorted(act_dir.glob("*.smi"))
        dec_files = sorted(dec_dir.glob("*.smi"))
        smiles: List[str] = []
        labels: List[float] = []
        for af, df in zip(act_files, dec_files):
            a, d = _read_smiles(af), _read_smiles(df)
            smiles += a + d
            labels += [1.0] * len(a) + [0.0] * len(d)
        if smiles:
            return smiles, np.asarray(labels, dtype=np.float64)

    return None


def discover_datasets(data_root: Path) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """Resolve *data_root* into ``{dataset_name: (smiles, labels)}``."""
    if not data_root.exists():
        raise FileNotFoundError(f"data path not found: {data_root}")

    direct = load_dataset(data_root)
    if direct is not None:
        return {data_root.resolve().name: direct}

    found: Dict[str, Tuple[List[str], np.ndarray]] = {}
    for child in sorted(data_root.iterdir()):
        if not child.is_dir():
            continue
        loaded = load_dataset(child)
        if loaded is not None:
            found[child.name] = loaded
    if not found:
        raise FileNotFoundError(
            f"no datasets found under {data_root} — expected <dataset>/actives.smi + "
            "decoys.smi, <dataset>/data.csv, or the same layout directly in the path"
        )
    return found


# ---------------------------------------------------------------------------
# Split + metrics
# ---------------------------------------------------------------------------


def _stratified_split(
    labels: np.ndarray, test_frac: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified train/test index split (actives and decoys split separately)."""
    rng = np.random.default_rng(seed)
    tr_idx: List[int] = []
    te_idx: List[int] = []
    for cls in (1.0, 0.0):
        idx = np.flatnonzero(labels == cls)
        perm = rng.permutation(len(idx))
        n_test = max(1, int(round(len(idx) * test_frac))) if len(idx) > 1 else 0
        te_idx.extend(idx[perm[:n_test]].tolist())
        tr_idx.extend(idx[perm[n_test:]].tolist())
    return np.asarray(sorted(tr_idx)), np.asarray(sorted(te_idx))


def _metrics(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    from thermovs.pipeline.evaluator import compute_metrics

    return compute_metrics(y_true, y_score)


# ---------------------------------------------------------------------------
# Featurisation
# ---------------------------------------------------------------------------


def _valid_smiles(smiles: Sequence[str]) -> Tuple[List[Any], List[int]]:
    from rdkit import Chem

    mols: List[Any] = []
    keep: List[int] = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        mols.append(mol)
        keep.append(i)
    return mols, keep


def _ecfp4_matrix(
    mols: Sequence[Any], n_bits: int = 2048, radius: int = 2
) -> np.ndarray:
    from rdkit.Chem import AllChem

    X = np.zeros((len(mols), n_bits), dtype=np.float32)
    for i, mol in enumerate(mols):
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.int32)
        from rdkit.DataStructs import ConvertToNumpyArray

        ConvertToNumpyArray(fp, arr)
        X[i] = arr
    return X


def _tanimoto_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tanimoto similarity between every row of *a* and every row of *b*."""
    inter = a @ b.T
    a_sum = a.sum(axis=1)[:, None]
    b_sum = b.sum(axis=1)[None, :]
    union = a_sum + b_sum - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


# ---------------------------------------------------------------------------
# In-repo baselines
# ---------------------------------------------------------------------------


def run_ecfp4_sim(
    mols_tr: Sequence[Any],
    y_tr: np.ndarray,
    mols_te: Sequence[Any],
    seed: int = 42,
) -> np.ndarray:
    """Score test molecules by max Tanimoto similarity to training actives."""
    act_tr = [m for m, y in zip(mols_tr, y_tr) if y == 1.0]
    if not act_tr:
        raise ValueError("no active molecules in the training split")
    a = _ecfp4_matrix(act_tr)
    t = _ecfp4_matrix(mols_te)
    return _tanimoto_matrix(t, a).max(axis=1)


def run_ecfp4_lr(
    mols_tr: Sequence[Any],
    y_tr: np.ndarray,
    mols_te: Sequence[Any],
    seed: int = 42,
) -> np.ndarray:
    """Score test molecules with logistic regression on ECFP4 bits."""
    from sklearn.linear_model import LogisticRegression

    X_tr = _ecfp4_matrix(mols_tr)
    X_te = _ecfp4_matrix(mols_te)
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_te)[:, 1]


def _dmpnn_batch(mols: Sequence[Any], max_atoms: int = 120):
    """Pack RDKit mols into the D-MPNN's (atom, bond, edge, batch) tensors."""
    from thermovs.utils.chemistry import atom_features, bond_features

    atom_feats: List[np.ndarray] = []
    bond_feats: List[np.ndarray] = []
    src: List[int] = []
    dst: List[int] = []
    batch_idx: List[int] = []
    offset = 0
    for bi, mol in enumerate(mols):
        atom_feats.extend(atom_features(a) for a in mol.GetAtoms())
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bf = bond_features(bond)
            src.extend([offset + i, offset + j])
            dst.extend([offset + j, offset + i])
            bond_feats.extend([bf, bf])
        batch_idx.extend([bi] * mol.GetNumAtoms())
        offset += mol.GetNumAtoms()

    import torch

    n_atoms = len(atom_feats)
    atom_t = torch.tensor(np.asarray(atom_feats, dtype=np.float32))
    if bond_feats:
        bond_t = torch.tensor(np.asarray(bond_feats, dtype=np.float32))
        edge_t = torch.tensor([src, dst], dtype=torch.long)
    else:  # molecules without bonds (e.g. single atoms)
        bond_t = torch.zeros(0, 13, dtype=torch.float32)
        edge_t = torch.zeros(2, 0, dtype=torch.long)
    batch_t = torch.tensor(batch_idx, dtype=torch.long)
    if n_atoms == 0:
        raise ValueError("empty molecule batch")
    return atom_t, bond_t, edge_t, batch_t


def run_dmpnn(
    mols_tr: Sequence[Any],
    y_tr: np.ndarray,
    mols_te: Sequence[Any],
    seed: int = 42,
    epochs: int = 40,
    hidden: int = 128,
    depth: int = 3,
    lr: float = 1e-3,
    batch_size: int = 64,
    device: str = "cpu",
) -> np.ndarray:
    """Train a ChemProp-style D-MPNN classifier from scratch and score the test set.

    Uses ThermoVS's own :class:`~thermovs.thermomol.dmpnn.DMPNNEncoder`, so this is
    a *D-MPNN architecture* baseline, not the released ChemProp package.
    """
    import torch
    import torch.nn as nn

    from thermovs.thermomol.dmpnn import DMPNNEncoder

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    class _Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = DMPNNEncoder(
                hidden_size=hidden,
                depth=depth,
                dropout=0.1,
                atom_feat_dim=55,
                bond_feat_dim=13,
            )
            self.head = nn.Linear(hidden, 1)

        def forward(self, atom, bond, edge, batch):
            _, h_mol = self.encoder(atom, bond, edge, batch)
            return self.head(h_mol).squeeze(-1)

    net = _Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    order = np.random.permutation(len(mols_tr))
    y_t = torch.tensor(y_tr, dtype=torch.float32, device=dev)

    net.train()
    for epoch in range(epochs):
        perm = np.random.permutation(len(order))
        order = order[perm]
        total = 0.0
        for start in range(0, len(order), batch_size):
            sel = sorted(order[start : start + batch_size].tolist())
            atoms, bonds, edges, batch = _dmpnn_batch([mols_tr[i] for i in sel])
            atoms, bonds, edges, batch = (
                atoms.to(dev),
                bonds.to(dev),
                edges.to(dev),
                batch.to(dev),
            )
            logits = net(atoms, bonds, edges, batch)
            loss = loss_fn(logits, y_t[torch.tensor(sel, device=dev)])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(sel)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"      dmpnn epoch {epoch + 1}/{epochs} loss={total / len(order):.4f}",
                flush=True,
            )

    net.eval()
    scores = np.zeros(len(mols_te), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(mols_te), batch_size):
            sel = list(range(start, min(start + batch_size, len(mols_te))))
            atoms, bonds, edges, batch = _dmpnn_batch([mols_te[i] for i in sel])
            logits = net(atoms.to(dev), bonds.to(dev), edges.to(dev), batch.to(dev))
            scores[sel] = torch.sigmoid(logits).cpu().numpy()
    return scores


def run_in_repo_baseline(
    name: str,
    mols_tr: Sequence[Any],
    y_tr: np.ndarray,
    mols_te: Sequence[Any],
    seed: int,
    device: str,
    epochs: int,
) -> np.ndarray:
    if name == "ecfp4_sim":
        return run_ecfp4_sim(mols_tr, y_tr, mols_te, seed=seed)
    if name == "ecfp4_lr":
        return run_ecfp4_lr(mols_tr, y_tr, mols_te, seed=seed)
    if name == "dmpnn":
        return run_dmpnn(
            mols_tr, y_tr, mols_te, seed=seed, epochs=epochs, device=device
        )
    raise ValueError(f"unknown in-repo baseline: {name}")


# ---------------------------------------------------------------------------
# External baselines
# ---------------------------------------------------------------------------


def _can_import(module_name: Optional[str]) -> bool:
    """True when ``module_name`` is importable, without executing it."""
    if not module_name:
        return False
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _has_executable(name: str) -> bool:
    """True when ``name`` is a real console script on PATH."""
    return bool(name) and shutil.which(name) is not None


def check_external_baseline(name: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Report availability of an external baseline without inventing numbers.

    Availability is keyed on the package itself (importable module or one of its
    console scripts), never on the interpreter/`git` prefix of the command
    template — those always exist and would mark everything as installed.
    """
    module = cfg.get("module")
    executables = list(cfg.get("executables") or [])
    via_module = _can_import(module)
    found_script = next((e for e in executables if _has_executable(e)), None)
    available = via_module or found_script is not None
    if available:
        detected = (
            f"module {module!r} importable"
            if via_module
            else f"console script {found_script!r} on PATH"
        )
        reason = (
            f"external baseline detected ({detected}) but this runner does not "
            "wrap its training loop — run it yourself and compare with its own output"
        )
    else:
        target = module or (executables[0] if executables else name)
        reason = f"not installed in this environment ({target!r} not found)"
    return {
        "name": name,
        "description": cfg["description"],
        "repo": cfg["repo"],
        "kind": "external",
        "status": "available" if available else "not_installed",
        "metrics": {},
        "install": cfg["install"],
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_all(args: argparse.Namespace) -> Dict[str, Any]:
    data_root = Path(args.data)
    datasets = discover_datasets(data_root)
    if args.dataset:
        if args.dataset not in datasets:
            raise KeyError(
                f"dataset {args.dataset!r} not found — available: {sorted(datasets)}"
            )
        datasets = {args.dataset: datasets[args.dataset]}

    requested: List[str]
    if args.baseline == "all":
        requested = list(IN_REPO_BASELINES) + list(EXTERNAL_BASELINES)
    else:
        requested = [b.strip() for b in args.baseline.split(",") if b.strip()]
        unknown = [b for b in requested if b not in ALL_BASELINE_NAMES]
        if unknown:
            raise ValueError(
                f"unknown baseline(s): {unknown}; choose from {ALL_BASELINE_NAMES}"
            )

    print("ThermoVS Baseline Comparison")
    print(f"  Data path:    {data_root.resolve()}")
    print(f"  Datasets:     {', '.join(datasets)}")
    print(f"  Baselines:    {', '.join(requested)}")
    print(
        f"  Split:        stratified {1 - args.test_frac:.0%}/{args.test_frac:.0%} train/test"
    )
    print(f"  Seed:         {args.seed}")
    print()

    results: Dict[str, Any] = {}

    for name in requested:
        if name in EXTERNAL_BASELINES:
            res = check_external_baseline(name, EXTERNAL_BASELINES[name])
            results[name] = res
            print(f"[{name}] {res['description']}")
            print(f"  Status: {res['status']} ({res['reason']})")
            print()
            continue

        print(f"[{name}] {IN_REPO_BASELINES[name]}")
        entry: Dict[str, Any] = {
            "name": name,
            "description": IN_REPO_BASELINES[name],
            "kind": "in_repo",
            "status": "completed",
            "metrics": {},
            "per_dataset": {},
        }

        for ds_name, (smiles, labels) in datasets.items():
            t0 = time.time()
            mols, keep = _valid_smiles(smiles)
            y = labels[keep]
            if len(np.unique(y)) < 2 or len(y) < 8:
                entry["per_dataset"][ds_name] = {
                    "status": "skipped",
                    "reason": f"need both classes and >=8 valid molecules (n={len(y)})",
                }
                print(f"  {ds_name}: skipped (insufficient data, n={len(y)})")
                continue

            tr_idx, te_idx = _stratified_split(y, args.test_frac, args.seed)
            if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[te_idx])) < 2:
                entry["per_dataset"][ds_name] = {
                    "status": "skipped",
                    "reason": "split lost a class",
                }
                print(f"  {ds_name}: skipped (split lost a class)")
                continue

            mols_tr = [mols[i] for i in tr_idx]
            mols_te = [mols[i] for i in te_idx]
            try:
                scores = run_in_repo_baseline(
                    name,
                    mols_tr,
                    y[tr_idx],
                    mols_te,
                    args.seed,
                    args.device,
                    args.epochs,
                )
            except Exception as exc:  # noqa: BLE001 — report, never fabricate
                entry["per_dataset"][ds_name] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"  {ds_name}: FAILED — {type(exc).__name__}: {exc}")
                continue

            m = _metrics(y[te_idx], scores)
            entry["per_dataset"][ds_name] = {
                "status": "completed",
                "n_train": int(len(tr_idx)),
                "n_test": int(len(te_idx)),
                "n_actives_test": int(y[te_idx].sum()),
                "metrics": m,
                "elapsed_sec": round(time.time() - t0, 1),
            }
            print(
                f"  {ds_name}: AUROC={m['AUROC']:.3f}  EF_1%={m['EF_1%']:.2f}  "
                f"BEDROC={m['BEDROC']:.3f}  (n_test={len(te_idx)})"
            )

        completed = [
            v["metrics"]
            for v in entry["per_dataset"].values()
            if v.get("status") == "completed"
        ]
        if completed:
            entry["metrics"] = {
                key: float(np.mean([m[key] for m in completed]))
                for key in ("AUROC", "EF_1%", "BEDROC")
            }
            entry["n_datasets"] = len(completed)
        else:
            entry["status"] = "failed" if entry["per_dataset"] else "skipped"
        results[name] = entry
        print()

    return results


def _summary_table(results: Dict[str, Any]) -> None:
    print(
        f"{'Baseline':<14} {'Kind':<10} {'Status':<12} {'AUROC':>7} {'EF_1%':>8} {'BEDROC':>7}"
    )
    print("-" * 62)
    for name, res in results.items():
        m = res.get("metrics") or {}
        measured = res.get("kind") == "in_repo" and bool(m)
        auroc = f"{m['AUROC']:.3f}" if measured else "n/a"
        ef1 = f"{m['EF_1%']:.2f}" if measured else "n/a"
        bedroc = f"{m['BEDROC']:.3f}" if measured else "n/a"
        print(
            f"{name:<14} {res.get('kind', '?'):<10} {res['status']:<12} "
            f"{auroc:>7} {ef1:>8} {bedroc:>7}"
        )
    if any(r.get("kind") == "in_repo" and r.get("metrics") for r in results.values()):
        print(
            "\nScores are measured on the held-out test split of the data you passed."
        )
    print("External baselines are listed for completeness; no metric is reported")
    print("for a model this script did not train and evaluate itself.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="ThermoVS Baseline Comparison — measured baselines on benchmark data."
    )
    parser.add_argument(
        "--baseline",
        default="all",
        help=(
            "Comma-separated baselines or 'all'. In-repo: "
            f"{', '.join(IN_REPO_BASELINES)}. External: {', '.join(EXTERNAL_BASELINES)}. "
            "(default: all)"
        ),
    )
    parser.add_argument(
        "--data",
        required=False,
        help="Benchmark data root (dir of datasets, or one dataset dir).",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Restrict to a single dataset name found under --data.",
    )
    parser.add_argument(
        "--output",
        default="results/baselines/",
        help="Directory for baseline results (default: results/baselines/).",
    )
    parser.add_argument(
        "--device", default="cpu", help="Torch device for dmpnn (default: cpu)."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)."
    )
    parser.add_argument(
        "--test-frac",
        type=float,
        default=0.5,
        help="Held-out test fraction (default: 0.5).",
    )
    parser.add_argument(
        "--epochs", type=int, default=40, help="dmpnn training epochs (default: 40)."
    )
    parser.add_argument(
        "--list-baselines",
        action="store_true",
        help="List available baselines and exit.",
    )
    args = parser.parse_args(argv)

    if args.list_baselines:
        print("In-repo (measured here):")
        for name, desc in IN_REPO_BASELINES.items():
            print(f"  {name:<12} {desc}")
        print("External (reported as status only):")
        for name, cfg in EXTERNAL_BASELINES.items():
            print(f"  {name:<12} {cfg['description']}  [install: {cfg['install']}]")
        return 0

    if not args.data:
        parser.error("--data is required (unless --list-baselines is given)")
    if not 0.0 < args.test_frac < 1.0:
        parser.error("--test-frac must be in (0, 1)")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        results = run_all(args)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = {
        "run_at": datetime.now().isoformat(),
        "data_path": str(Path(args.data).resolve()),
        "seed": args.seed,
        "test_frac": args.test_frac,
        "results": results,
    }
    results_path = output_dir / "baseline_results.json"
    with open(results_path, "w") as fh:
        json.dump(payload, fh, indent=2)

    print(f"Baseline results saved to {results_path.resolve()}\n")
    _summary_table(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

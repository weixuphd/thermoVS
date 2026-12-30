"""Ligand-only (ChemProp-style) affinity baseline on the PDBBind split.

Uses the same pretrained ThermoMol D-MPNN and the same official test split as
ThermoInterface, but sees only the ligand graph (no pocket). This quantifies
what pocket context adds: ThermoVS M3 vs a ligand-only message-passing model.

Graphs are reconstructed from the cached ``npz`` files (element ids + bond
adjacency); bond orders/aromaticity are not stored, so this baseline is
deliberately conservative relative to ChemProp.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate import load_model  # noqa: E402

ELEM_ORDER = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "OTHER"]


def _one_hot(idx: int, n: int) -> list[float]:
    v = [0.0] * n
    if 0 <= idx < n:
        v[idx] = 1.0
    return v


def ligand_graph(npz_path: Path):
    d = np.load(npz_path, allow_pickle=True)
    elem = d["lig_elem"].astype(np.int64)
    bonds = d["lig_bonds"].astype(np.int64)
    n = len(elem)
    deg = bonds.sum(axis=1)
    feats = []
    for i in range(n):
        f = _one_hot(int(elem[i]), 11) + _one_hot(min(int(deg[i]), 6), 7)
        f += [0.0] * (55 - len(f))
        feats.append(f)
    atom_features = torch.tensor(feats, dtype=torch.float32)
    atom_types = torch.tensor([int(x) for x in elem], dtype=torch.long)

    src, dst = np.nonzero(np.triu(bonds, 1))
    edge_index = torch.tensor(
        np.concatenate([np.stack([src, dst]), np.stack([dst, src])], axis=1),
        dtype=torch.long,
    )
    # bond_feat_dim=13, single bond one-hot in slot 0
    edge_attr = torch.zeros((edge_index.shape[1], 13), dtype=torch.float32)
    edge_attr[:, 0] = 1.0
    return atom_features, atom_types, edge_index, edge_attr


@torch.no_grad()
def encode(model, complexes, device, batch_size=64):
    """Return (N, d) 2D embeddings for a list of (pdbid, npz_path)."""
    out = []
    for start in range(0, len(complexes), batch_size):
        chunk = complexes[start : start + batch_size]
        a_list, t_list, e_list, ea_list = [], [], [], []
        offset = 0
        batch_idx = []
        for bi, (_, path) in enumerate(chunk):
            af, at, ei, ea = ligand_graph(path)
            a_list.append(af)
            t_list.append(at)
            if ei.numel():
                e_list.append(ei + offset)
                ea_list.append(ea)
            batch_idx.append(torch.full((af.shape[0],), bi, dtype=torch.long))
            offset += af.shape[0]
        af = torch.cat(a_list).to(device)
        ei = (
            torch.cat(e_list, dim=1).to(device)
            if e_list
            else torch.zeros(2, 0, dtype=torch.long, device=device)
        )
        ea = (
            torch.cat(ea_list, dim=0).to(device)
            if ea_list
            else torch.zeros(0, 13, dtype=torch.float32, device=device)
        )
        bidx = torch.cat(batch_idx).to(device)
        _, h_mol = model.dmpnn(af, ea, ei, bidx)
        h_mol = model.dmpnn_ffn(h_mol)
        out.append(h_mol.cpu())
    return torch.cat(out, dim=0)


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pdbbind_full")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", required=True)
    ap.add_argument("--folds", default="results/interface_cv/folds.json")
    args = ap.parse_args()

    root = Path(args.data)
    meta = json.loads((root / "meta.json").read_text())
    records = [m for m in meta if m["split"] in ("train", "val", "test")]
    complexes = [(m["pdbid"], root / "complexes" / f"{m['pdbid']}.npz") for m in records]
    complexes = [(p, f) for p, f in complexes if f.exists()]
    keep = {p for p, _ in complexes}
    records = [m for m in records if m["pdbid"] in keep]

    model = load_model(args.checkpoint, args.device)
    model.eval()
    embs = encode(model, complexes, args.device)
    X = F.normalize(embs, dim=-1).numpy().astype(np.float32)
    y = np.array([m["pkd"] for m in records], dtype=np.float32)
    split = np.array([m["split"] for m in records])

    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    tr = split == "train"
    va = split == "val"
    te = split == "test"
    # Match the M3 refit protocol: train on train+val, evaluate official test.
    fit = tr | va
    sc = StandardScaler().fit(X[fit])
    reg = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(sc.transform(X[fit]), y[fit])
    pred = reg.predict(sc.transform(X[te]))
    r = pearson(torch.tensor(pred), torch.tensor(y[te]))
    rmse = float(np.sqrt(np.mean((pred - y[te]) ** 2)))

    # Same 5-fold protocol as the ThermoInterface CV: folds are defined over
    # train+val, and the official test split is scored for every fold.
    cv = []
    per_fold = {}
    folds_path = Path(args.folds)
    if folds_path.exists():
        fold_map = json.loads(folds_path.read_text())
        fold_ids = np.array([fold_map.get(m["pdbid"], -1) for m in records])
        for f in range(5):
            tr_f = fit & (fold_ids != f) & (fold_ids >= 0)
            if tr_f.sum() < 50:
                continue
            sc_f = StandardScaler().fit(X[tr_f])
            reg_f = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(
                sc_f.transform(X[tr_f]), y[tr_f]
            )
            pred_f = reg_f.predict(sc_f.transform(X[te]))
            r_f = pearson(torch.tensor(pred_f), torch.tensor(y[te]))
            cv.append(r_f)
            per_fold[str(f)] = r_f
        if cv:
            print(f"ligand-only 5-fold official-test Pearson: "
                  f"{np.mean(cv):.4f} +/- {np.std(cv, ddof=1):.4f}")

    payload = {
        "measured": True,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": (
            "Measured by scripts/ligand_only_affinity.py: frozen ThermoMol "
            "D-MPNN embeddings of ligand graphs only (no pocket), RidgeCV fit "
            "on train+val, official PDBBind test split."
        ),
        "checkpoint": args.checkpoint,
        "data": str(root),
        "n_train": int(fit.sum()),
        "n_test": int(te.sum()),
        "test_pearson": r,
        "test_rmse": rmse,
        "ridge_alpha": float(reg.alpha_),
        "cv5_official_test_pearson_mean": float(np.mean(cv)) if cv else None,
        "cv5_official_test_pearson_sd": float(np.std(cv, ddof=1)) if cv else None,
        "cv5_per_fold": per_fold,
        "predictions": [
            {"pdbid": records[i]["pdbid"], "pkd": float(y[i]), "pred": float(p)}
            for i, p in zip(np.where(te)[0], pred)
        ],
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print(f"ligand-only D-MPNN (no pocket): test Pearson={r:.4f} RMSE={rmse:.4f} "
          f"(n_train={fit.sum()}, n_test={te.sum()}, alpha={reg.alpha_:.3g})")
    print(f"Saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

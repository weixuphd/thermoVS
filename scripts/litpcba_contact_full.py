"""Full-split LIT-PCBA pocket re-ranking with contact features.

For each target:
  - ETKDG conformers for every train/test molecule, rigidly aligned to the
    crystal ligand (PCA-axis placement)
  - engineered pocket–ligand contact features
  - target-specific RandomForest and end-to-end MLP
  - ECFP4-LR baseline, per-target fusion, global-alpha fusion, global stacker

Features are cached under --cache-dir so reruns are cheap.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.distance import cdist
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.dude_contact_probe import contact_features  # noqa: E402
from scripts.dude_pocket_rerank import (  # noqa: E402
    align_to_template, auroc, ligand_conformer, parse_mol2_heavy, zscore,
)
from scripts.evaluate import _ecfp4, _fps_to_numpy, _lr_cv_predict  # noqa: E402
from scripts.prepare_pdbbind_full import keep_closest, parse_pocket_atoms  # noqa: E402

ALPHAS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
_G = {}


def read_split(path: Path):
    smiles, y = [], []
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        si, ti = header.index("smiles"), header.index("target")
        for row in r:
            if len(row) > max(si, ti):
                smiles.append(row[si])
                y.append(int(float(row[ti])))
    return smiles, np.array(y)


def _init_worker(pock_elem, pock_aa, pock_coord, template):
    _G["pe"] = pock_elem
    _G["pa"] = pock_aa
    _G["pc"] = pock_coord
    _G["tpl"] = template


def _worker(item):
    i, smi = item
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumHeavyAtoms() > 60:
        return None
    seed = 42 + (int(hashlib.md5(smi.encode()).hexdigest()[:6], 16) % 100000)
    conf = ligand_conformer(smi, seed=seed)
    if conf is None:
        return None
    elems, coords, _ = conf
    coords = align_to_template(coords, _G["tpl"])
    return contact_features(elems, coords, _G["pe"], _G["pa"], _G["pc"])


def load_or_build(target, split_dir, receptor_dir, cache_dir, workers):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{target}_contact_full.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["X"], list(d["smiles"]), d["y"], d["split"]
    s_tr, y_tr = read_split(Path(split_dir) / f"{target}_train.csv")
    s_te, y_te = read_split(Path(split_dir) / f"{target}_test.csv")
    smiles = s_tr + s_te
    y = np.concatenate([y_tr, y_te])
    split = np.array([0] * len(s_tr) + [1] * len(s_te))
    rec = Path(receptor_dir) / target / "receptor.pdb"
    xtal = Path(receptor_dir) / target / "crystal_ligand.mol2"
    pock = parse_pocket_atoms(rec)
    lig_xtal = parse_mol2_heavy(xtal)
    if pock is None or lig_xtal is None:
        return None
    keep = keep_closest(pock[2], lig_xtal[1], 700)
    pocket = (pock[0][keep], pock[1][keep], pock[2][keep])
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker,
                  initargs=(pocket[0], pocket[1], pocket[2], lig_xtal[1])) as pool:
        feats = pool.map(_worker, list(enumerate(smiles)), chunksize=32)
    X, smi_v, y_v, sp_v = [], [], [], []
    for i, f in enumerate(feats):
        if f is not None:
            X.append(f); smi_v.append(smiles[i]); y_v.append(y[i]); sp_v.append(split[i])
    X = np.stack(X)
    y_v = np.array(y_v); sp_v = np.array(sp_v)
    np.savez_compressed(cache, X=X, smiles=np.array(smi_v, dtype=object),
                        y=y_v, split=sp_v)
    return X, smi_v, y_v, sp_v


def mlp_predict(Xtr, ytr, Xte, seed=0, epochs=40, hidden=128, dropout=0.3):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    model = nn.Sequential(
        nn.Linear(Xtr.shape[1], hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, 256):
            b = perm[s : s + 256]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]).squeeze(-1), yt[b])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(Xte, dtype=torch.float32))).squeeze(-1).numpy()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/benchmarks/lit_pcba")
    ap.add_argument("--split-dir", default="results/litpcba_splits")
    ap.add_argument("--receptor-dir", default="data/lit_pcba_structures_pdb")
    ap.add_argument("--cache-dir", default="results/litpcba_contact_cache")
    ap.add_argument("--targets", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    targets = (
        [t.strip() for t in args.targets.split(",") if t.strip()]
        if args.targets
        else sorted(p.name[: -len("_train.csv")] for p in Path(args.split_dir).glob("*_train.csv"))
    )
    rows, records = [], []
    for target in targets:
        out = load_or_build(target, args.split_dir, args.receptor_dir, args.cache_dir, args.workers)
        if out is None:
            continue
        X, smiles, y, sp = out
        if len(np.unique(y[sp == 0])) < 2 or len(np.unique(y[sp == 1])) < 2:
            continue
        fps, valid = _ecfp4(smiles)
        if len(valid) != len(smiles):
            X = X[valid]; smiles = [smiles[i] for i in valid]; y = y[valid]; sp = sp[valid]
        x_ecfp = _fps_to_numpy(fps)
        tr, te = np.where(sp == 0)[0], np.where(sp == 1)[0]

        # ECFP4-LR
        clf = LogisticRegression(max_iter=300, C=1.0, class_weight="balanced",
                                 solver="liblinear").fit(x_ecfp[tr], y[tr])
        ecfp_te = clf.predict_proba(x_ecfp[te])[:, 1]
        ecfp_cv = _lr_cv_predict(x_ecfp[tr], y[tr], folds=5, seed=42)

        # RandomForest OOF + test
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        rf_cv = np.zeros(len(tr))
        for a, b in skf.split(X[tr], y[tr]):
            m = RandomForestClassifier(n_estimators=200, max_depth=4, random_state=42,
                                       class_weight="balanced", n_jobs=1).fit(X[tr][a], y[tr][a])
            rf_cv[b] = m.predict_proba(X[tr][b])[:, 1]
        rf = RandomForestClassifier(n_estimators=300, max_depth=4, random_state=42,
                                    class_weight="balanced", n_jobs=1).fit(X[tr], y[tr])
        rf_te = rf.predict_proba(X[te])[:, 1]

        # End-to-end MLP: 3-fold OOF + full-train test
        kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        mlp_cv = np.zeros(len(tr))
        for a, b in kf.split(X[tr], y[tr]):
            mlp_cv[b] = mlp_predict(X[tr][a], y[tr][a], X[tr][b], seed=42)
        mlp_te = mlp_predict(X[tr], y[tr], X[te], seed=42)

        _, mu_e, sd_e = zscore(ecfp_cv)
        _, mu_r, sd_r = zscore(rf_cv)
        _, mu_m, sd_m = zscore(mlp_cv)
        ecfp_cv_z = (ecfp_cv - mu_e) / (sd_e + 1e-8)
        rf_cv_z = (rf_cv - mu_r) / (sd_r + 1e-8)
        mlp_cv_z = (mlp_cv - mu_m) / (sd_m + 1e-8)
        ecfp_te_z = (ecfp_te - mu_e) / (sd_e + 1e-8)
        rf_te_z = (rf_te - mu_r) / (sd_r + 1e-8)
        mlp_te_z = (mlp_te - mu_m) / (sd_m + 1e-8)

        # per-target alpha (for reference)
        best = (-1.0, 0.0)
        for alpha in ALPHAS:
            a = auroc(y[tr], ecfp_cv_z + alpha * rf_cv_z)
            if a > best[0]:
                best = (a, alpha)
        per_te = auroc(y[te], ecfp_te_z + best[1] * rf_te_z)

        row = {
            "target": target, "n_train": int(len(tr)), "n_test": int(len(te)),
            "ecfp4_lr": auroc(y[te], ecfp_te),
            "contact_rf": auroc(y[te], rf_te),
            "contact_mlp": auroc(y[te], mlp_te),
            "per_target_alpha": per_te,
            "best_alpha": best[1],
        }
        rows.append(row)
        records.append({
            "target": target, "y_tr": y[tr], "y_te": y[te],
            "ecfp_cv_z": ecfp_cv_z, "rf_cv_z": rf_cv_z, "mlp_cv_z": mlp_cv_z,
            "ecfp_te_z": ecfp_te_z, "rf_te_z": rf_te_z, "mlp_te_z": mlp_te_z,
        })
        print(f"[{len(rows)}] {target}: ECFP4={row['ecfp4_lr']:.3f} "
              f"RF={row['contact_rf']:.3f} MLP={row['contact_mlp']:.3f} "
              f"per-alpha={per_te:.3f}", flush=True)

    if not rows:
        raise SystemExit("no targets")
    means = {k: float(np.mean([r[k] for r in rows]))
             for k in ("ecfp4_lr", "contact_rf", "contact_mlp", "per_target_alpha")}

    # Global alpha for ECFP4 + RF
    best_g = (0.0, -1.0)
    for alpha in ALPHAS:
        m = float(np.mean([auroc(r["y_tr"], r["ecfp_cv_z"] + alpha * r["rf_cv_z"]) for r in records]))
        if m > best_g[1]:
            best_g = (alpha, m)
    means["global_alpha_fusion"] = float(np.mean([
        auroc(r["y_te"], r["ecfp_te_z"] + best_g[0] * r["rf_te_z"]) for r in records
    ]))
    # Global stackers: 2-way (ECFP4+RF) and 3-way (+MLP)
    def stack(keys):
        Xtr = np.vstack([np.stack([r[f"{k}_cv_z"] for k in keys], axis=1) for r in records])
        ytr = np.concatenate([r["y_tr"] for r in records])
        stk = LogisticRegression(max_iter=500, C=1.0, class_weight="balanced",
                                 solver="liblinear").fit(Xtr, ytr)
        return float(np.mean([
            auroc(r["y_te"], stk.predict_proba(np.stack([r[f"{k}_te_z"] for k in keys], axis=1))[:, 1])
            for r in records
        ]))
    means["global_stack2"] = stack(("ecfp", "rf"))
    means["global_stack3"] = stack(("ecfp", "rf", "mlp"))
    payload = {
        "measured": True, "run_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": "Measured by scripts/litpcba_contact_full.py on the full LIT-PCBA train/test splits; ETKDG PCA-aligned poses; contact features; RF + end-to-end MLP; global alpha/stacker.",
        "n_targets": len(rows), "means": means, "global_alpha": best_g[0], "per_target": rows,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print("\nMean AUROC (full LIT-PCBA splits):")
    for k, v in means.items():
        print(f"  {k:<22} {v:.4f}")
    print(f"global alpha={best_g[0]}")


if __name__ == "__main__":
    main()

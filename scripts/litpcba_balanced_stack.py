"""Class-balanced OOF + global stacking for LIT-PCBA contact re-ranking.

LIT-PCBA is extremely imbalanced (some targets have ~1% actives), so ordinary
5-fold OOF gives folds with 1-2 positives. Here every training fold is
re-balanced (all positives + an equal number of sampled negatives), while the
held-out fold keeps all molecules for OOF prediction. The global stacker is
also trained on a balanced pooled sample and evaluated on the full test splits.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.dude_pocket_rerank import auroc
from scripts.evaluate import _ecfp4, _fps_to_numpy
from scripts.litpcba_global_contact import make_model  # noqa: E402


def balanced_subset(y, idx, seed=0, ratio=1.0):
    """All positives in idx + `ratio` x as many sampled negatives."""
    rng = np.random.default_rng(seed)
    pos = idx[y[idx] == 1]
    neg = idx[y[idx] == 0]
    n_neg = min(len(neg), max(len(pos), int(round(len(pos) * ratio))))
    if n_neg:
        neg = rng.choice(neg, n_neg, replace=False)
    return np.concatenate([pos, neg])


def train_mlp(X, y, epochs=50, seed=0):
    torch.manual_seed(seed)
    model = make_model(X.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, 256):
            b = perm[s : s + 256]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]).squeeze(-1), yt[b])
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def pred_mlp(model, X):
    model.eval()
    return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).squeeze(-1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="results/litpcba_contact_cache")
    ap.add_argument("--output", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--neg-ratio", type=float, default=1.0)
    args = ap.parse_args()

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    rows, records = [], []
    for f in sorted(Path(args.cache_dir).glob("*_contact_full.npz")):
        target = f.name[: -len("_contact_full.npz")]
        d = np.load(f, allow_pickle=True)
        X, smiles, y, sp = d["X"], list(d["smiles"]), d["y"], d["split"]
        fps, valid = _ecfp4(smiles)
        if len(valid) != len(smiles):
            X = X[valid]; smiles = [smiles[i] for i in valid]; y = y[valid]; sp = sp[valid]
        xe = _fps_to_numpy(fps)
        tr, te = np.where(sp == 0)[0], np.where(sp == 1)[0]
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        if X.shape[0] != len(y):
            continue

        # Full-train ECFP4 baseline.
        ecfp = LogisticRegression(max_iter=300, C=1.0, class_weight="balanced",
                                  solver="liblinear").fit(xe[tr], y[tr])
        ecfp_te = ecfp.predict_proba(xe[te])[:, 1]

        # Balanced OOF for ECFP4/RF/MLP.
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
        ecfp_cv = np.zeros(len(tr)); rf_cv = np.zeros(len(tr)); mlp_cv = np.zeros(len(tr))
        for k, (a, b) in enumerate(skf.split(X[tr], y[tr])):
            train_idx = tr[a]
            bal = balanced_subset(y, train_idx, seed=42 + k, ratio=args.neg_ratio)
            if len(np.unique(y[bal])) < 2:
                continue
            m_ecfp = LogisticRegression(max_iter=300, C=1.0, class_weight="balanced",
                                        solver="liblinear").fit(xe[bal], y[bal])
            ecfp_cv[b] = m_ecfp.predict_proba(xe[tr][b])[:, 1]
            m_rf = RandomForestClassifier(n_estimators=300, max_depth=4, random_state=42 + k,
                                          class_weight="balanced", n_jobs=1).fit(X[bal], y[bal])
            rf_cv[b] = m_rf.predict_proba(X[tr][b])[:, 1]
            m_mlp = train_mlp(X[bal], y[bal], epochs=40, seed=42 + k)
            mlp_cv[b] = pred_mlp(m_mlp, X[tr][b])

        # Full-train balanced models for test.
        bal = balanced_subset(y, tr, seed=42, ratio=args.neg_ratio)
        rf = RandomForestClassifier(n_estimators=300, max_depth=4, random_state=42,
                                    class_weight="balanced", n_jobs=1).fit(X[bal], y[bal])
        rf_te = rf.predict_proba(X[te])[:, 1]
        mlp = train_mlp(X[bal], y[bal], epochs=60, seed=42)
        mlp_te = pred_mlp(mlp, X[te])

        def z(a): return (a - a.mean()) / (a.std() + 1e-8)
        ecfp_cv_z, rf_cv_z, mlp_cv_z = z(ecfp_cv), z(rf_cv), z(mlp_cv)
        ecfp_te_z = (ecfp_te - ecfp_cv.mean()) / (ecfp_cv.std() + 1e-8)
        rf_te_z = (rf_te - rf_cv.mean()) / (rf_cv.std() + 1e-8)
        mlp_te_z = (mlp_te - mlp_cv.mean()) / (mlp_cv.std() + 1e-8)

        row = {
            "target": target, "n_train": int(len(tr)), "n_test": int(len(te)),
            "n_pos_train": int(y[tr].sum()), "n_pos_test": int(y[te].sum()),
            "ecfp4_lr": auroc(y[te], ecfp_te),
            "contact_rf_bal": auroc(y[te], rf_te),
            "contact_mlp_bal": auroc(y[te], mlp_te),
        }
        rows.append(row)
        records.append({"target": target, "y_tr": y[tr], "y_te": y[te],
                        "ecfp_cv_z": ecfp_cv_z, "rf_cv_z": rf_cv_z, "mlp_cv_z": mlp_cv_z,
                        "ecfp_te_z": ecfp_te_z, "rf_te_z": rf_te_z, "mlp_te_z": mlp_te_z})
        print(f"[{len(rows)}] {target}: ECFP4={row['ecfp4_lr']:.3f} "
              f"RFbal={row['contact_rf_bal']:.3f} MLPbal={row['contact_mlp_bal']:.3f}", flush=True)

    if not rows:
        raise SystemExit("no targets")

    # Balanced global stacker on pooled OOF.
    Xtr = np.vstack([np.stack([r["ecfp_cv_z"], r["rf_cv_z"], r["mlp_cv_z"]], axis=1) for r in records])
    ytr = np.concatenate([r["y_tr"] for r in records])
    rng = np.random.default_rng(42)
    pos = np.where(ytr == 1)[0]
    neg = np.where(ytr == 0)[0]
    neg = rng.choice(neg, min(len(neg), len(pos)), replace=False)
    bal = np.concatenate([pos, neg])
    stk = LogisticRegression(max_iter=500, C=1.0, class_weight="balanced",
                             solver="liblinear").fit(Xtr[bal], ytr[bal])
    stack_test = float(np.mean([
        auroc(r["y_te"], stk.predict_proba(np.stack([r["ecfp_te_z"], r["rf_te_z"], r["mlp_te_z"]], axis=1))[:, 1])
        for r in records
    ]))
    means = {k: float(np.mean([r[k] for r in rows]))
             for k in ("ecfp4_lr", "contact_rf_bal", "contact_mlp_bal")}
    means["balanced_global_stack"] = stack_test
    payload = {"measured": True, "run_at": datetime.now().isoformat(timespec="seconds"),
               "provenance": "Measured by scripts/litpcba_balanced_stack.py on full LIT-PCBA splits; class-balanced training folds and balanced pooled global stacker.",
               "n_targets": len(rows), "means": means,
               "per_target": rows}
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print("\nMean AUROC:")
    for k, v in means.items(): print(f"  {k:<24} {v:.4f}")


if __name__ == "__main__":
    main()

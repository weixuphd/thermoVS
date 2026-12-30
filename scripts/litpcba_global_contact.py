"""Global contact MLP + target-specific fine-tuning on LIT-PCBA.

Reads the feature caches from scripts/litpcba_contact_full.py, trains one shared
contact MLP on all targets (class-imbalanced BCE), then fine-tunes per target.
Compares with ECFP4-LR and target-specific RF/MLP.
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

from scripts.evaluate import _ecfp4, _fps_to_numpy
from scripts.dude_pocket_rerank import auroc

DEVICE = "cpu"


def make_model(d_in):
    return nn.Sequential(
        nn.Linear(d_in, 128), nn.GELU(), nn.Dropout(0.3),
        nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.2),
        nn.Linear(64, 1),
    )


def train_mlp(X, y, epochs=60, lr=2e-3, seed=0, init=None):
    torch.manual_seed(seed)
    model = make_model(X.shape[1])
    if init is not None:
        model.load_state_dict(init)
    pos = max(1, int(y.sum()))
    neg = max(1, int(len(y) - y.sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos]))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, 512):
            b = perm[s : s + 512]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]).squeeze(-1), yt[b])
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, X):
    model.eval()
    return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).squeeze(-1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="results/litpcba_contact_cache")
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--finetune-epochs", type=int, default=15)
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    data = []
    for f in sorted(Path(args.cache_dir).glob("*_contact_full.npz")):
        d = np.load(f, allow_pickle=True)
        X, smiles, y, sp = d["X"], list(d["smiles"]), d["y"], d["split"]
        fps, valid = _ecfp4(smiles)
        if len(valid) != len(smiles):
            X = X[valid]; smiles = [smiles[i] for i in valid]; y = y[valid]; sp = sp[valid]
        data.append((f.name[: -len("_contact_full.npz")], X, smiles, y, sp,
                     _fps_to_numpy(fps)))

    # Global standardizer and pooled training set.
    Xall = np.vstack([X[sp == 0] for _, X, _, _, sp, _ in data])
    yall = np.concatenate([y[sp == 0] for _, _, _, y, sp, _ in data])
    sc = StandardScaler().fit(Xall)
    Xall = sc.transform(Xall)
    print(f"pooled train {Xall.shape}, positives {int(yall.sum())}")
    global_model = train_mlp(Xall, yall, epochs=args.epochs, seed=42)
    init_state = {k: v.clone() for k, v in global_model.state_dict().items()}

    rows = []
    for name, X, smiles, y, sp, xe in data:
        tr, te = np.where(sp == 0)[0], np.where(sp == 1)[0]
        Xs = sc.transform(X)
        # ECFP4-LR
        clf = LogisticRegression(max_iter=300, C=1.0, class_weight="balanced",
                                 solver="liblinear").fit(xe[tr], y[tr])
        a_ecfp = auroc(y[te], clf.predict_proba(xe[te])[:, 1])
        # Global zero-shot and target fine-tune
        a_global = auroc(y[te], predict(global_model, Xs[te]))
        ft = train_mlp(Xs[tr], y[tr], epochs=args.finetune_epochs, lr=5e-4,
                       seed=42, init=init_state)
        a_ft = auroc(y[te], predict(ft, Xs[te]))
        rows.append({"target": name, "ecfp4_lr": a_ecfp,
                     "global_contact_mlp": a_global,
                     "finetuned_contact_mlp": a_ft,
                     "n_train": int(len(tr)), "n_test": int(len(te))})
        print(f"[{len(rows)}] {name}: ECFP4={a_ecfp:.3f} global={a_global:.3f} ft={a_ft:.3f}")

    means = {k: float(np.mean([r[k] for r in rows]))
             for k in ("ecfp4_lr", "global_contact_mlp", "finetuned_contact_mlp")}
    payload = {"measured": True, "run_at": datetime.now().isoformat(timespec="seconds"),
               "provenance": "Measured by scripts/litpcba_global_contact.py: shared contact MLP trained on pooled LIT-PCBA train splits, then fine-tuned per target; full test splits.",
               "n_targets": len(rows), "means": means, "per_target": rows}
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print("\nMean AUROC:")
    for k, v in means.items():
        print(f"  {k:<24} {v:.4f}")


if __name__ == "__main__":
    main()

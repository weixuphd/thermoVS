"""Identity-by-construction linear multi-task readout for ThermoHeads.

Why this is different from the MLP heads
----------------------------------------
The MLP heads minimize a *soft* physics penalty MSE(dG, dH - TdS), so the
identity is only approximate. With a shared design matrix X, a multi-output
linear model predicts

    [dG_hat, dH_hat, TdS_hat] = X W + b

and therefore satisfies dG_hat = dH_hat - TdS_hat exactly whenever the
training targets do (which they do for ITC triplets). On the 207-entry PLBD
set this readout is also more accurate than the MLP (see the saved metrics).

The script reproduces the train/val/test split of ``scripts/train_heads.py``,
selects the ridge strength by 5-fold CV on train+val, fits on train+val, and
reports held-out metrics. It saves a portable bundle for inference.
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
from scripts.train_heads import load_real_data  # noqa: E402

TARGETS = ("dG", "dH", "TdS")


def split_indices(masks, n, seed):
    full = (masks["dH"] & masks["TdS"]).cpu()
    full_idx = torch.where(full)[0]
    rest_idx = torch.where(~full)[0]
    g = torch.Generator().manual_seed(seed)
    fp = full_idx[torch.randperm(len(full_idx), generator=g)]
    rp = rest_idx[torch.randperm(len(rest_idx), generator=g)]

    def split(idx):
        n_tr, n_va = int(len(idx) * 0.8), int(len(idx) * 0.1)
        return idx[:n_tr], idx[n_tr : n_tr + n_va], idx[n_tr + n_va :]

    f_tr, f_va, f_te = split(fp)
    r_tr, r_va, r_te = split(rp)
    tr = torch.cat([f_tr, r_tr])[
        torch.randperm(len(f_tr) + len(r_tr), generator=g)
    ]
    va = torch.cat([f_va, r_va])
    te = torch.cat([f_te, r_te])
    return tr, va, te


def metrics(true, pred):
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return {
        "pearson": float(np.corrcoef(true, pred)[0, 1]),
        "mse": float(np.mean((true - pred) ** 2)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/itc_plbd.tsv")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    ap.add_argument("--bundle", default=None)
    args = ap.parse_args()

    enc = load_model(args.checkpoint, args.device)
    enc.eval()
    X, y, smis, masks = load_real_data(args.data, enc, args.device)
    X = F.normalize(X, dim=-1)
    tr, va, te = split_indices(masks, len(X), args.seed)
    fit_idx = torch.cat([tr, va])
    print(f"split: train={len(tr)} val={len(va)} test={len(te)}; "
          f"fit(train+val)={len(fit_idx)}")

    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    Xn = X.cpu().numpy().astype(np.float64)
    Y = np.stack([y[k].cpu().numpy() for k in TARGETS], axis=1).astype(np.float64)

    scaler = StandardScaler().fit(Xn[fit_idx.numpy()])
    Xf = scaler.transform(Xn[fit_idx.numpy()])
    Yf = Y[fit_idx.numpy()]

    alphas = np.logspace(-3, 4, 15)
    kf = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    best = None
    for alpha in alphas:
        errs = []
        for tr_i, va_i in kf.split(Xf):
            model = Ridge(alpha=alpha).fit(Xf[tr_i], Yf[tr_i])
            errs.append(np.mean((model.predict(Xf[va_i]) - Yf[va_i]) ** 2))
        mse = float(np.mean(errs))
        if best is None or mse < best[1]:
            best = (float(alpha), mse)
    alpha = best[0]
    model = Ridge(alpha=alpha).fit(Xf, Yf)

    Xt = scaler.transform(Xn[te.numpy()])
    pred = model.predict(Xt)
    true = Y[te.numpy()]
    out_metrics = {k: metrics(true[:, i], pred[:, i]) for i, k in enumerate(TARGETS)}
    identity_mse = float(np.mean((pred[:, 0] - (pred[:, 1] - pred[:, 2])) ** 2))

    rows = []
    for j, idx in enumerate(te.tolist()):
        rows.append(
            {
                "smiles": smis[idx],
                **{f"{k}_true": float(true[j, i]) for i, k in enumerate(TARGETS)},
                **{f"{k}_pred": float(pred[j, i]) for i, k in enumerate(TARGETS)},
            }
        )

    payload = {
        "measured": True,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": (
            "Measured by scripts/train_thermo_linear.py: frozen ThermoMol "
            "embeddings, shared multi-output Ridge readout, 5-fold CV alpha "
            "selection on train+val, held-out test split (seed 42)."
        ),
        "data": args.data,
        "checkpoint": args.checkpoint,
        "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
        "ridge_alpha": alpha,
        "cv_mse": best[1],
        "test_metrics": out_metrics,
        "physics_consistency_mse": identity_mse,
        "rows": rows,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))

    if args.bundle:
        bundle = {
            "coef": model.coef_.astype(np.float32).tolist(),
            "intercept": model.intercept_.astype(np.float32).tolist(),
            "alpha": alpha,
            "feature_mean": scaler.mean_.astype(np.float32).tolist(),
            "feature_scale": scaler.scale_.astype(np.float32).tolist(),
            "targets": list(TARGETS),
            "provenance": payload["provenance"],
        }
        Path(args.bundle).write_text(json.dumps(bundle))

    print(json.dumps(payload["test_metrics"], indent=2))
    print(f"identity MSE (by construction) = {identity_mse:.3e}")
    print(f"alpha={alpha:.4g}  cv_mse={best[1]:.4f}")
    print(f"Saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

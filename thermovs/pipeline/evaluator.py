"""Metric computation: AUROC, enrichment factor, and BEDROC."""

import torch
import numpy as np
from sklearn.metrics import roc_auc_score


def _to_numpy(x) -> np.ndarray:
    """Convert a torch tensor, numpy array or list/sequence to a 1-D float array."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def compute_metrics(y_true, y_pred, threshold: float = 0.5):
    """Compute classification and ranking metrics for virtual screening.

    Args:
        y_true: ground-truth binary labels (0=inactive, 1=active); torch tensor,
            numpy array or sequence
        y_pred: predicted scores (higher = more likely active); same types
        threshold: binary classification cutoff (unused for ranking metrics)

    Returns:
        dict with keys "AUROC", "EF_1%", "BEDROC"
    """
    yt = _to_numpy(y_true)
    yp = _to_numpy(y_pred)

    if yt.shape != yp.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, got {yt.shape} vs {yp.shape}"
        )

    if len(np.unique(yt)) < 2:
        return {"AUROC": 0.5, "EF_1%": 0.0, "BEDROC": 0.0}

    # --- AUROC ---
    auroc = float(roc_auc_score(yt, yp))

    # --- Enrichment Factor at 1 % ---
    n_total = len(yt)
    n_actives = int(yt.sum())
    top_1pct = max(1, int(n_total * 0.01))
    sorted_idx = np.argsort(yp)[::-1]
    n_found = int(yt[sorted_idx[:top_1pct]].sum())
    ef = (n_found / top_1pct) / (n_actives / n_total) if n_actives > 0 else 0.0

    # --- BEDROC (alpha = 20.0) ---
    # Proper [0, 1] normalization (Truchon & Bayly 2007):
    #   BEDROC = (RI - RI_min) / (RI_max - RI_min)
    alpha = 20.0
    ranks = np.where(yt[sorted_idx] == 1)[0] + 1
    if n_actives > 0:
        exp_terms = np.exp(-alpha * ranks / n_total)
        ri = float(exp_terms.sum())
        # Ideal: all actives ranked at the top (ranks 1..n_actives)
        ri_max = float(np.exp(-alpha * np.arange(1, n_actives + 1) / n_total).sum())
        # Worst: all actives ranked at the bottom (ranks N-n_actives+1..N)
        ri_min = float(
            np.exp(
                -alpha * np.arange(n_total - n_actives + 1, n_total + 1) / n_total
            ).sum()
        )
        bedroc = (ri - ri_min) / (ri_max - ri_min) if ri_max > ri_min else 0.0
    else:
        bedroc = 0.0

    return {"AUROC": auroc, "EF_1%": float(ef), "BEDROC": float(bedroc)}

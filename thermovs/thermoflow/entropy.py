"""Conformational entropy estimation from ensemble via RMSD clustering."""
import torch
import numpy as np


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def kabsch_rmsd(coords_a, coords_b):
    """RMSD after optimal rigid alignment (Kabsch), translation+rotation invariant.

    Accepts torch tensors or numpy arrays of shape (N, 3).
    """
    a = _to_numpy(coords_a).astype(np.float64)
    b = _to_numpy(coords_b).astype(np.float64)
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    # Kabsch: R = V U^T from SVD(H), H = B^T A (verified orientation)
    h = b.T @ a
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return float(np.sqrt(np.mean((a @ r - b) ** 2)))


def compute_rmsd(coords_a, coords_b):
    """Backwards-compatible RMSD (now alignment-invariant via Kabsch)."""
    return kabsch_rmsd(coords_a, coords_b)


def estimate_conformational_entropy(conformers, temperature=298.15, rmsd_threshold=1.5):
    K = len(conformers)
    if K < 2:
        return 0.0, {"T_delta_S_kcal": 0.0, "n_clusters": 1}
    coords_np = conformers.detach().cpu().numpy()
    clusters = []
    assigned = set()
    for i in range(K):
        if i in assigned:
            continue
        cluster = [i]
        for j in range(i + 1, K):
            if j not in assigned:
                rmsd = kabsch_rmsd(coords_np[i], coords_np[j])
                if rmsd < rmsd_threshold:
                    cluster.append(j)
                    assigned.add(j)
        clusters.append(cluster)
        assigned.add(i)
    counts = np.array([len(c) for c in clusters], dtype=np.float64)
    p = counts / K
    p = p[p > 0]
    S_conf = float(-1.987 * np.sum(p * np.log(p)))
    T_delta_S = -temperature * S_conf / 1000.0
    return S_conf, {"T_delta_S_kcal": T_delta_S, "n_clusters": len(p)}

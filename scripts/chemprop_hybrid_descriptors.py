"""Build ThermoMol + thermodynamic descriptors for ChemProp hybrid training.

For each DUD-E split, fit PCA on the train embeddings, transform train/test,
and append the identity-by-construction thermodynamic readout (dG, dH, -TdS).
The output CSV is passed to ChemProp via ``--descriptors-path``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate import _embed, load_model  # noqa: E402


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
    return smiles, y


def write_desc(path: Path, smiles, pca, thermo):
    X = np.hstack([pca, thermo]).astype(np.float32)
    np.savez(path, X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="results/dude_splits")
    ap.add_argument("--output-dir", default="results/dude_hybrid_desc")
    ap.add_argument("--thermo-bundle", default="results/m5_linear_readout_bundle_2026-11-24.json")
    ap.add_argument("--thermo-ckpt", default="checkpoints/thermomol_ddp/checkpoint_best.pt")
    ap.add_argument("--n-pca", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from sklearn.decomposition import PCA

    model = load_model(args.thermo_ckpt, args.device)
    model.eval()
    bundle = json.loads(Path(args.thermo_bundle).read_text())
    coef = np.asarray(bundle["coef"], dtype=np.float64)
    intercept = np.asarray(bundle["intercept"], dtype=np.float64)
    mean = np.asarray(bundle["feature_mean"], dtype=np.float64)
    scale = np.asarray(bundle["feature_scale"], dtype=np.float64)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for train_csv in sorted(Path(args.split_dir).glob("*_train.csv")):
        target = train_csv.name[: -len("_train.csv")]
        test_csv = Path(args.split_dir) / f"{target}_test.csv"
        if not test_csv.exists():
            continue
        s_tr, _ = read_split(train_csv)
        s_te, _ = read_split(test_csv)
        smiles = s_tr + s_te
        emb = _embed(model, smiles, args.device, "encode_2d").cpu().numpy()
        n_tr = len(s_tr)
        n_comp = min(args.n_pca, n_tr - 1, emb.shape[1])
        pca = PCA(n_components=n_comp, random_state=42).fit(emb[:n_tr])
        p_tr = pca.transform(emb[:n_tr])
        p_te = pca.transform(emb[n_tr:])
        x = (emb - mean) / scale
        thermo = x @ coef.T + intercept
        write_desc(out / f"{target}_train_desc.npz", s_tr, p_tr, thermo[:n_tr])
        write_desc(out / f"{target}_test_desc.npz", s_te, p_te, thermo[n_tr:])
        print(f"[{target}] desc dims={n_comp + 3} train={len(s_tr)} test={len(s_te)}")


if __name__ == "__main__":
    main()

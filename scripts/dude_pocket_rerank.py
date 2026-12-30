"""Pocket-conditioned re-ranking on DUD-E targets with receptor structures.

Protocol per target (same 50/50 stratified split for every method):
  - ECFP4 + logistic regression (ChemProp-class ligand baseline)
  - ThermoInterface M3 pKd on ETKDG conformers in the crystal pocket
  - fusion: z(ECFP4-LR) + alpha * z(M3 pKd), alpha selected on the train half
  - pocket-only ranking

The script also writes the exact train/test CSVs so ChemProp 2.x can be run on
the identical split for a head-to-head comparison.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate import _ecfp4, _fps_to_numpy, _lr_cv_predict, _read_smiles  # noqa: E402
from scripts.prepare_pdbbind_full import (  # noqa: E402
    ELEM_TO_ID,
    keep_closest,
    parse_pocket_atoms,
)
from scripts.train_interface import InterfaceAffinity, collate  # noqa: E402
from thermovs.pipeline.evaluator import compute_metrics  # noqa: E402

RDLogger.DisableLog("rdApp.*")
MAX_DECOYS = 2000
MAX_POCKET = 700
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)


def parse_mol2_heavy(path: Path):
    """Crystal-ligand heavy-atom elements + coordinates (mol2 may not sanitize)."""
    in_atom = False
    elems, coords = [], []
    for line in open(path):
        if line.startswith("@<TRIPOS>ATOM"):
            in_atom = True
            continue
        if line.startswith("@<TRIPOS>"):
            in_atom = False
            continue
        if not in_atom:
            continue
        p = line.split()
        if len(p) < 6:
            continue
        m = re.match(r"([A-Za-z]+)", p[5])
        if not m:
            continue
        elem = m.group(1)
        elem = elem[:1].upper() + elem[1:].lower() if len(elem) > 1 else elem.upper()
        if elem == "H":
            continue
        elems.append(ELEM_TO_ID.get(elem, ELEM_TO_ID["OTHER"]))
        coords.append([float(p[2]), float(p[3]), float(p[4])])
    if not elems:
        return None
    return np.array(elems, dtype=np.int64), np.array(coords, dtype=np.float32)


def align_to_template(coords, template):
    """Rigidly place an ETKDG conformer into the crystal-ligand pocket.

    The conformer comes out of RDKit in an arbitrary frame. We center both
    point sets, align their principal axes (SVD), and resolve the four
    axis-sign ambiguities by minimizing a symmetric Chamfer distance to the
    crystal ligand. This is a shape-based placement, not docking; it is the
    minimum needed for the pocket distances to be meaningful.
    """
    c = coords - coords.mean(axis=0, keepdims=True)
    t = template - template.mean(axis=0, keepdims=True)
    if len(c) < 3 or len(t) < 3:
        return coords
    _, _, vq = np.linalg.svd(c, full_matrices=False)
    _, _, vt = np.linalg.svd(t, full_matrices=False)
    best = None
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            sgn = np.diag([sx, sy, 1.0])
            R = vq.T @ sgn @ vt
            aligned = c @ R
            d = 0.5 * (cdist(aligned, t).min(axis=1).mean()
                       + cdist(t, aligned).min(axis=1).mean())
            if best is None or d < best[0]:
                best = (d, aligned)
    return best[1] + template.mean(axis=0, keepdims=True)


def ligand_conformer(smiles: str, seed: int = 0xF00D):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            return None
    mol = Chem.RemoveHs(mol)
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    elems = np.zeros(n, dtype=np.int64)
    coords = np.zeros((n, 3), dtype=np.float32)
    for a in mol.GetAtoms():
        elems[a.GetIdx()] = ELEM_TO_ID.get(a.GetSymbol(), ELEM_TO_ID["OTHER"])
        p = conf.GetAtomPosition(a.GetIdx())
        coords[a.GetIdx()] = (p.x, p.y, p.z)
    bonds = np.zeros((n, n), dtype=np.uint8)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bonds[i, j] = bonds[j, i] = 1
    return elems, coords, bonds


@torch.no_grad()
def predict_pkd(model, items, device, batch_size=32):
    out = []
    for s in range(0, len(items), batch_size):
        chunk = items[s : s + batch_size]
        tensors = collate(chunk)
        tensors = [t.to(device) for t in tensors]
        pred = model(*tensors[:6])
        out.append(pred.cpu().numpy())
    return np.concatenate(out)


def zscore(a, mu=None, sd=None):
    mu = float(np.mean(a)) if mu is None else mu
    sd = float(np.std(a)) if sd is None else sd
    return (a - mu) / (sd + 1e-8), mu, sd


def auroc(y, s):
    return float(compute_metrics(y, s)["AUROC"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/benchmarks/dude")
    ap.add_argument("--receptor-dir", default="data/dude_receptors")
    ap.add_argument("--m3-ckpt", default="results/interface_final/full_s42/final.pt")
    ap.add_argument("--targets", default="aa2ar,abl1,ace,aces,ada,ada17,adrb1,adrb2,akt1,akt2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-decoys", type=int, default=MAX_DECOYS)
    ap.add_argument("--output", required=True)
    ap.add_argument("--split-dir", default="results/dude_rerank_splits")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    model = InterfaceAffinity(d_model=128, num_layers=3, pocket_full=True).to(args.device)
    ck = torch.load(args.m3_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    split_dir = Path(args.split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for target in [t.strip() for t in args.targets.split(",") if t.strip()]:
        af = Path(args.data_dir) / "actives" / f"{target}.smi"
        df = Path(args.data_dir) / "decoys" / f"{target}.smi"
        rec = Path(args.receptor_dir) / target / "receptor.pdb"
        xtal = Path(args.receptor_dir) / target / "crystal_ligand.mol2"
        if not (af.exists() and df.exists() and rec.exists() and xtal.exists()):
            print(f"[{target}] skipped (missing input)")
            continue

        pock = parse_pocket_atoms(rec)
        lig_xtal = parse_mol2_heavy(xtal)
        if pock is None or lig_xtal is None:
            print(f"[{target}] skipped (pocket/crystal parse)")
            continue
        pock_elem, pock_aa, pock_coord = pock
        keep = keep_closest(pock_coord, lig_xtal[1], MAX_POCKET)
        pock_elem, pock_aa, pock_coord = (
            pock_elem[keep],
            pock_aa[keep],
            pock_coord[keep],
        )

        act = _read_smiles(af)
        dec = _read_smiles(df)
        if len(dec) > args.max_decoys:
            rng = np.random.default_rng(args.seed)
            idx = rng.choice(len(dec), args.max_decoys, replace=False)
            dec = [dec[i] for i in sorted(idx)]
        fps_a, va = _ecfp4(act)
        fps_d, vd = _ecfp4(dec)
        act_v = [act[i] for i in va]
        dec_v = [dec[i] for i in vd]
        smiles = act_v + dec_v
        n_input = len(smiles)
        y = np.concatenate([np.ones(len(act_v)), np.zeros(len(dec_v))])

        # Conformers; drop molecules that fail so every method sees the same set.
        items, keep_idx = [], []
        for i, smi in enumerate(smiles):
            conf = ligand_conformer(smi, seed=args.seed + i)
            if conf is None:
                continue
            lig_elem, lig_coord, lig_bonds = conf
            lig_coord = align_to_template(lig_coord, lig_xtal[1])
            items.append(
                {
                    "lig_elem": lig_elem,
                    "lig_coord": lig_coord,
                    "lig_bonds": lig_bonds,
                    "pock_elem": pock_elem,
                    "pock_aa": pock_aa,
                    "pock_coord": pock_coord,
                    "pkd": 0.0,
                }
            )
            keep_idx.append(i)
        if len(items) < 20:
            print(f"[{target}] skipped (conformer failures)")
            continue
        smiles = [smiles[i] for i in keep_idx]
        y = y[keep_idx]
        fps = [fps_a + fps_d][0]
        fps = [fps[i] for i in keep_idx]
        x_ecfp = _fps_to_numpy(fps)

        tr_idx, te_idx = train_test_split(
            np.arange(len(y)), test_size=0.5, stratify=y, random_state=args.seed
        )
        # Save the exact split for ChemProp.
        for name, idx in (("train", tr_idx), ("test", te_idx)):
            with open(split_dir / f"{target}_{name}.csv", "w") as f:
                f.write("smiles,target\n")
                for i in idx:
                    f.write(f"{smiles[i]},{int(y[i])}\n")

        lr = LogisticRegression(
            max_iter=200, C=1.0, class_weight="balanced", solver="liblinear"
        ).fit(x_ecfp[tr_idx], y[tr_idx])
        lr_tr = lr.predict_proba(x_ecfp[tr_idx])[:, 1]
        lr_te = lr.predict_proba(x_ecfp[te_idx])[:, 1]
        lr_cv = _lr_cv_predict(x_ecfp[tr_idx], y[tr_idx], folds=5, seed=args.seed)

        pkd = predict_pkd(model, items, args.device)
        pkd_tr = pkd[tr_idx]
        pkd_te = pkd[te_idx]

        _, mu_lr, sd_lr = zscore(lr_cv)
        _, mu_p, sd_p = zscore(pkd_tr)
        best = (-1.0, 0.0)
        for alpha in ALPHAS:
            s = (lr_cv - mu_lr) / (sd_lr + 1e-8) + alpha * (
                pkd_tr - mu_p
            ) / (sd_p + 1e-8)
            a = auroc(y[tr_idx], s)
            if a > best[0]:
                best = (a, alpha)
        alpha = best[1]
        rerank_te = (lr_te - mu_lr) / (sd_lr + 1e-8) + alpha * (
            pkd_te - mu_p
        ) / (sd_p + 1e-8)

        row = {
            "target": target,
            "n_actives": int(y.sum()),
            "n_decoys": int(len(y) - y.sum()),
            "n_conformer_fail": int(n_input - len(items)),
            "ecfp4_lr": auroc(y[te_idx], lr_te),
            "pocket_only": auroc(y[te_idx], pkd_te),
            "rerank": auroc(y[te_idx], rerank_te),
            "best_alpha": alpha,
            "train_rerank_auroc": best[0],
        }
        rows.append(row)
        print(
            f"[{len(rows)}] {target}: ECFP4={row['ecfp4_lr']:.3f} "
            f"pocket={row['pocket_only']:.3f} rerank={row['rerank']:.3f} "
            f"(alpha={alpha})",
            flush=True,
        )

    if not rows:
        raise SystemExit("no targets evaluated")
    means = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("ecfp4_lr", "pocket_only", "rerank")
    }
    improved = sum(r["rerank"] > r["ecfp4_lr"] for r in rows)
    payload = {
        "measured": True,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": (
            "Measured by scripts/dude_pocket_rerank.py: DUD-E actives/decoys, "
            "crystal receptor pockets from dude.docking.org, ETKDG conformers, "
            "ThermoInterface full-atom refit; ETKDG conformers are rigidly "
            "placed into the crystal pocket by PCA-axis alignment to the "
            "crystal ligand (shape-based placement, not docking); same 50/50 "
            "split for ECFP4-LR, pocket-only and z-score fusion. Alpha is "
            "selected on the train half."
        ),
        "m3_checkpoint": args.m3_ckpt,
        "n_targets": len(rows),
        "means": means,
        "n_improved_vs_ecfp4": improved,
        "per_target": rows,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print("\nMean AUROC:")
    for k, v in means.items():
        print(f"  {k:<12} {v:.4f}")
    print(f"Improved over ECFP4-LR on {improved}/{len(rows)} targets")
    print(f"Saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

"""Target-specific M3 probe on smina-docked DUD-E poses.

Reads /tmp/dude_dock/<target>_poses.sdf (produced by scripts/dude_dock_rerank.py),
extracts frozen ThermoInterface features, trains a target-specific logistic
probe, and compares ECFP4-LR, M3 pKd, probe, and probe fusion.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.dude_m3_probe import extract_features  # noqa: E402
from scripts.dude_pocket_rerank import auroc, parse_mol2_heavy, zscore  # noqa: E402
from scripts.evaluate import _ecfp4, _fps_to_numpy, _lr_cv_predict  # noqa: E402
from scripts.prepare_pdbbind_full import (  # noqa: E402
    ELEM_TO_ID, keep_closest, parse_pocket_atoms,
)
from scripts.train_interface import InterfaceAffinity, collate  # noqa: E402

RDLogger.DisableLog("rdApp.*")
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)


def read_poses(path: Path, pocket):
    items, smiles, y, aff = [], [], [], []
    for mol in Chem.SDMolSupplier(str(path), removeHs=True):
        if mol is None or not mol.HasProp("_Name"):
            continue
        name = mol.GetProp("_Name")
        if ":" not in name:
            continue
        label = int(name.split(":")[1])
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
        items.append(
            {
                "lig_elem": elems,
                "lig_coord": coords,
                "lig_bonds": bonds,
                "pock_elem": pocket[0],
                "pock_aa": pocket[1],
                "pock_coord": pocket[2],
                "pkd": 0.0,
            }
        )
        smiles.append(Chem.MolToSmiles(mol))
        y.append(label)
        try:
            aff.append(float(mol.GetProp("minimizedAffinity")))
        except Exception:
            aff.append(0.0)
    return items, smiles, np.array(y), np.array(aff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-dir", default="/tmp/dude_dock")
    ap.add_argument("--receptor-dir", default="data/dude_receptors")
    ap.add_argument("--targets", default="aa2ar,abl1,aces")
    ap.add_argument("--m3-ckpt", default="results/interface_final/full_s42/final.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    ap.add_argument("--split-dir", default="results/dude_dock_probe_splits")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    model = InterfaceAffinity(d_model=128, num_layers=3, pocket_full=True).to(args.device)
    model.load_state_dict(
        torch.load(args.m3_ckpt, map_location="cpu", weights_only=False)["model"]
    )
    model.eval()
    split_dir = Path(args.split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for target in [t.strip() for t in args.targets.split(",") if t.strip()]:
        poses = Path(args.pose_dir) / f"{target}_poses.sdf"
        rec = Path(args.receptor_dir) / target / "receptor.pdb"
        xtal = Path(args.receptor_dir) / target / "crystal_ligand.mol2"
        if not (poses.exists() and rec.exists() and xtal.exists()):
            print(f"[{target}] skipped (missing poses/receptor)")
            continue
        pock = parse_pocket_atoms(rec)
        lig_xtal = parse_mol2_heavy(xtal)
        if pock is None or lig_xtal is None:
            continue
        keep = keep_closest(pock[2], lig_xtal[1], 700)
        pocket = (pock[0][keep], pock[1][keep], pock[2][keep])
        items, smiles, y, aff = read_poses(poses, pocket)
        if len(items) < 20 or len(np.unique(y)) < 2:
            print(f"[{target}] skipped (poses/labels)")
            continue

        fps, valid = _ecfp4(smiles)
        if len(valid) != len(smiles):
            items = [items[i] for i in valid]
            smiles = [smiles[i] for i in valid]
            y = y[valid]
            aff = aff[valid]
        x_ecfp = _fps_to_numpy(fps)

        tr, te = train_test_split(
            np.arange(len(y)), test_size=0.5, stratify=y, random_state=args.seed
        )
        for name, idx in (("train", tr), ("test", te)):
            with open(split_dir / f"{target}_{name}.csv", "w") as f:
                f.write("smiles,target\n")
                for i in idx:
                    f.write(f"{smiles[i]},{int(y[i])}\n")

        feats = extract_features(model, items, args.device)
        pkd = []
        with torch.no_grad():
            for s in range(0, len(items), 16):
                tensors = [t.to(args.device) for t in collate(items[s : s + 16])[:6]]
                pkd.append(model(*tensors).cpu().numpy().reshape(-1))
        pkd = np.concatenate(pkd)

        probe = LogisticRegression(
            max_iter=1000, C=1.0, class_weight="balanced", solver="liblinear"
        ).fit(feats[tr], y[tr])
        probe_te = probe.predict_proba(feats[te])[:, 1]
        probe_cv = _lr_cv_predict(feats[tr], y[tr], folds=5, seed=args.seed)

        # Smina affinity as an extra pocket feature (more negative = better).
        feats_aug = np.hstack([feats, (-aff)[:, None]])
        probe_aug = LogisticRegression(
            max_iter=1000, C=1.0, class_weight="balanced", solver="liblinear"
        ).fit(feats_aug[tr], y[tr])
        probe_aug_te = probe_aug.predict_proba(feats_aug[te])[:, 1]
        probe_aug_cv = _lr_cv_predict(feats_aug[tr], y[tr], folds=5, seed=args.seed)

        clf = LogisticRegression(
            max_iter=300, C=1.0, class_weight="balanced", solver="liblinear"
        ).fit(x_ecfp[tr], y[tr])
        ecfp_te = clf.predict_proba(x_ecfp[te])[:, 1]
        ecfp_cv = _lr_cv_predict(x_ecfp[tr], y[tr], folds=5, seed=args.seed)

        _, mu_e, sd_e = zscore(ecfp_cv)
        _, mu_p, sd_p = zscore(probe_cv)
        _, mu_a, sd_a = zscore(probe_aug_cv)
        best = (-1.0, 0.0)
        for alpha in ALPHAS:
            s = (ecfp_cv - mu_e) / (sd_e + 1e-8) + alpha * (probe_aug_cv - mu_a) / (sd_a + 1e-8)
            a = auroc(y[tr], s)
            if a > best[0]:
                best = (a, alpha)
        alpha = best[1]
        fused_te = (ecfp_te - mu_e) / (sd_e + 1e-8) + alpha * (probe_aug_te - mu_a) / (sd_a + 1e-8)

        row = {
            "target": target,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "ecfp4_lr": auroc(y[te], ecfp_te),
            "m3_pkd": auroc(y[te], pkd[te]),
            "m3_probe": auroc(y[te], probe_te),
            "smina": auroc(y[te], -aff[te]),
            "m3_probe_smina": auroc(y[te], probe_aug_te),
            "probe_rerank": auroc(y[te], fused_te),
            "best_alpha": alpha,
        }
        rows.append(row)
        print(
            f"[{len(rows)}] {target}: ECFP4={row['ecfp4_lr']:.3f} "
            f"pkd={row['m3_pkd']:.3f} probe={row['m3_probe']:.3f} "
            f"smina={row['smina']:.3f} probe+smina={row['m3_probe_smina']:.3f} "
            f"rerank={row['probe_rerank']:.3f} (alpha={alpha})",
            flush=True,
        )

    if not rows:
        raise SystemExit("no targets")
    means = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("ecfp4_lr", "m3_pkd", "m3_probe", "smina", "m3_probe_smina", "probe_rerank")
    }
    payload = {
        "measured": True,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": (
            "Measured by scripts/dude_m3_probe_docked.py: smina docked poses, "
            "frozen ThermoInterface features, target-specific logistic probe; "
            "50/50 split, alpha selected on train."
        ),
        "n_targets": len(rows),
        "means": means,
        "per_target": rows,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print("\nMean AUROC:")
    for k, v in means.items():
        print(f"  {k:<14} {v:.4f}")
    print(f"Saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

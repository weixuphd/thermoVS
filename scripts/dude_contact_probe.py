"""Pocket–ligand contact-feature probe on docked DUD-E poses.

Engineered contacts are more target-specific than a pooled M3 embedding:
  - ligand-element x pocket-element contact counts / min distances
  - per amino-acid-type contact counts / min distances
  - hydrophobic / polar / buried-fraction descriptors
  - smina affinity
A shallow classifier is trained on the train half and evaluated on the test
half; fusion with ECFP4-LR uses an alpha selected on the train half.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.dude_m3_probe_docked import read_poses  # noqa: E402
from scripts.dude_pocket_rerank import (  # noqa: E402
    align_to_template, auroc, ligand_conformer, parse_mol2_heavy, zscore,
)
from scripts.evaluate import _ecfp4, _fps_to_numpy, _lr_cv_predict, _read_smiles  # noqa: E402
from scripts.prepare_pdbbind_full import keep_closest, parse_pocket_atoms  # noqa: E402

ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
ELEM_NAMES = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "X"]


def contact_features(elems, coords, pock_elem, pock_aa, pock_coord):
    d = cdist(coords, pock_coord)
    f = []
    # element-pair counts/min distances
    for le in range(11):
        lm = elems == le
        if not lm.any():
            f.extend([0.0, 0.0, 0.0] * 4)
            continue
        sub = d[lm]
        for pe in (0, 1, 2, 3):  # C,N,O,S
            pm = pock_elem == pe
            if not pm.any():
                f.extend([0.0, 0.0, 0.0])
                continue
            dd = sub[:, pm]
            f.extend([
                float((dd < 4.5).sum()),
                float(dd.min()),
                float(dd.mean()),
            ])
    # per-AA-type contacts
    for aa in range(20):
        m = pock_aa == aa
        if not m.any():
            f.extend([0.0, 0.0])
            continue
        dd = d[:, m]
        f.extend([float((dd < 5.0).sum()), float(dd.min())])
    # globals
    contacts = d < 4.5
    f.extend([
        float(len(elems)),
        float(contacts.any(axis=1).sum()),
        float(contacts.sum()),
        float(d.min()),
        float(np.sort(d, axis=None)[: min(10, d.size)].mean()),
        float(((elems[:, None] == 0) & (pock_elem[None, :] == 0) & contacts).sum()),
        float((np.isin(elems, [1, 2])[:, None] & np.isin(pock_elem, [1, 2])[None, :] & (d < 3.5)).sum()),
        float(contacts.any(axis=1).mean()),
    ])
    return np.array(f, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-dir", default="/tmp/dude_dock")
    ap.add_argument("--pose-mode", choices=("docked", "pca"), default="docked")
    ap.add_argument("--data-dir", default="data/benchmarks/dude")
    ap.add_argument("--n-actives", type=int, default=50)
    ap.add_argument("--n-decoys", type=int, default=50)
    ap.add_argument("--receptor-dir", default="data/dude_receptors")
    ap.add_argument("--targets", default="aa2ar")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    
    rows = []
    records = []
    for target in [t.strip() for t in args.targets.split(",") if t.strip()]:
        poses = Path(args.pose_dir) / f"{target}_poses.sdf"
        rec = Path(args.receptor_dir) / target / "receptor.pdb"
        xtal = Path(args.receptor_dir) / target / "crystal_ligand.mol2"
        if not (rec.exists() and xtal.exists()):
            continue
        if args.pose_mode == "docked" and not poses.exists():
            continue
        pock = parse_pocket_atoms(rec)
        lig_xtal = parse_mol2_heavy(xtal)
        if pock is None or lig_xtal is None:
            continue
        keep = keep_closest(pock[2], lig_xtal[1], 700)
        pocket = (pock[0][keep], pock[1][keep], pock[2][keep])
        if args.pose_mode == "docked":
            items, smiles, y, aff = read_poses(poses, pocket)
        else:
            af_path = Path(args.data_dir) / "actives" / f"{target}.smi"
            df_path = Path(args.data_dir) / "decoys" / f"{target}.smi"
            if not (af_path.exists() and df_path.exists()):
                continue
            rng = np.random.default_rng(args.seed)
            act = _read_smiles(af_path)
            dec = _read_smiles(df_path)
            act = [act[i] for i in sorted(rng.choice(len(act), min(args.n_actives, len(act)), replace=False))]
            dec = [dec[i] for i in sorted(rng.choice(len(dec), min(args.n_decoys, len(dec)), replace=False))]
            smiles = act + dec
            y = np.array([1] * len(act) + [0] * len(dec))
            items, keep = [], []
            for i, smi in enumerate(smiles):
                conf = ligand_conformer(smi, seed=args.seed + i)
                if conf is None:
                    continue
                le, lc, lb = conf
                lc = align_to_template(lc, lig_xtal[1])
                items.append({"lig_elem": le, "lig_coord": lc, "lig_bonds": lb,
                              "pock_elem": pocket[0], "pock_aa": pocket[1],
                              "pock_coord": pocket[2], "pkd": 0.0})
                keep.append(i)
            smiles = [smiles[i] for i in keep]
            y = y[keep]
            aff = np.zeros(len(items))
        if args.pose_mode == "docked" and not poses.exists():
            continue
        if len(items) < 20 or len(np.unique(y)) < 2:
            continue
        X = np.stack([
            contact_features(it["lig_elem"], it["lig_coord"], it["pock_elem"], it["pock_aa"], it["pock_coord"])
            for it in items
        ])
        X = np.hstack([X, (-aff)[:, None]])
        fps, valid = _ecfp4(smiles)
        if len(valid) != len(smiles):
            X = X[valid]; smiles = [smiles[i] for i in valid]; y = y[valid]
        x_ecfp = _fps_to_numpy(fps)

        tr, te = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=args.seed)
        rf = RandomForestClassifier(n_estimators=300, max_depth=3, random_state=args.seed,
                                    class_weight="balanced", n_jobs=1).fit(X[tr], y[tr])
        rf_te = rf.predict_proba(X[te])[:, 1]
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        rf_cv = np.zeros(len(tr))
        for a, b in skf.split(X[tr], y[tr]):
            m = RandomForestClassifier(n_estimators=200, max_depth=3, random_state=args.seed,
                                       class_weight="balanced", n_jobs=1).fit(X[tr][a], y[tr][a])
            rf_cv[b] = m.predict_proba(X[tr][b])[:, 1]

        clf = LogisticRegression(max_iter=300, C=1.0, class_weight="balanced", solver="liblinear").fit(x_ecfp[tr], y[tr])
        ecfp_te = clf.predict_proba(x_ecfp[te])[:, 1]
        ecfp_cv = _lr_cv_predict(x_ecfp[tr], y[tr], folds=5, seed=args.seed)

        _, mu_e, sd_e = zscore(ecfp_cv)
        _, mu_r, sd_r = zscore(rf_cv)
        best = (-1.0, 0.0)
        for alpha in ALPHAS:
            s = (ecfp_cv - mu_e) / (sd_e + 1e-8) + alpha * (rf_cv - mu_r) / (sd_r + 1e-8)
            a = auroc(y[tr], s)
            if a > best[0]:
                best = (a, alpha)
        alpha = best[1]
        fused = (ecfp_te - mu_e) / (sd_e + 1e-8) + alpha * (rf_te - mu_r) / (sd_r + 1e-8)

        records.append({
            "target": target,
            "ecfp_cv_z": (ecfp_cv - mu_e) / (sd_e + 1e-8),
            "rf_cv_z": (rf_cv - mu_r) / (sd_r + 1e-8),
            "y_tr": y[tr],
            "ecfp_te_z": (ecfp_te - mu_e) / (sd_e + 1e-8),
            "rf_te_z": (rf_te - mu_r) / (sd_r + 1e-8),
            "y_te": y[te],
        })
        row = {
            "target": target, "n_train": int(len(tr)), "n_test": int(len(te)),
            "ecfp4_lr": auroc(y[te], ecfp_te),
            "contact_rf": auroc(y[te], rf_te),
            "smina": auroc(y[te], -aff[te]),
            "contact_rerank": auroc(y[te], fused),
            "best_alpha": alpha,
        }
        rows.append(row)
        print(f"[{len(rows)}] {target}: ECFP4={row['ecfp4_lr']:.3f} "
              f"contactRF={row['contact_rf']:.3f} smina={row['smina']:.3f} "
              f"rerank={row['contact_rerank']:.3f} (alpha={alpha})", flush=True)

    if not rows:
        raise SystemExit("no targets")
    # Global fusion: one alpha for all targets, selected on pooled train AUROC.
    best_alpha = (0.0, -1.0)
    for alpha in ALPHAS:
        aucs = []
        for rec in records:
            aucs.append(auroc(rec["y_tr"], rec["ecfp_cv_z"] + alpha * rec["rf_cv_z"]))
        m = float(np.mean(aucs))
        if m > best_alpha[1]:
            best_alpha = (alpha, m)
    g_alpha = best_alpha[0]
    g_test = float(np.mean([
        auroc(rec["y_te"], rec["ecfp_te_z"] + g_alpha * rec["rf_te_z"]) for rec in records
    ]))
    # Global logistic stacker on the two out-of-fold scores.
    from sklearn.linear_model import LogisticRegression as _LR
    Xtr = np.vstack([np.stack([r["ecfp_cv_z"], r["rf_cv_z"]], axis=1) for r in records])
    ytr = np.concatenate([r["y_tr"] for r in records])
    stk = _LR(max_iter=300, C=1.0, class_weight="balanced", solver="liblinear").fit(Xtr, ytr)
    stk_test = float(np.mean([
        auroc(r["y_te"], stk.predict_proba(np.stack([r["ecfp_te_z"], r["rf_te_z"]], axis=1))[:, 1])
        for r in records
    ]))
    means = {k: float(np.mean([r[k] for r in rows])) for k in ("ecfp4_lr", "contact_rf", "smina", "contact_rerank")}
    means["contact_rerank_global"] = g_test
    means["contact_stack"] = stk_test
    payload = {"measured": True, "run_at": datetime.now().isoformat(timespec="seconds"),
               "provenance": "Measured by scripts/dude_contact_probe.py on smina docked poses; contact features + RandomForest; 50/50 split.",
               "n_targets": len(rows), "means": means, "global_alpha": g_alpha, "per_target": rows}
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print("\nMean AUROC:")
    for k, v in means.items(): print(f"  {k:<16} {v:.4f}")


if __name__ == "__main__":
    main()

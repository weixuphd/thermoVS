"""Target-specific M3 adaptation on DUD-E: frozen-feature probe and fusion.

For each target, ETKDG conformers are rigidly placed in the crystal pocket
(PCA-axis alignment), the frozen ThermoInterface refit extracts interface
features, and a target-specific logistic probe is trained on the train half.
This is a fast test of whether pocket context can be adapted per target before
committing to full fine-tuning/docking.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.dude_pocket_rerank import (  # noqa: E402
    align_to_template, auroc, ligand_conformer, parse_mol2_heavy, zscore,
)
from scripts.evaluate import _ecfp4, _fps_to_numpy, _lr_cv_predict, _read_smiles  # noqa: E402
from scripts.prepare_pdbbind_full import keep_closest, parse_pocket_atoms  # noqa: E402
from scripts.train_interface import InterfaceAffinity, collate  # noqa: E402

ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)


@torch.no_grad()
def extract_features(model, items, device, batch_size=16):
    feats = []
    for s in range(0, len(items), batch_size):
        tensors = collate(items[s : s + batch_size])
        tensors = [t.to(device) for t in tensors]
        feats.append(model(*tensors[:6], return_features=True).cpu().numpy())
    return np.concatenate(feats, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/benchmarks/dude")
    ap.add_argument("--receptor-dir", default="data/dude_receptors")
    ap.add_argument("--m3-ckpt", default="results/interface_final/full_s42/final.pt")
    ap.add_argument("--targets", default="aa2ar,abl1,ace,aces,ada")
    ap.add_argument("--n-actives", type=int, default=50)
    ap.add_argument("--n-decoys", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    ap.add_argument("--split-dir", default="results/dude_probe_splits")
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
        af = Path(args.data_dir) / "actives" / f"{target}.smi"
        df = Path(args.data_dir) / "decoys" / f"{target}.smi"
        rec = Path(args.receptor_dir) / target / "receptor.pdb"
        xtal = Path(args.receptor_dir) / target / "crystal_ligand.mol2"
        if not all(p.exists() for p in (af, df, rec, xtal)):
            print(f"[{target}] skipped (missing)")
            continue
        pock = parse_pocket_atoms(rec)
        lig_xtal = parse_mol2_heavy(xtal)
        if pock is None or lig_xtal is None:
            print(f"[{target}] skipped (parse)")
            continue
        keep = keep_closest(pock[2], lig_xtal[1], 700)
        pocket = (pock[0][keep], pock[1][keep], pock[2][keep])

        rng = np.random.default_rng(args.seed)
        act = _read_smiles(af)
        dec = _read_smiles(df)
        act = [act[i] for i in sorted(rng.choice(len(act), min(args.n_actives, len(act)), replace=False))]
        dec = [dec[i] for i in sorted(rng.choice(len(dec), min(args.n_decoys, len(dec)), replace=False))]
        smiles = act + dec
        y = np.array([1] * len(act) + [0] * len(dec))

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
                    "pock_elem": pocket[0],
                    "pock_aa": pocket[1],
                    "pock_coord": pocket[2],
                    "pkd": 0.0,
                }
            )
            keep_idx.append(i)
        if len(items) < 20:
            print(f"[{target}] skipped (conformer failures)")
            continue
        smiles = [smiles[i] for i in keep_idx]
        y = y[keep_idx]
        fps, valid = _ecfp4(smiles)
        if len(valid) != len(smiles):
            items = [items[i] for i in valid]
            smiles = [smiles[i] for i in valid]
            y = y[valid]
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
        probe_tr = probe.predict_proba(feats[tr])[:, 1]
        probe_te = probe.predict_proba(feats[te])[:, 1]
        probe_cv = _lr_cv_predict(feats[tr], y[tr], folds=5, seed=args.seed)

        clf = LogisticRegression(
            max_iter=300, C=1.0, class_weight="balanced", solver="liblinear"
        ).fit(x_ecfp[tr], y[tr])
        ecfp_te = clf.predict_proba(x_ecfp[te])[:, 1]
        ecfp_cv = _lr_cv_predict(x_ecfp[tr], y[tr], folds=5, seed=args.seed)

        _, mu_e, sd_e = zscore(ecfp_cv)
        _, mu_p, sd_p = zscore(probe_cv)
        best = (-1.0, 0.0)
        for alpha in ALPHAS:
            s = (ecfp_cv - mu_e) / (sd_e + 1e-8) + alpha * (probe_cv - mu_p) / (sd_p + 1e-8)
            a = auroc(y[tr], s)
            if a > best[0]:
                best = (a, alpha)
        alpha = best[1]
        fused_te = (ecfp_te - mu_e) / (sd_e + 1e-8) + alpha * (probe_te - mu_p) / (sd_p + 1e-8)

        row = {
            "target": target,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "ecfp4_lr": auroc(y[te], ecfp_te),
            "m3_pkd": auroc(y[te], pkd[te]),
            "m3_probe": auroc(y[te], probe_te),
            "probe_rerank": auroc(y[te], fused_te),
            "best_alpha": alpha,
        }
        rows.append(row)
        print(
            f"[{len(rows)}] {target}: ECFP4={row['ecfp4_lr']:.3f} "
            f"pkd={row['m3_pkd']:.3f} probe={row['m3_probe']:.3f} "
            f"rerank={row['probe_rerank']:.3f} (alpha={alpha})",
            flush=True,
        )

    if not rows:
        raise SystemExit("no targets")
    means = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("ecfp4_lr", "m3_pkd", "m3_probe", "probe_rerank")
    }
    payload = {
        "measured": True,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": (
            "Measured by scripts/dude_m3_probe.py: DUD-E crystal pockets, "
            "PCA-placed ETKDG conformers, frozen ThermoInterface refit features, "
            "target-specific logistic probe; 50/50 split, alpha selected on train."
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

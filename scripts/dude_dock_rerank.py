"""Docking-based pocket-conditioned re-ranking pilot (smina + ThermoInterface).

For a small stratified subset per target:
  1. ETKDG conformers -> SDF
  2. smina docks each molecule into the crystal pocket (autobox = crystal ligand)
  3. ThermoInterface scores the docked pose
  4. ECFP4-LR vs z(ECFP4-LR) + alpha * z(M3 pKd)

Docking is CPU (smina); M3/ChemProp use the GPU. The same subset/split is
written for ChemProp.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.dude_pocket_rerank import (  # noqa: E402
    auroc, ligand_conformer, parse_mol2_heavy, predict_pkd, zscore,
)
from scripts.evaluate import _ecfp4, _fps_to_numpy, _lr_cv_predict, _read_smiles  # noqa: E402
from scripts.prepare_pdbbind_full import (  # noqa: E402
    ELEM_TO_ID, keep_closest, parse_pocket_atoms,
)
from scripts.train_interface import InterfaceAffinity  # noqa: E402

RDLogger.DisableLog("rdApp.*")
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)


def write_conformer_sdf(smiles, labels, path):
    w = Chem.SDWriter(str(path))
    kept = []
    for i, (smi, lab) in enumerate(zip(smiles, labels)):
        conf = ligand_conformer(smi, seed=42 + i)
        if conf is None:
            continue
        lig_elem, lig_coord, lig_bonds = conf
        # Build a molecule with the same heavy-atom graph for SDF writing.
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() != len(lig_elem):
            continue
        conf_obj = Chem.Conformer(mol.GetNumAtoms())
        for j in range(mol.GetNumAtoms()):
            conf_obj.SetAtomPosition(j, lig_coord[j].tolist())
        mol.RemoveAllConformers()
        mol.AddConformer(conf_obj, assignId=True)
        mol.SetProp("_Name", f"{i}:{lab}")
        w.write(mol)
        kept.append(i)
    w.close()
    return kept


def read_docked_poses(path, pocket):
    items, names = [], []
    suppl = Chem.SDMolSupplier(str(path), removeHs=True)
    for mol in suppl:
        if mol is None:
            continue
        name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
        if ":" not in name:
            continue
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
        names.append(name)
    return items, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/benchmarks/dude")
    ap.add_argument("--receptor-dir", default="data/dude_receptors")
    ap.add_argument("--m3-ckpt", default="results/interface_final/full_s42/final.pt")
    ap.add_argument("--smina", default="smina")
    ap.add_argument("--targets", default="aa2ar,abl1")
    ap.add_argument("--n-actives", type=int, default=50)
    ap.add_argument("--n-decoys", type=int, default=50)
    ap.add_argument("--exhaustiveness", type=int, default=1)
    ap.add_argument("--cpu", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    ap.add_argument("--reuse-poses", action="store_true",
                    help="Reuse existing /tmp/dude_dock/<target>_poses.sdf")
    ap.add_argument("--split-dir", default="results/dude_dock_splits")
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
    work = Path("/tmp/dude_dock")
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for target in [t.strip() for t in args.targets.split(",") if t.strip()]:
        af = Path(args.data_dir) / "actives" / f"{target}.smi"
        df = Path(args.data_dir) / "decoys" / f"{target}.smi"
        rec = Path(args.receptor_dir) / target / "receptor.pdb"
        xtal = Path(args.receptor_dir) / target / "crystal_ligand.mol2"
        if not all(p.exists() for p in (af, df, rec, xtal)):
            print(f"[{target}] skipped (missing input)")
            continue
        pock = parse_pocket_atoms(rec)
        lig_xtal = parse_mol2_heavy(xtal)
        if pock is None or lig_xtal is None:
            print(f"[{target}] skipped (pocket parse)")
            continue
        keep = keep_closest(pock[2], lig_xtal[1], 700)
        pocket = (pock[0][keep], pock[1][keep], pock[2][keep])

        rng = np.random.default_rng(args.seed)
        act = _read_smiles(af)
        dec = _read_smiles(df)
        act = [act[i] for i in sorted(rng.choice(len(act), min(args.n_actives, len(act)), replace=False))]
        dec = [dec[i] for i in sorted(rng.choice(len(dec), min(args.n_decoys, len(dec)), replace=False))]
        smiles = act + dec
        labels = [1] * len(act) + [0] * len(dec)
        # Interleave classes so a partial docking run still covers both.
        ai = [i for i, l in enumerate(labels) if l == 1]
        di = [i for i, l in enumerate(labels) if l == 0]
        order = []
        for i in range(max(len(ai), len(di))):
            if i < len(ai):
                order.append(ai[i])
            if i < len(di):
                order.append(di[i])
        smiles = [smiles[i] for i in order]
        labels = [labels[i] for i in order]

        sdf = work / f"{target}_in.sdf"
        kept = write_conformer_sdf(smiles, labels, sdf)
        if len(kept) < 20:
            print(f"[{target}] skipped (conformer failures)")
            continue
        smiles = [smiles[i] for i in kept]
        labels = [labels[i] for i in kept]
        y = np.array(labels)

        poses = work / f"{target}_poses.sdf"
        cmd = [
            args.smina,
            "-r", str(rec),
            "-l", str(sdf),
            "--autobox_ligand", str(xtal),
            "--num_modes", "1",
            "--exhaustiveness", str(args.exhaustiveness),
            "--cpu", str(args.cpu),
            "--seed", str(args.seed),
            "--out", str(poses),
        ]
        if args.reuse_poses and poses.exists() and poses.stat().st_size > 0:
            print(f"[{target}] reusing docked poses {poses}", flush=True)
        else:
            print(f"[{target}] docking {len(smiles)} molecules with smina ...", flush=True)
            with open(work / f"{target}_smina.log", "w") as f:
                r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
            if not poses.exists() or poses.stat().st_size == 0:
                print(f"[{target}] smina failed (rc={r.returncode}, no poses)")
                continue
            if r.returncode != 0:
                print(f"[{target}] smina rc={r.returncode}; using poses")

        items, names = read_docked_poses(poses, pocket)
        if len(items) < 20:
            print(f"[{target}] skipped (dock pose parse)")
            continue
        idx = [int(n.split(":")[0]) for n in names]
        smiles = [smiles[i] for i in idx]
        y = y[idx]
        fps, valid = _ecfp4(smiles)
        items = [items[i] for i in valid]
        smiles = [smiles[i] for i in valid]
        y = y[valid]
        x_ecfp = _fps_to_numpy(fps)

        tr_idx, te_idx = train_test_split(
            np.arange(len(y)), test_size=0.5, stratify=y, random_state=args.seed
        )
        for name, ii in (("train", tr_idx), ("test", te_idx)):
            with open(split_dir / f"{target}_{name}.csv", "w") as f:
                f.write("smiles,target\n")
                for i in ii:
                    f.write(f"{smiles[i]},{int(y[i])}\n")

        lr = LogisticRegression(
            max_iter=200, C=1.0, class_weight="balanced", solver="liblinear"
        ).fit(x_ecfp[tr_idx], y[tr_idx])
        lr_tr = lr.predict_proba(x_ecfp[tr_idx])[:, 1]
        lr_te = lr.predict_proba(x_ecfp[te_idx])[:, 1]
        lr_cv = _lr_cv_predict(x_ecfp[tr_idx], y[tr_idx], folds=5, seed=args.seed)
        pkd = predict_pkd(model, items, args.device)
        pkd_tr, pkd_te = pkd[tr_idx], pkd[te_idx]

        _, mu_lr, sd_lr = zscore(lr_cv)
        _, mu_p, sd_p = zscore(pkd_tr)
        best = (-1.0, 0.0)
        for alpha in ALPHAS:
            s = (lr_cv - mu_lr) / (sd_lr + 1e-8) + alpha * (pkd_tr - mu_p) / (sd_p + 1e-8)
            a = auroc(y[tr_idx], s)
            if a > best[0]:
                best = (a, alpha)
        alpha = best[1]
        rerank = (lr_te - mu_lr) / (sd_lr + 1e-8) + alpha * (
            pkd_te - mu_p
        ) / (sd_p + 1e-8)
        row = {
            "target": target,
            "n": int(len(y)),
            "ecfp4_lr": auroc(y[te_idx], lr_te),
            "pocket_only": auroc(y[te_idx], pkd_te),
            "rerank": auroc(y[te_idx], rerank),
            "best_alpha": alpha,
        }
        rows.append(row)
        print(
            f"[{len(rows)}] {target}: ECFP4={row['ecfp4_lr']:.3f} "
            f"pocket={row['pocket_only']:.3f} rerank={row['rerank']:.3f} "
            f"(alpha={alpha})",
            flush=True,
        )

    if not rows:
        raise SystemExit("no targets completed")
    means = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("ecfp4_lr", "pocket_only", "rerank")
    }
    payload = {
        "measured": True,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": (
            "Measured by scripts/dude_dock_rerank.py: smina docking of ETKDG "
            "conformers into DUD-E crystal pockets, ThermoInterface full-atom "
            "scoring of the docked pose, same 50/50 split for ECFP4-LR and "
            "z-score fusion. Alpha selected on the train half."
        ),
        "m3_checkpoint": args.m3_ckpt,
        "n_targets": len(rows),
        "means": means,
        "per_target": rows,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print("\nMean AUROC:")
    for k, v in means.items():
        print(f"  {k:<12} {v:.4f}")
    print(f"Saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

"""Paired comparison of docked vs PCA-aligned poses for LIT-PCBA re-ranking.

For a balanced subset per target, the same molecules are scored under two pose
modes with identical contact features, classifiers, and splits:

  - pca:    ETKDG conformer rigidly PCA-aligned to the crystal ligand
  - docked: AutoDock Vina pose in the crystal pocket

The paired design isolates pose quality. Docking the full LIT-PCBA benchmark
is infeasible, so this is a balanced-subset estimate. Docking uses AutoDock
Vina 1.2 (smina is not installed in this environment); the two share the
AutoDock engine and receptor box, so Vina is the closest available proxy.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.dude_pocket_rerank import (  # noqa: E402
    align_to_template,
    auroc,
    parse_mol2_heavy,
    zscore,
)
from scripts.evaluate import _ecfp4, _fps_to_numpy, _lr_cv_predict, _read_smiles  # noqa: E402
from scripts.prepare_pdbbind_full import keep_closest, parse_pocket_atoms  # noqa: E402
from thermovs.pipeline.pocket_rerank import (  # noqa: E402
    ELEM_TO_ID,
    contact_features,
)

ALPHAS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
PDBQT_ELEM = {
    "A": "C", "C": "C", "N": "N", "NA": "N", "O": "O", "OA": "O",
    "S": "S", "SA": "S", "P": "P", "F": "F", "Cl": "Cl", "Br": "Br",
    "I": "I", "B": "B", "H": "H", "HD": "H",
}


def _obabel(src, dst, *args):
    cmd = ["obabel", str(src), "-O", str(dst), *args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not Path(dst).exists() or Path(dst).stat().st_size == 0:
        raise RuntimeError(f"obabel failed for {src}: {r.stderr[-300:]}")


def prepare_receptor(mol2: Path, out_dir: Path):
    """Convert the deposited mol2 receptor into PDB and rigid PDBQT."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdb, pdbqt = out_dir / "receptor.pdb", out_dir / "receptor.pdbqt"
    if not pdb.exists():
        _obabel(mol2, pdb)
    if not pdbqt.exists():
        _obabel(mol2, pdbqt, "-xr")
    return pdb, pdbqt


def ligand_with_h(smiles: str, seed: int):
    """Explicit-H ETKDG conformer (same heavy-atom geometry as ligand_conformer)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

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
    return mol


def heavy_atoms(mol):
    elems, coords = [], []
    conf = mol.GetConformer()
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 1:
            continue
        p = conf.GetAtomPosition(a.GetIdx())
        elems.append(ELEM_TO_ID.get(a.GetSymbol(), ELEM_TO_ID["OTHER"]))
        coords.append((p.x, p.y, p.z))
    return np.array(elems, dtype=np.int64), np.array(coords, dtype=np.float32)


def write_sdf(mol, path: Path):
    from rdkit import Chem

    w = Chem.SDWriter(str(path))
    w.write(mol)
    w.close()


def box_from_crystal(coords, pad=8.0, min_size=18.0, max_size=26.0):
    center = coords.mean(axis=0)
    size = np.clip(coords.max(0) - coords.min(0) + pad, min_size, max_size)
    return center, size


def read_pdbqt_pose(path: Path):
    """First Vina model -> (element ids, coords, affinity); H atoms dropped."""
    aff = None
    elems, coords = [], []
    seen_model = False
    for line in open(path):
        if line.startswith("MODEL"):
            if seen_model:
                break
            seen_model = True
            continue
        if line.startswith("ENDMDL"):
            break
        if line.startswith("REMARK VINA RESULT:"):
            aff = float(line.split()[3])
        elif line.startswith("ATOM"):
            typ = line[77:79].strip()
            el = PDBQT_ELEM.get(typ, typ[:1] if typ else "")
            if el == "H":
                continue
            elems.append(ELEM_TO_ID.get(el, ELEM_TO_ID["OTHER"]))
            coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if aff is None or not elems:
        return None
    return np.array(elems, np.int64), np.array(coords, np.float32), aff


def dock_one(vina, rec_pdbqt, lig_pdbqt, out_pdbqt, center, size,
             exhaustiveness, seed):
    cmd = [
        str(vina), "--receptor", str(rec_pdbqt), "--ligand", str(lig_pdbqt),
        "--center_x", f"{center[0]:.3f}", "--center_y", f"{center[1]:.3f}",
        "--center_z", f"{center[2]:.3f}", "--size_x", f"{size[0]:.3f}",
        "--size_y", f"{size[1]:.3f}", "--size_z", f"{size[2]:.3f}",
        "--exhaustiveness", str(exhaustiveness), "--num_modes", "1",
        "--seed", str(seed), "--cpu", "1", "--out", str(out_pdbqt),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not Path(out_pdbqt).exists() or Path(out_pdbqt).stat().st_size == 0:
        raise RuntimeError(r.stderr[-300:] or r.stdout[-300:])
    return out_pdbqt


def oof_rf(X, y, seed, folds=5, trees=200):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold

    oof = np.full(len(y), 0.5)
    if len(np.unique(y)) < 2 or len(y) < folds:
        return oof
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for a, b in skf.split(X, y):
        m = RandomForestClassifier(n_estimators=trees, max_depth=3, random_state=seed,
                                   class_weight="balanced", n_jobs=1).fit(X[a], y[a])
        oof[b] = m.predict_proba(X[b])[:, 1]
    return oof


def rf_test(Xtr, ytr, Xte, seed):
    from sklearn.ensemble import RandomForestClassifier

    m = RandomForestClassifier(n_estimators=300, max_depth=3, random_state=seed,
                               class_weight="balanced", n_jobs=1).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def fuse(ecfp_cv, contact_cv, ecfp_te, contact_te, y_tr):
    _, mu_e, sd_e = zscore(ecfp_cv)
    _, mu_c, sd_c = zscore(contact_cv)
    ecfp_cv_z = (ecfp_cv - mu_e) / (sd_e + 1e-8)
    contact_cv_z = (contact_cv - mu_c) / (sd_c + 1e-8)
    best = (-1.0, 0.0)
    for alpha in ALPHAS:
        a = auroc(y_tr, ecfp_cv_z + alpha * contact_cv_z)
        if a > best[0]:
            best = (a, alpha)
    alpha = best[1]
    fused = (ecfp_te - mu_e) / (sd_e + 1e-8) + alpha * (contact_te - mu_c) / (sd_c + 1e-8)
    return fused, alpha


def evaluate(X_pca, X_dock, X_ecfp, y, repeat_seed):
    """One stratified 50/50 split; identical folds for both pose modes."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    tr, te = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y,
                              random_state=repeat_seed)
    clf = LogisticRegression(max_iter=300, C=1.0, class_weight="balanced",
                             solver="liblinear").fit(X_ecfp[tr], y[tr])
    ecfp_te = clf.predict_proba(X_ecfp[te])[:, 1]
    ecfp_cv = _lr_cv_predict(X_ecfp[tr], y[tr], folds=5, seed=repeat_seed)

    out = {"ecfp4_lr": auroc(y[te], ecfp_te)}
    for name, X in (("pca", X_pca), ("docked", X_dock)):
        contact_te = rf_test(X[tr], y[tr], X[te], repeat_seed)
        contact_cv = oof_rf(X[tr], y[tr], repeat_seed)
        fused_te, alpha = fuse(ecfp_cv, contact_cv, ecfp_te, contact_te, y[tr])
        out[f"contact_{name}"] = auroc(y[te], contact_te)
        out[f"fusion_{name}"] = auroc(y[te], fused_te)
        out[f"alpha_{name}"] = alpha
        out[f"gain_{name}"] = out[f"fusion_{name}"] - out["ecfp4_lr"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/benchmarks/lit_pcba")
    ap.add_argument("--receptor-dir", default="data/lit_pcba_structures")
    ap.add_argument("--work-dir", default="results/litpcba_dock_work")
    ap.add_argument("--targets", default=None,
                    help="comma-separated; default all targets in data-dir")
    ap.add_argument("--n-actives", type=int, default=60)
    ap.add_argument("--n-decoys", type=int, default=60)
    ap.add_argument("--exhaustiveness", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-heavy-atoms", type=int, default=60)
    ap.add_argument("--vina", default="vina")
    ap.add_argument("--reuse-poses", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    if shutil.which(args.vina) is None:
        fallback = "/opt/anaconda3/envs/vina/bin/vina"
        if Path(fallback).exists():
            args.vina = fallback
        else:
            raise SystemExit(f"vina binary not found: {args.vina}")

    targets = (
        [t.strip() for t in args.targets.split(",") if t.strip()]
        if args.targets
        else sorted(p.stem for p in (Path(args.data_dir) / "actives").glob("*.smi"))
    )
    work = Path(args.work_dir)
    rows, per_target = [], []
    t0 = time.time()

    for target in targets:
        af = Path(args.data_dir) / "actives" / f"{target}.smi"
        df = Path(args.data_dir) / "decoys" / f"{target}.smi"
        rec_mol2 = Path(args.receptor_dir) / target / "receptor.mol2"
        xtal = Path(args.receptor_dir) / target / "crystal_ligand.mol2"
        if not all(p.exists() for p in (af, df, rec_mol2, xtal)):
            print(f"[{target}] skipped (missing input)", flush=True)
            continue

        tw = work / target
        lig_dir, pose_dir = tw / "ligands", tw / "poses"
        lig_dir.mkdir(parents=True, exist_ok=True)
        pose_dir.mkdir(parents=True, exist_ok=True)
        rec_pdb, rec_pdbqt = prepare_receptor(rec_mol2, tw)
        pock_elem, pock_aa, pock_coord = parse_pocket_atoms(rec_pdb)
        lig_xtal = parse_mol2_heavy(xtal)
        if pock_elem is None or lig_xtal is None:
            print(f"[{target}] skipped (pocket parse)", flush=True)
            continue
        keep = keep_closest(pock_coord, lig_xtal[1], 700)
        pocket = (pock_elem[keep], pock_aa[keep], pock_coord[keep])
        center, size = box_from_crystal(lig_xtal[1])

        rng = np.random.default_rng(args.seed)
        act = _read_smiles(af)
        dec = _read_smiles(df)
        act = [act[i] for i in sorted(rng.choice(len(act), min(args.n_actives, len(act)), replace=False))]
        dec = [dec[i] for i in sorted(rng.choice(len(dec), min(args.n_decoys, len(dec)), replace=False))]
        smiles = act + dec
        labels = [1] * len(act) + [0] * len(dec)

        # Ligand prep (shared by both pose modes) -----------------------------
        prep = []
        for i, smi in enumerate(smiles):
            if Chem_num_heavy(smi) > args.max_heavy_atoms:
                continue
            mol = ligand_with_h(smi, seed=args.seed + i)
            if mol is None:
                continue
            sdf = lig_dir / f"{i:04d}_{labels[i]}.sdf"
            pdbqt = lig_dir / f"{i:04d}_{labels[i]}.pdbqt"
            if not sdf.exists():
                write_sdf(mol, sdf)
            if not pdbqt.exists():
                _obabel(sdf, pdbqt, "--partialcharge", "gasteiger")
            elems, coords = heavy_atoms(mol)
            prep.append({"i": i, "smiles": smi, "y": labels[i], "mol": mol,
                         "pdbqt": pdbqt, "elems": elems, "coords": coords})
        if len(prep) < 20 or len({p["y"] for p in prep}) < 2:
            print(f"[{target}] skipped (ligand prep)", flush=True)
            continue

        # Docking (parallel single-core Vina processes) -----------------------
        def run(p):
            out = pose_dir / f"{p['i']:04d}.pdbqt"
            try:
                if not (args.reuse_poses and out.exists() and out.stat().st_size > 0):
                    dock_one(args.vina, rec_pdbqt, p["pdbqt"], out, center, size,
                             args.exhaustiveness, args.seed)
                return read_pdbqt_pose(out)
            except Exception as exc:  # one bad molecule should not kill the target
                print(f"[{target}] docking failed for {p['i']}: {exc}", flush=True)
                return None

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            docked = list(ex.map(run, prep))
        n_fail = sum(d is None for d in docked)
        if n_fail:
            print(f"[{target}] {n_fail}/{len(prep)} docking failures", flush=True)

        X_pca, X_dock, X_score, ys, kept_smiles, affs = [], [], [], [], [], []
        for p, d in zip(prep, docked):
            if d is None:
                continue
            elems_d, coords_d, aff = d
            coords_pca = align_to_template(p["coords"], lig_xtal[1])
            X_dock.append(contact_features(elems_d, coords_d, *pocket))
            X_score.append(contact_features(elems_d, coords_d, *pocket).tolist() + [float(-aff)])
            X_pca.append(contact_features(p["elems"], coords_pca, *pocket))
            ys.append(p["y"])
            kept_smiles.append(p["smiles"])
            affs.append(aff)
        if len(ys) < 20:
            print(f"[{target}] skipped (docking failures)", flush=True)
            continue
        X_pca = np.stack(X_pca).astype(np.float32)
        X_dock = np.stack(X_dock).astype(np.float32)
        X_score = np.stack(X_score).astype(np.float32)
        y = np.array(ys, dtype=np.int64)
        affs = np.array(affs)

        fps, valid = _ecfp4(kept_smiles)
        if len(valid) != len(kept_smiles):
            X_pca, X_dock, X_score = X_pca[valid], X_dock[valid], X_score[valid]
            y, affs = y[valid], affs[valid]
        X_ecfp = _fps_to_numpy(fps)

        rep_rows = []
        for r in range(args.repeats):
            rep = evaluate(X_pca, X_dock, X_ecfp, y, repeat_seed=args.seed + r)
            # Contact + docking score (docked only) and raw score AUC.
            from sklearn.model_selection import train_test_split
            tr, te = train_test_split(np.arange(len(y)), test_size=0.5,
                                      stratify=y, random_state=args.seed + r)
            rep["contact_docked_score"] = auroc(
                y[te], rf_test(X_score[tr], y[tr], X_score[te], args.seed + r))
            rep["vina_score"] = auroc(y[te], -affs[te])
            rep["repeat"] = r
            rep_rows.append(rep)

        keys = [k for k in rep_rows[0] if k != "repeat"]
        means = {k: float(np.mean([r[k] for r in rep_rows])) for k in keys}
        sds = {k: float(np.std([r[k] for r in rep_rows])) for k in keys}
        row = {"target": target, "n": int(len(y)), "n_active": int(y.sum()),
               "n_docked": int(len(y)), **{f"{k}_mean": means[k] for k in keys},
               **{f"{k}_sd": sds[k] for k in keys}, "repeats": rep_rows}
        per_target.append(row)
        print(f"[{len(per_target)}] {target} n={len(y)}: "
              f"ECFP4={means['ecfp4_lr']:.3f} "
              f"contact PCA={means['contact_pca']:.3f} dock={means['contact_docked']:.3f} | "
              f"fusion PCA={means['fusion_pca']:.3f} dock={means['fusion_docked']:.3f} "
              f"(gain {means['gain_pca']:+.3f} -> {means['gain_docked']:+.3f})",
              flush=True)

    if not per_target:
        raise SystemExit("no targets completed")

    metric_keys = [k for k in per_target[0] if k.endswith("_mean")]
    agg = {k[:-5]: float(np.mean([r[k] for r in per_target])) for k in metric_keys}
    agg_sd = {k[:-5]: float(np.std([r[k] for r in per_target])) for k in metric_keys}

    # Paired tests across targets (target means are the unit).
    from scipy.stats import wilcoxon
    stats = {}
    for field in ("contact", "fusion", "gain"):
        d = np.array([r[f"{field}_docked_mean"] - r[f"{field}_pca_mean"] for r in per_target])
        stats[f"delta_{field}"] = float(d.mean())
        stats[f"wins_{field}"] = int((d > 0).sum())
        try:
            stats[f"wilcoxon_{field}_p"] = float(wilcoxon(d).pvalue)
        except ValueError:
            stats[f"wilcoxon_{field}_p"] = None
    d_gain = np.array([r["gain_docked_mean"] - r["gain_pca_mean"] for r in per_target])
    stats["delta_gain"] = float(d_gain.mean())
    stats["delta_gain_ci95"] = [float(x) for x in np.percentile(
        [np.mean(np.random.default_rng(s).choice(d_gain, len(d_gain))) for s in range(2000)],
        [2.5, 97.5])]

    payload = {
        "measured": True,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "runtime_min": round((time.time() - t0) / 60.0, 1),
        "backend": "AutoDock Vina 1.2 (smina unavailable)",
        "provenance": ("Measured by scripts/litpcba_dock_compare.py: paired docked-vs-PCA "
                       "poses on balanced LIT-PCBA subsets, identical contact features, "
                       "ECFP4-LR baseline, and repeated stratified splits."),
        "config": {
            "n_actives": args.n_actives, "n_decoys": args.n_decoys,
            "exhaustiveness": args.exhaustiveness, "repeats": args.repeats,
            "max_heavy_atoms": args.max_heavy_atoms, "seed": args.seed,
        },
        "n_targets": len(per_target),
        "means": agg, "sd_across_targets": agg_sd, "paired_stats": stats,
        "per_target": per_target,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print("\nMean over targets (paired, repeats=%d):" % args.repeats)
    for k in ("ecfp4_lr", "contact_pca", "contact_docked", "fusion_pca",
              "fusion_docked", "gain_pca", "gain_docked", "contact_docked_score",
              "vina_score"):
        if k in agg:
            print(f"  {k:<22} {agg[k]:.4f} +/- {agg_sd[k]:.4f}")
    print(f"  delta_fusion (dock - pca) {stats['delta_fusion']:+.4f} "
          f"[{stats['wins_fusion']}/{len(per_target)} wins, p={stats['wilcoxon_fusion_p']}]")


def Chem_num_heavy(smi):
    from rdkit import Chem

    m = Chem.MolFromSmiles(smi)
    return m.GetNumHeavyAtoms() if m is not None else 10**6


if __name__ == "__main__":
    main()

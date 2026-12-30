"""Create identical DUD-E train/test CSVs for ligand-only comparisons.

No 3D conformers: actives + 2000 decoys, ECFP4-valid molecules, stratified
50/50 split. Used by eval_split_baselines.py and run_chemprop_dude.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate import _ecfp4, _read_smiles  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/benchmarks/dude")
    ap.add_argument("--targets", default="aa2ar,abl1,ace,aces,ada,ada17,adrb1,adrb2,akt1,akt2")
    ap.add_argument("--max-decoys", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default="results/dude_splits")
    args = ap.parse_args()

    from sklearn.model_selection import train_test_split

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for target in [t.strip() for t in args.targets.split(",") if t.strip()]:
        af = Path(args.data_dir) / "actives" / f"{target}.smi"
        df = Path(args.data_dir) / "decoys" / f"{target}.smi"
        if not (af.exists() and df.exists()):
            print(f"[{target}] missing")
            continue
        act, dec = _read_smiles(af), _read_smiles(df)
        if len(dec) > args.max_decoys:
            rng = np.random.default_rng(args.seed)
            idx = rng.choice(len(dec), args.max_decoys, replace=False)
            dec = [dec[i] for i in sorted(idx)]
        # Keep only ECFP4-valid molecules so every method sees the same set.
        va = set(_ecfp4(act)[1])
        vd = set(_ecfp4(dec)[1])
        act = [act[i] for i in sorted(va)]
        dec = [dec[i] for i in sorted(vd)]
        smiles = act + dec
        y = np.array([1] * len(act) + [0] * len(dec))
        tr, te = train_test_split(
            np.arange(len(y)), test_size=0.5, stratify=y, random_state=args.seed
        )
        for name, idx in (("train", tr), ("test", te)):
            with open(out / f"{target}_{name}.csv", "w") as f:
                f.write("smiles,target\n")
                for i in idx:
                    f.write(f"{smiles[i]},{int(y[i])}\n")
        print(f"[{target}] train={len(tr)} test={len(te)} actives={len(act)}")


if __name__ == "__main__":
    main()

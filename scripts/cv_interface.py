#!/usr/bin/env python3
"""Multi-seed K-fold cross-validation for ThermoInterface (C-alpha vs full-atom).

The official test split is left untouched; folds are carved out of train+val
ONLY, stratified by pKd (round-robin over pKd-sorted order) so every fold has a
near-identical affinity distribution. Fold assignment is cached to a JSON file
shared by all configs/seeds, so C-alpha and full-atom runs see identical splits
and a paired fold-wise comparison is valid.

Per run it reports the held-out-fold Pearson at the best-val epoch (same
selection protocol as the v3/v5 single-split runs, so numbers are comparable)
and at the final epoch (no selection), plus the official-test Pearson.

Usage:
  python scripts/cv_interface.py --data-dir data/pdbbind --fold 0 --seed 42 \
      --n-folds 5 --folds-json results/interface_cv/folds.json \
      --out-dir results/interface_cv/ca_f0_s42 --device cuda:0
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_interface import (InterfaceAffinity, collate, filter_pocket_cutoff,
                                     pearson, load_split)


def build_folds(data_dir, n_folds, seed, folds_json):
    """pdbid -> fold, stratified by pKd. Cached for reproducibility."""
    p = Path(folds_json)
    if p.exists():
        return json.load(open(p))
    meta = json.load(open(Path(data_dir) / "meta.json"))
    pool = [m for m in meta if m["split"] in ("train", "val")
            and (Path(data_dir) / "complexes" / f"{m['pdbid']}.npz").exists()]
    pkd = np.array([m["pkd"] for m in pool])
    order = np.argsort(pkd, kind="stable")   # low->high pKd
    offset = int(np.random.default_rng(seed).integers(0, n_folds))
    folds = {}
    for rank, i in enumerate(order):         # round-robin -> equal size & pKd spread
        folds[pool[i]["pdbid"]] = (rank + offset) % n_folds
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(folds, open(p, "w"))
    sizes = np.bincount([folds[m["pdbid"]] for m in pool], minlength=n_folds)
    means = [np.mean([m["pkd"] for m in pool if folds[m["pdbid"]] == f]) for f in range(n_folds)]
    print(f"folds built: sizes={sizes.tolist()} pKd_means={[round(x,2) for x in means]}", flush=True)
    return folds


def load_pool(data_dir, folds, fold):
    """Return (train_pdbids, holdout_pdbids) for one fold."""
    meta = json.load(open(Path(data_dir) / "meta.json"))
    tr, ho = [], []
    for m in meta:
        if m["split"] not in ("train", "val"):
            continue
        if not (Path(data_dir) / "complexes" / f"{m['pdbid']}.npz").exists():
            continue
        (ho if folds.get(m["pdbid"]) == fold else tr).append(m["pdbid"])
    return tr, ho


def load_pdbids(data_dir, pdbids):
    from scripts.add_bonds import infer_bonds
    items = []
    for pid in pdbids:
        d = np.load(Path(data_dir) / "complexes" / f"{pid}.npz")
        bonds = d["lig_bonds"] if "lig_bonds" in d.files else infer_bonds(d["lig_elem"], d["lig_coord"])
        it = {"lig_elem": d["lig_elem"], "lig_coord": d["lig_coord"],
              "lig_bonds": bonds, "pock_aa": d["pock_aa"],
              "pock_coord": d["pock_coord"], "pkd": float(d["pkd"])}
        if "pock_elem" in d.files:
            it["pock_elem"] = d["pock_elem"]
        items.append(it)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pdbbind")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds-json", default="results/interface_cv/folds.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--pocket-cutoff", type=float, default=None)
    ap.add_argument("--train-all", action="store_true",
                    help="CV mode: train on the FULL train+val pool with a fixed epoch "
                         "budget (no val selection) and report the official test only. "
                         "Used for the final refit after model selection.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    folds = build_folds(args.data_dir, args.n_folds, 1234, args.folds_json)
    if args.train_all:
        all_ids = [pid for pid, _ in sorted(folds.items())]
        tr_ids, ho_ids = all_ids, []
    else:
        tr_ids, ho_ids = load_pool(args.data_dir, folds, args.fold)
    tr = load_pdbids(args.data_dir, tr_ids)
    ho = load_pdbids(args.data_dir, ho_ids)
    te = load_split(args.data_dir, "test")
    if args.pocket_cutoff:
        tr = filter_pocket_cutoff(tr, args.pocket_cutoff)
        ho = filter_pocket_cutoff(ho, args.pocket_cutoff)
        te = filter_pocket_cutoff(te, args.pocket_cutoff)

    pocket_full = "pock_elem" in tr[0]
    log = {"config": "full" if pocket_full else "ca", "fold": args.fold,
           "seed": args.seed, "n_train": len(tr), "n_holdout": len(ho),
           "n_test": len(te), "batch_size": args.batch_size,
           "pocket_cutoff": args.pocket_cutoff, "curve": []}
    print(f"[f{args.fold} s{args.seed}] {'full' if pocket_full else 'ca'} "
          f"train={len(tr)} holdout={len(ho)} test={len(te)}", flush=True)

    model = InterfaceAffinity(d_model=args.d_model, num_layers=args.num_layers,
                              pocket_full=pocket_full, dropout=args.dropout).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def evaluate(items, batch=32):
        if not items:
            return float("nan"), float("nan")
        model.eval()
        preds, ys = [], []
        with torch.no_grad():
            for s in range(0, len(items), batch):
                b = [items[i] for i in range(s, min(s + batch, len(items)))]
                lig_e, lig_c, lig_b, pe, pa, pc, pkd = [x.to(args.device) for x in collate(b)]
                preds.append(model(lig_e, lig_c, lig_b, pe, pa, pc).cpu()); ys.append(pkd.cpu())
        p, y = torch.cat(preds), torch.cat(ys)
        return pearson(y, p), float(F.mse_loss(p, y))

    t0 = time.time()
    best = {"r": -2.0, "epoch": -1}
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng = np.random.default_rng(args.seed + epoch * 100000)
        order = rng.permutation(len(tr))
        for s in range(0, len(order), args.batch_size):
            b = [tr[i] for i in order[s:s + args.batch_size]]
            lig_e, lig_c, lig_b, pe, pa, pc, pkd = [x.to(args.device) for x in collate(b)]
            opt.zero_grad()
            loss = F.mse_loss(model(lig_e, lig_c, lig_b, pe, pa, pc), pkd)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if args.train_all:
            if epoch % 25 == 0 or epoch == args.epochs:
                r, mse = evaluate(te, batch=32)
                log["curve"].append({"epoch": epoch, "test_pearson": r, "test_mse": mse})
                print(f"  [all s{args.seed}] E{epoch} test_r={r:.4f}", flush=True)
            continue
        r, mse = evaluate(ho)
        log["curve"].append({"epoch": epoch, "holdout_pearson": r, "holdout_mse": mse})
        if r > best["r"]:
            best = {"r": r, "epoch": epoch, "mse": mse}
            torch.save({"model": model.state_dict(), "epoch": epoch}, out / "best.pt")
        if epoch % 25 == 0 or epoch == args.epochs:
            print(f"  [f{args.fold} s{args.seed}] E{epoch} holdout_r={r:.4f}", flush=True)

    if args.train_all:
        torch.save({"model": model.state_dict(), "epoch": args.epochs}, out / "final.pt")
        test_r, test_mse = evaluate(te, batch=32)
        log.update({"test_pearson_final": test_r, "test_mse_final": test_mse,
                    "train_seconds": time.time() - t0})
        json.dump(log, open(out / "result.json", "w"), indent=2)
        print(f"[all s{args.seed}] DONE test_r={test_r:.4f} ({log['train_seconds']:.0f}s)", flush=True)
        return

    # final-epoch metrics (no selection)
    final_r, final_mse = evaluate(ho)
    # best-val-epoch metrics (same protocol as v3/v5)
    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu")["model"])
    best_r, best_mse = evaluate(ho)
    test_r, test_mse = evaluate(te)

    log.update({"best_epoch": best["epoch"], "val_pearson_best": best_r,
                "val_mse_best": best_mse, "val_pearson_last": final_r,
                "val_mse_last": final_mse, "test_pearson_at_best": test_r,
                "test_mse_at_best": test_mse, "train_seconds": time.time() - t0})
    json.dump(log, open(out / "result.json", "w"), indent=2)
    print(f"[f{args.fold} s{args.seed}] DONE val_best={best_r:.4f} val_last={final_r:.4f} "
          f"test_at_best={test_r:.4f} ({log['train_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

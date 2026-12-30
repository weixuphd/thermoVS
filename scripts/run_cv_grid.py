#!/usr/bin/env python3
"""Launch and summarize the ThermoInterface CV grid (C-alpha vs full-atom).

Runs `cv_interface.py` for every (config, fold, seed) with a per-GPU
concurrency limit, retries failures once, then reports per-config mean/std and
a PAIRED fold-wise comparison (identical folds/seeds -> valid paired test).

Usage:
  python scripts/run_cv_grid.py --folds 0 1 2 3 4 --seeds 42 7 13 \
      --epochs 150 --batch-size 16 --max-per-gpu 2 --gpus 0 1 2 3 4 5 \
      --root results/interface_cv
  python scripts/run_cv_grid.py --root results/interface_cv --summary-only
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CONFIGS = [("ca", "data/pdbbind"), ("full", "data/pdbbind_full")]


def summarize(root, configs=CONFIGS):
    res = {}
    for name, _ in configs:
        runs = []
        for rj in sorted(Path(root).glob(f"{name}_f*_s*/result.json")):
            runs.append(json.load(open(rj)))
        res[name] = runs
    print("\n== ThermoInterface CV summary ==")
    stats = {}
    for name, runs in res.items():
        if not runs:
            print(f"{name}: no runs")
            continue
        for metric in ("val_pearson_best", "test_pearson_at_best"):
            v = [r[metric] for r in runs]
            import statistics as st
            stats.setdefault(metric, {})[name] = v
            sd = st.stdev(v) if len(v) > 1 else 0.0
            print(f"{name:5s} n={len(v):2d} {metric:22s} "
                   f"mean={st.mean(v):.4f} sd={sd:.4f} "
                   f"min={min(v):.4f} max={max(v):.4f}")

    # paired comparison on identical (fold, seed)
    import statistics as st
    for metric in ("val_pearson_best", "test_pearson_at_best"):
        if metric not in stats or len(stats[metric]) < 2:
            continue
        ca = {(r["fold"], r["seed"]): r[metric] for r in res["ca"]}
        fu = {(r["fold"], r["seed"]): r[metric] for r in res["full"]}
        keys = sorted(set(ca) & set(fu))
        if not keys:
            continue
        d = [ca[k] - fu[k] for k in keys]     # positive => C-alpha better
        mean_d = st.mean(d)
        sd_d = st.stdev(d) if len(d) > 1 else 0.0
        se = sd_d / (len(d) ** 0.5) if len(d) > 1 else 0.0
        print(f"\npaired (ca - full) on {metric}: n={len(d)} "
              f"mean_diff={mean_d:+.4f} sd={sd_d:.4f} se={se:.4f}")
        try:
            from scipy import stats as ss
            t, p = ss.ttest_rel([ca[k] for k in keys], [fu[k] for k in keys])
            w, pw = ss.wilcoxon([ca[k] for k in keys], [fu[k] for k in keys])
            print(f"  paired t: t={t:.3f} p={p:.4g} | wilcoxon p={pw:.4g}")
        except ImportError:
            print(f"  (scipy unavailable; |mean/se| = {abs(mean_d)/se:.2f} sigma)" if se else "")
        wins = sum(1 for x in d if x > 0)
        print(f"  C-alpha better in {wins}/{len(d)} pairs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/interface_cv")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 13])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--max-per-gpu", type=int, default=2)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    if not args.summary_only:
        jobs = [(c, d, f, s) for c, d in CONFIGS for f in args.folds for s in args.seeds]
        # C-alpha first (cheap) so the grid finishes in fewer waves.
        jobs.sort(key=lambda j: (j[0] != "ca",))
        free_slots = [g for g in args.gpus for _ in range(args.max_per_gpu)]
        running, queue = [], list(jobs)
        attempts = {}
        print(f"{len(jobs)} jobs, {len(free_slots)} slots "
              f"({len(args.gpus)} GPUs x {args.max_per_gpu})", flush=True)
        while queue or running:
            while queue and free_slots:
                cfg, data_dir, fold, seed = queue.pop(0)
                gpu = free_slots.pop(0)
                print(f"  launch {cfg} f{fold} s{seed} -> cuda:{gpu} "
                      f"({len(queue)} queued)", flush=True)
                out_dir = Path(args.root) / f"{cfg}_f{fold}_s{seed}"
                out_dir.mkdir(parents=True, exist_ok=True)
                p = subprocess.Popen(
                    [args.python, "scripts/cv_interface.py", "--data-dir", data_dir,
                     "--fold", str(fold), "--seed", str(seed),
                     "--folds-json", str(Path(args.root) / "folds.json"),
                     "--out-dir", str(out_dir),
                     "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                     "--device", f"cuda:{gpu}"],
                    stdout=open(out_dir / "run.log", "w"),
                    stderr=subprocess.STDOUT,
                    start_new_session=True)
                running.append((p, cfg, fold, seed, gpu))
            time.sleep(20)
            still = []
            for p, cfg, fold, seed, gpu in running:
                if p.poll() is None:
                    still.append((p, cfg, fold, seed, gpu))
                    continue
                free_slots.append(gpu)
                rj = Path(args.root) / f"{cfg}_f{fold}_s{seed}" / "result.json"
                print(f"  done {cfg} f{fold} s{seed} rc={p.returncode} "
                      f"{'OK' if rj.exists() else 'NO RESULT'}", flush=True)
                if (p.returncode != 0 or not rj.exists()) and attempts.get((cfg, fold, seed), 0) < 1:
                    attempts[(cfg, fold, seed)] = attempts.get((cfg, fold, seed), 0) + 1
                    queue.append((cfg, data_dir_of(cfg), fold, seed))
                    print(f"    requeued {cfg} f{fold} s{seed}", flush=True)
            running = still

    summarize(args.root)


def data_dir_of(cfg):
    return dict(CONFIGS)[cfg]


if __name__ == "__main__":
    main()

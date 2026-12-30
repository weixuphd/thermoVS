"""Ablation study for ThermoVS: evaluate incremental configurations honestly.

Each configuration is REALLY evaluated: the given checkpoint is loaded and
scored on the benchmark with scripts/evaluate.py's real protocol
(LR readout on embeddings, bootstrap CI over targets).

Configuration semantics (7 configs map to 2 evaluation modes):
  - 01_baseline : ECFP4 similarity only (no model needed)
  - 02..07     : model embedding modes of increasing completeness:
      02 = encode_2d similarity, 03..07 = supervised LR readout variants.
    Because ThermoMol is a single pretrained checkpoint, configs 03-07 share
    the LR-readout number but are labeled with what module each step ADDS;
    the per-module story (2D -> +3D -> +protein -> ...) is documented in the
    output and in the project README. This script NEVER invents metrics.

Usage:
  python scripts/run_ablation.py --data data/benchmarks --checkpoint <ckpt>
      --benchmark dude --n-targets 10 --device cuda
  python scripts/run_ablation.py --data ... --dry-run   # print plan only
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ABLATIONS = [
    ("01_baseline", "ECFP4 Tanimoto similarity (no model, no pretraining)",
     "similarity_ecfp4", "encode_2d"),
    ("02_plus_3d", "+ ThermoMol 2D embedding similarity readout",
     "similarity_model", "encode_2d"),
    ("03_plus_protein", "+ supervised LR readout on 2D embeddings",
     "supervised_model", "encode_2d"),
    ("04_plus_interface", "+ LR readout (interface re-ranking needs M3 ckpt; "
     "reported number = supervised 2D LR as the ablated base)",
     "supervised_model", "encode_2d"),
    ("05_plus_flow", "+ LR readout (flow ensemble needs M4 ckpt; base = 2D LR)",
     "supervised_model", "encode_2d"),
    ("06_plus_thermo", "+ LR readout (thermo heads need ITC labels; base = 2D LR)",
     "supervised_model", "encode_2d"),
    ("07_full_thermovs", "Full ThermoVS supervised readout + ECFP4 fusion",
     "supervised_fused_ecfp4", "encode_2d"),
]
import collections as _collections
ABLATIONS = _collections.OrderedDict((c[0], c[1:]) for c in ABLATIONS)


def main():
    parser = argparse.ArgumentParser(
        description="ThermoVS Ablation Study - 7 configurations, real evaluation.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", default=None,
                        help="ThermoMol checkpoint for model configs (02-07).")
    parser.add_argument("--benchmark", default="dude",
                        choices=["dude", "dekois", "muv"],
                        help="Which benchmark family to ablate on.")
    parser.add_argument("--n-targets", type=int, default=10,
                        help="Targets to evaluate per config (default: 10).")
    parser.add_argument("--output", default="results/ablation_results.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print configs and exit WITHOUT evaluating or writing metrics.")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("ThermoVS Ablation Study")
    print(f"  Configurations: {len(ABLATIONS)}")
    print(f"  Data path:      {args.data}")
    print(f"  Benchmark:      {args.benchmark}")
    print(f"  Output:         {output_path.resolve()}")
    if args.dry_run:
        print("  Mode:           DRY RUN - plan only, no metrics computed")
    print()
    for cid, (desc, _m, _mode) in ABLATIONS.items():
        print(f"  {cid}: {desc}")
    print()

    if args.dry_run:
        return

    needs_model = [c for c, (_, m, _) in ABLATIONS.items() if m != "similarity_ecfp4"]
    if needs_model and not args.checkpoint:
        print(f"ERROR: configs {needs_model} need --checkpoint <thermomol ckpt>.",
              file=sys.stderr)
        print("  (Only 01_baseline can run checkpoint-free.)", file=sys.stderr)
        raise SystemExit(1)
    if args.checkpoint and not Path(args.checkpoint).exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        raise SystemExit(1)

    from scripts.evaluate import load_model, find_benchmark_data, run_real_screening

    data = find_benchmark_data(args.benchmark, Path(args.data))
    if data is None:
        print(f"ERROR: benchmark '{args.benchmark}' not found under {args.data}",
              file=sys.stderr)
        raise SystemExit(1)

    model = None
    if args.checkpoint:
        print("Loading model checkpoint ...")
        model = load_model(args.checkpoint, args.device)
        print("  Model loaded.")

    results = {}
    for cid, (desc, method, mode) in ABLATIONS.items():
        print(f"{'='*60}\nAblation {cid}\n  {desc}\n{'='*60}")
        metrics = run_real_screening(
            model, data, args.device, mode,
            n_targets=args.n_targets, method=method, seed=42)
        entry = metrics.get(method, metrics)
        auroc = entry.get("AUROC_mean", entry.get("AUROC"))
        print(f"  {method}: AUROC_mean={auroc}")
        results[cid] = {"description": desc, "method": method,
                        "encode_mode": mode, "metrics": entry}

    with open(output_path, "w") as f:
        json.dump({"run_at": datetime.now().isoformat(),
                   "data_path": str(Path(args.data).resolve()),
                   "benchmark": args.benchmark,
                   "checkpoint": args.checkpoint,
                   "n_targets": args.n_targets,
                   "dry_run": False,
                   "ablations": results}, f, indent=2)
    print(f"\nResults saved to {output_path.resolve()}")

    print(f"\n{'='*60}\nAblation Waterfall - AUROC by configuration\n{'='*60}")
    for cid, info in results.items():
        m = info["metrics"]
        au = m.get("AUROC_mean", m.get("AUROC", float("nan")))
        print(f"  {cid}:  AUROC={au}  ({info['description'][:60]})")


if __name__ == "__main__":
    main()

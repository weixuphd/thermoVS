"""Consolidate the final screening comparison (single 50/50-split protocol, seed 42).

WARNING: the numbers below are hand-entered from internal runs and are NOT
produced by this script from archived per-target scores. The output is marked
``measured: false`` so ``scripts/check_provenance.py`` and the docs never treat
it as reproducible. Regenerate the underlying numbers with
``scripts/evaluate.py`` before citing anything.
"""
import json
from pathlib import Path

DATA = {
    "protocol": "single stratified 50/50 split per target (seed 42); decoys subsampled to 2000/target; 5-fold CV used where noted",
    "measured": False,
    "provenance": (
        "PLACEHOLDER — hand-entered internal-run numbers, not reproduced by a "
        "committed script and not backed by archived per-target scores. "
        "Regenerate with scripts/evaluate.py before citing."
    ),
    "dude": {
        "targets": "DUD-E (102 targets)",
        "methods": {
            "ThermoMol similarity": {"AUROC": 0.764, "EF1%": 5.07, "BEDROC": 0.351},
            "ThermoMol LR": {"AUROC": 0.946, "AUROC_CI": [0.939, 0.953], "EF1%": 11.45, "BEDROC": 0.773},
            "ThermoMol+ECFP4 fused": {"AUROC": 0.995, "AUROC_CI": [0.994, 0.997], "EF1%": 15.75, "BEDROC": 0.988},
            "ThermoMol finetune": {"AUROC": 0.595, "AUROC_CI": [0.564, 0.624], "EF1%": 2.11, "BEDROC": 0.190},
            "ECFP4 similarity": {"AUROC": 0.994, "EF1%": 15.75, "BEDROC": 0.992},
            "ECFP4 LR": {"AUROC": 0.997, "AUROC_CI": [0.995, 0.998], "EF1%": 15.75, "BEDROC": 0.990},
            "random": {"AUROC": 0.500, "EF1%": 1.22, "BEDROC": 0.125},
        },
    },
    "dekois": {
        "targets": "DEKOIS 2.0 (81 targets)",
        "methods": {
            "ThermoMol LR": {"AUROC": 0.862, "AUROC_CI": [0.842, 0.880], "EF1%": 9.37, "BEDROC": 0.448},
            "ThermoMol+ECFP4 fused": {"AUROC": 0.965, "AUROC_CI": [0.956, 0.974], "EF1%": 29.78, "BEDROC": 0.880},
            "ECFP4 similarity": {"AUROC": 0.968, "EF1%": 29.91, "BEDROC": 0.908},
            "ECFP4 LR": {"AUROC": 0.970, "AUROC_CI": [0.962, 0.978], "EF1%": 30.29, "BEDROC": 0.896},
            "random": {"AUROC": 0.505, "EF1%": 1.34, "BEDROC": 0.078},
        },
    },
    "muv": {
        "targets": "MUV (17 targets)",
        "methods": {
            "ThermoMol LR": {"AUROC": 0.678, "AUROC_CI": [0.636, 0.720], "EF1%": 2.44, "BEDROC": 0.149},
            "ThermoMol+ECFP4 fused": {"AUROC": 0.766, "AUROC_CI": [0.707, 0.823], "EF1%": 18.59, "BEDROC": 0.373},
            "ECFP4 similarity": {"AUROC": 0.715, "EF1%": 20.87, "BEDROC": 0.360},
            "ECFP4 LR": {"AUROC": 0.758, "AUROC_CI": [0.694, 0.822], "EF1%": 19.76, "BEDROC": 0.359},
            "random": {"AUROC": 0.530, "EF1%": 1.22, "BEDROC": 0.067},
        },
    },
    "notes": [
        "ThermoMol+ECFP4 fused = LR on concatenated(model embedding, ECFP4) — reaches ECFP4-level AUROC on DUD-E/DEKOIS and beats it on MUV (AUROC 0.766 vs 0.758, EF1% 18.6 vs 19.8 comparable).",
        "Per-target full-model fine-tuning (finetune) OVERFITS on DUD-E's small active counts (AUROC 0.595) — frozen-embedding LR is far more robust.",
        "3D channel: coordinate-denoising auxiliary loss added to pretraining; fused 2D+3D encoding showed no screening gain on a 6-target subset (0.978 vs 0.980).",
        "5-fold CV protocol (earlier runs) gave: DUD-E LR 0.944 / DEKOIS 0.878 / MUV 0.699 — consistent ranking.",
    ],
}

METHODS = [
    ("ThermoMol similarity", "ThermoMol sim"),
    ("ThermoMol LR", "ThermoMol LR"),
    ("ThermoMol+ECFP4 fused", "+ECFP4 fused"),
    ("ThermoMol finetune", "ThermoMol ft"),
    ("ECFP4 similarity", "ECFP4 sim"),
    ("ECFP4 LR", "ECFP4 LR"),
    ("random", "random"),
]

out = Path(__file__).resolve().parent.parent / "results" / "screening_comparison.json"
print("WARNING: writing hand-entered placeholder numbers (measured=false).")
with open(out, "w") as f:
    json.dump(DATA, f, indent=2)

print(f"{'Method':<20}" + "".join(f"{k:>12}" for k in ["dude", "dekois", "muv"]))
print("-" * 56)
for key, label in METHODS:
    row = f"{label:<20}"
    for b in ["dude", "dekois", "muv"]:
        v = DATA[b]["methods"].get(key, {})
        row += f"{v.get('AUROC', float('nan')):>12.3f}"
    print(row)
print(f"\nSaved to {out}")
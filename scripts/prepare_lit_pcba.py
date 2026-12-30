"""Convert the official LIT-PCBA tarball layout into ThermoVS benchmark files.

Expected input: an extracted ``full_data`` tree with one directory per target
containing ``actives.smi`` and ``inactives.smi`` (LIT-PCBA uses experimentally
confirmed inactives rather than synthetic decoys; we keep that distinction in
the manifest even though the screening code calls them decoys).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="extracted LIT-PCBA root")
    ap.add_argument("--output", default="data/benchmarks/lit_pcba")
    args = ap.parse_args()

    root = Path(args.input)
    out = Path(args.output)
    (out / "actives").mkdir(parents=True, exist_ok=True)
    (out / "decoys").mkdir(parents=True, exist_ok=True)
    manifest = {}
    for target_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        act = target_dir / "actives.smi"
        inact = target_dir / "inactives.smi"
        if not (act.exists() and inact.exists()):
            continue
        name = target_dir.name
        shutil.copyfile(act, out / "actives" / f"{name}.smi")
        shutil.copyfile(inact, out / "decoys" / f"{name}.smi")
        manifest[name] = {
            "actives": sum(1 for _ in open(act)),
            "inactives": sum(1 for _ in open(inact)),
            "source": str(target_dir),
        }
        print(f"[{name}] actives={manifest[name]['actives']} "
              f"inactives={manifest[name]['inactives']}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(manifest)} targets to {out}")


if __name__ == "__main__":
    main()

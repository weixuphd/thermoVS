#!/usr/bin/env python
"""Audit committed result artifacts for honest provenance labelling.

Every JSON file under ``results/`` is either:

* **measured** -- produced by a committed script from a public dataset. It must
  carry ``"measured": true`` (or a ``run_at`` timestamp plus no placeholder
  marker), or
* **placeholder** -- hand-entered illustrative numbers. It must carry
  ``"measured": false`` *and* a ``provenance`` string explaining how to
  regenerate it.

Anything else fails the audit. This prevents dry-run/demo numbers from being
mistaken for experimental results -- the single most likely way a reviewer or
downstream user is misled by this repository.

Usage
-----
    python scripts/check_provenance.py            # exit 0 if clean, 1 if not
    python scripts/check_provenance.py --verbose
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PLACEHOLDER_MARKERS = (
    "PLACEHOLDER",
    "hand-entered",
    "dry run",
    "illustrative",
    "synthetic",
)

# Artifacts that are not metric tables and need no provenance block.
EXEMPT_NAMES = {"hits.json"}


def classify(path: Path, data: Any) -> tuple[str, list[str]]:
    """Return (verdict, problems) where verdict is 'measured' | 'placeholder' | 'unknown'."""
    problems: list[str] = []

    if isinstance(data, list):
        # Flat export (e.g. a ranked hit list); nothing to audit here.
        return "unknown", ["file is a JSON list, not a provenance-carrying mapping"]

    if not isinstance(data, dict):
        return "unknown", [f"top-level JSON is {type(data).__name__}, expected object"]

    measured = data.get("measured")
    provenance = data.get("provenance")
    blob = json.dumps(data).lower()

    if measured is True:
        if data.get("dry_run") is True:
            problems.append("claims measured=true but dry_run=true")
        return "measured", problems

    looks_placeholder = any(m.lower() in blob for m in PLACEHOLDER_MARKERS)

    if measured is False:
        if not provenance:
            problems.append("measured=false but no 'provenance' explanation")
        return "placeholder", problems

    if looks_placeholder:
        problems.append(
            "contains placeholder/dry-run values but omits explicit 'measured: false'"
        )
        return "placeholder", problems

    problems.append(
        "no 'measured' flag and no placeholder marker -- provenance is ambiguous"
    )
    return "unknown", problems


def audit(results_dir: Path, verbose: bool = False) -> int:
    files = sorted(results_dir.rglob("*.json"))
    if not files:
        print(f"no JSON artifacts under {results_dir}", file=sys.stderr)
        return 1

    failures = 0
    counts = {"measured": 0, "placeholder": 0, "unknown": 0, "exempt": 0}

    for path in files:
        rel = path.relative_to(results_dir)
        if path.name in EXEMPT_NAMES:
            counts["exempt"] += 1
            if verbose:
                print(f"  skip  {rel} (exempt export)")
            continue

        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            print(f"FAIL  {rel}: invalid JSON ({exc})")
            failures += 1
            continue

        verdict, problems = classify(path, data)
        counts[verdict] += 1

        if problems:
            failures += 1
            print(f"FAIL  {rel}: {'; '.join(problems)}")
        elif verbose:
            print(f"  ok    {rel} [{verdict}]")

    print(
        f"\n{len(files)} artifact(s): {counts['measured']} measured, "
        f"{counts['placeholder']} placeholder, {counts['unknown']} unknown, "
        f"{counts['exempt']} exempt"
    )

    if failures:
        print(f"{failures} artifact(s) fail the provenance audit.")
        return 1

    print("provenance audit clean.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results",
        help="directory holding result artifacts (default: <repo>/results)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    return audit(args.results_dir, args.verbose)


if __name__ == "__main__":
    sys.exit(main())

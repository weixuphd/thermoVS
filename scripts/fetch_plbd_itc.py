"""Fetch PLBD compound SMILES + pair dG/dH tables into ITC triplets.

Sources (public, accessed 2026-09-18):
- https://plbd.org/db/main/dbg_int_tsa_all_cas  (intrinsic dG, kJ/mol)
- https://plbd.org/db/main/dbh_int_itc_all_cas  (intrinsic dH, kJ/mol)
- https://plbd.org/db/main/compound/<id>        (SMILES per compound)

Output: data/itc_plbd.tsv with smiles, dG, dH, TdS (kcal/mol),
TdS = dH - dG by the physics identity.

Usage:
    python scripts/fetch_plbd_itc.py --output data/itc_plbd.tsv
"""
import argparse
import re
import time
import urllib.request
from pathlib import Path

KJ_TO_KCAL = 1.0 / 4.184


def get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "ThermoVS/0.1 (research)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def parse_table(html):
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S)
    out = {}
    for r in rows[1:]:
        cells = re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)
        txt = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip() for c in cells]
        if not txt:
            continue
        key = txt[0]
        vals = {}
        for i in range(3, 15):
            if i < len(txt):
                m = re.search(r"(-?\d+\.?\d*)", txt[i].split("]")[-1])
                vals[i] = float(m.group(1)) if m else None
        name = txt[1].replace("Cmpd name", "").strip() if len(txt) > 1 else ""
        # compound id from link
        m = re.search(r"/db/main/compound/(\d+)", r)
        cid = m.group(1) if m else ""
        out[key] = (name, cid, vals)
    return out


def fetch_smiles(cid, cache):
    if cid in cache:
        return cache[cid]
    try:
        html = get(f"https://plbd.org/db/main/compound/{cid}")
        m = re.search(r"SMILES\s+SMILES\s+SMILES\s+(\S+)", re.sub(r"<[^>]+>", " ", html))
        smi = m.group(1).strip() if m else ""
        cache[cid] = smi
        return smi
    except Exception as e:
        print(f"  warn: compound {cid}: {e}")
        return ""


def main():
    ap = argparse.ArgumentParser(description="Fetch PLBD ITC triplets.")
    ap.add_argument("--output", default="data/itc_plbd.tsv")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between compound fetches")
    args = ap.parse_args()

    print("Fetching PLBD dG table ...")
    g = parse_table(get("https://plbd.org/db/main/dbg_int_tsa_all_cas"))
    print(f"  {len(g)} rows")
    print("Fetching PLBD dH table ...")
    h = parse_table(get("https://plbd.org/db/main/dbh_int_itc_all_cas"))
    print(f"  {len(h)} rows")

    cache = {}
    rows = []
    for k in g:
        if k not in h:
            continue
        name, cid, gv = g[k]
        hv = h[k][2]
        if not cid:
            continue
        smi = fetch_smiles(cid, cache)
        if not smi:
            continue
        for i in range(4, 15):
            a, b = gv.get(i), hv.get(i)
            if a is None or b is None:
                continue
            dg, dh = a * KJ_TO_KCAL, b * KJ_TO_KCAL
            rows.append((smi, round(dg, 3), round(dh, 3), round(dh - dg, 3)))
        time.sleep(args.delay)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("smiles\tdG\tdH\tTdS\n")
        for smi, dg, dh, tds in rows:
            f.write(f"{smi}\t{dg}\t{dh}\t{tds}\n")
    print(f"Wrote {len(rows)} PLBD triplets -> {out}")


if __name__ == "__main__":
    main()

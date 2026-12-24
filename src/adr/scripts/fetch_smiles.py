"""Build ``data/drug_smiles.csv`` from the drugs in the graph.

SIDER names drugs by STITCH id, which encodes a PubChem CID, so the structures
come from PubChem's public REST service. The result is cached as a CSV, because
the whole point is that a run should not depend on a web service.

    python -m adr.scripts.fetch_smiles --root data
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from adr.config import DataConfig
from adr.data.graph import DRUG, build_graph
from adr.features import SMILES_FILENAME, pubchem_cids

PUBCHEM_BATCH = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cids}/property/{prop}/JSON"
# PubChem asks for no more than 5 requests a second from one client.
SLEEP_SECONDS = 0.25


def fetch_batch(cids: list[int], prop: str = "CanonicalSMILES") -> dict[int, str]:
    url = PUBCHEM_BATCH.format(cids=",".join(str(c) for c in cids), prop=prop)
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = json.load(response)
    out: dict[int, str] = {}
    for row in payload.get("PropertyTable", {}).get("Properties", []):
        smiles = row.get(prop) or row.get("SMILES") or row.get("ConnectivitySMILES")
        if smiles:
            out[int(row["CID"])] = smiles
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument(
        "--property",
        default="CanonicalSMILES",
        help="PubChem property name; newer deployments call it SMILES",
    )
    args = parser.parse_args(argv)

    graph = build_graph(DataConfig(root=args.root))
    cid_by_drug = pubchem_cids(list(graph.mappings[DRUG]))
    print(f"{len(cid_by_drug)} of {graph.num_nodes(DRUG)} drugs have a parseable PubChem CID")

    target = args.root / SMILES_FILENAME
    done: dict[str, str] = {}
    if target.exists():
        with target.open() as fh:
            done = {row["stitch_flat"]: row["smiles"] for row in csv.DictReader(fh)}
        print(f"{len(done)} already cached in {target}")

    pending = [(drug, cid) for drug, cid in cid_by_drug.items() if drug not in done]
    failures = 0
    for start in range(0, len(pending), args.batch_size):
        chunk = pending[start : start + args.batch_size]
        try:
            smiles_by_cid = fetch_batch([cid for _, cid in chunk], args.property)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            failures += 1
            print(f"[warn] batch at {start} failed: {exc}", file=sys.stderr)
            if failures > 10:
                print("[fail] too many failures, stopping", file=sys.stderr)
                break
            continue
        for drug, cid in chunk:
            smiles = smiles_by_cid.get(cid)
            if smiles:
                done[drug] = smiles
        print(f"[ok  ] {min(start + args.batch_size, len(pending))}/{len(pending)}")
        time.sleep(SLEEP_SECONDS)

    with target.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["stitch_flat", "smiles"])
        writer.writerows(sorted(done.items()))
    print(f"wrote {target} with {len(done)} structures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

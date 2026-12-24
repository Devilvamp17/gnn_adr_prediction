"""Map STITCH drug ids to CTD MeSH chemical ids.

This is the join that makes the graph heterogeneous at all. The side effect
edges identify a drug by its STITCH id (a PubChem CID); CTD identifies the same
molecule by a MeSH id. Without a mapping between the two, the drug-disease and
drug-gene relations attach to drug nodes that have no side effect edges, the
graph falls into disconnected pieces, and the extra relations cannot influence
the prediction even though the model appears to use them.

The mapping goes through PubChem synonyms: CAS registry numbers first, which
are unambiguous, then exact name matches as a fallback. The result is cached in
``data/drug_mesh_map.csv``.

    python -m adr.scripts.map_chemicals --root data
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from adr.config import DataConfig
from adr.data.graph import DRUG, build_graph
from adr.data.loaders import load_ctd_chemicals
from adr.features import pubchem_cids

SYNONYMS_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cids}/synonyms/JSON"
CAS_PATTERN = re.compile(r"^\d{2,7}-\d{2}-\d$")
SLEEP_SECONDS = 0.25
MAP_FILENAME = "drug_mesh_map.csv"


def fetch_synonyms(cids: list[int]) -> dict[int, list[str]]:
    url = SYNONYMS_URL.format(cids=",".join(str(c) for c in cids))
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = json.load(response)
    out: dict[int, list[str]] = {}
    for row in payload.get("InformationList", {}).get("Information", []):
        out[int(row["CID"])] = list(row.get("Synonym", []))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=50)
    args = parser.parse_args(argv)

    graph = build_graph(DataConfig(root=args.root))
    drug_ids = list(graph.mappings[DRUG])
    cid_by_drug = pubchem_cids(drug_ids)
    print(f"{len(cid_by_drug)} of {len(drug_ids)} drugs have a parseable PubChem CID")

    chemicals = load_ctd_chemicals(args.root)
    mesh_by_cas: dict[str, str] = {}
    for mesh_id, cas in zip(chemicals["chemical_id"], chemicals["cas_rn"], strict=True):
        if isinstance(cas, str) and cas:
            mesh_by_cas.setdefault(cas.strip(), str(mesh_id))
    mesh_by_name: dict[str, str] = {}
    for mesh_id, name in zip(chemicals["chemical_id"], chemicals["chemical_name"], strict=True):
        if isinstance(name, str) and name:
            mesh_by_name.setdefault(name.strip().lower(), str(mesh_id))
    print(f"CTD vocabulary: {len(mesh_by_cas)} CAS numbers, {len(mesh_by_name)} names")

    rows: list[tuple[str, str, str]] = []
    pending = list(cid_by_drug.items())
    for start in range(0, len(pending), args.batch_size):
        chunk = pending[start : start + args.batch_size]
        try:
            synonyms = fetch_synonyms([cid for _, cid in chunk])
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            print(f"[warn] batch at {start} failed: {exc}", file=sys.stderr)
            continue
        for drug_id, cid in chunk:
            names = synonyms.get(cid, [])
            match, how = _match(names, mesh_by_cas, mesh_by_name)
            if match:
                rows.append((drug_id, match, how))
        print(f"[ok  ] {min(start + args.batch_size, len(pending))}/{len(pending)}")
        time.sleep(SLEEP_SECONDS)

    target = args.root / MAP_FILENAME
    with target.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["stitch_flat", "mesh_id", "matched_by"])
        writer.writerows(sorted(rows))
    by_cas = sum(1 for _, _, how in rows if how == "cas")
    print(
        f"wrote {target}: {len(rows)} of {len(cid_by_drug)} drugs mapped "
        f"({by_cas} by CAS number, {len(rows) - by_cas} by name)"
    )
    return 0


def _match(
    synonyms: list[str], mesh_by_cas: dict[str, str], mesh_by_name: dict[str, str]
) -> tuple[str | None, str]:
    for synonym in synonyms:
        text = synonym.strip()
        if CAS_PATTERN.match(text) and text in mesh_by_cas:
            return mesh_by_cas[text], "cas"
    for synonym in synonyms:
        key = synonym.strip().lower()
        if key in mesh_by_name:
            return mesh_by_name[key], "name"
    return None, ""


if __name__ == "__main__":
    raise SystemExit(main())

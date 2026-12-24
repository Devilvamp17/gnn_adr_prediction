"""Fetch a structure for every drug in the graph, from UniChem.

PubChem's own REST service refuses requests from shared cloud addresses, so the
structures come from EBI UniChem instead: it is keyed by PubChem CID, which is
what a STITCH id encodes, and it returns a standard InChI. RDKit turns that into
a molecule, so the same call gives both the SMILES used for Morgan fingerprints
and the InChIKey used to extend the MeSH mapping.

The result is cached in ``data/drug_structures.csv``, which is small enough to
commit, so a run never depends on the service being up.

    python -m adr.scripts.fetch_structures --root data
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from adr.config import DataConfig
from adr.data.graph import DRUG, build_graph
from adr.data.loaders import stitch_to_pubchem_cid

UNICHEM_URL = "https://www.ebi.ac.uk/unichem/api/v1/compounds"
PUBCHEM_SOURCE_ID = 22
STRUCTURES_FILENAME = "drug_structures.csv"


def fetch_inchi(cid: int, timeout: int = 60) -> str | None:
    """Standard InChI for one PubChem CID, or None if UniChem does not know it."""
    body = json.dumps({"type": "sourceID", "compound": str(cid), "sourceID": PUBCHEM_SOURCE_ID})
    request = urllib.request.Request(
        UNICHEM_URL,
        data=body.encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    for compound in payload.get("compounds", []):
        inchi = compound.get("inchi", {}).get("inchi")
        if inchi:
            return inchi
    return None


def structure_row(drug_id: str, cid: int) -> tuple[str, str, str, str] | None:
    """``(stitch_id, inchi, inchikey, smiles)`` for one drug."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    try:
        inchi = fetch_inchi(cid)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
        print(f"[warn] {drug_id} (CID {cid}): {exc}", file=sys.stderr)
        return None
    if not inchi:
        return None
    mol = Chem.MolFromInchi(inchi)
    if mol is None:
        return None
    return drug_id, inchi, Chem.MolToInchiKey(mol), Chem.MolToSmiles(mol)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=4, help="parallel requests")
    args = parser.parse_args(argv)

    graph = build_graph(DataConfig(root=args.root))
    drug_ids = list(graph.mappings[DRUG])

    target = args.root / STRUCTURES_FILENAME
    done: dict[str, tuple[str, str, str, str]] = {}
    if target.exists():
        with target.open() as fh:
            for row in csv.DictReader(fh):
                done[row["stitch_flat"]] = (
                    row["stitch_flat"],
                    row["inchi"],
                    row["inchikey"],
                    row["smiles"],
                )
        print(f"{len(done)} structures already cached in {target}")

    pending = [
        (drug_id, cid)
        for drug_id in drug_ids
        if drug_id not in done and (cid := stitch_to_pubchem_cid(drug_id)) is not None
    ]
    print(f"fetching {len(pending)} structures with {args.workers} workers")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(lambda pair: structure_row(*pair), pending), start=1):
            if row:
                done[row[0]] = row
            if i % 50 == 0:
                print(f"[ok  ] {i}/{len(pending)}, {len(done)} structures so far")

    with target.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["stitch_flat", "inchi", "inchikey", "smiles"])
        writer.writerows(row for _, row in sorted(done.items()))
    print(f"wrote {target}: {len(done)} of {len(drug_ids)} drugs have a structure")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

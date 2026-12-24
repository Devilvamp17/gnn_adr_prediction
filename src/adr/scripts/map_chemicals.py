"""Map STITCH drug ids to CTD MeSH chemical ids.

This is the join that makes the graph heterogeneous at all. The side-effect
edges identify a drug by its STITCH id (which encodes a PubChem CID); CTD
identifies the same molecule by a MeSH id. Without a mapping between the two,
the drug-disease and drug-gene relations attach to drug nodes that have no
side-effect edges, the graph falls into disconnected pieces, and the extra
relations cannot influence the prediction even though the model appears to use
them.

CTD's own chemical vocabulary carries a PubChem CID for most entries, so the
mapping needs no web service: it is a join between two files already on disk.
The result is cached in ``data/drug_mesh_map.csv``.

    python -m adr.scripts.map_chemicals --root data
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

from adr.config import DataConfig
from adr.data.graph import DRUG, build_graph
from adr.data.loaders import load_ctd_chemicals, stitch_to_pubchem_cid

MAP_FILENAME = "drug_mesh_map.csv"


def build_mapping(
    drug_ids: list[str],
    chemicals: pd.DataFrame,
    inchikey_by_drug: dict[str, str] | None = None,
) -> list[tuple[str, str, str]]:
    """Return ``(stitch_id, mesh_id, matched_by)`` for every drug that maps.

    The PubChem CID in CTD's vocabulary is the primary key. An InChIKey
    fallback catches the drugs whose STITCH id names a stereoisomer or a salt
    that CTD files under a different CID.
    """
    mesh_by_cid: dict[int, str] = {}
    for mesh_id, cid in zip(chemicals["chemical_id"], chemicals["pubchem_cid"], strict=True):
        if pd.notna(cid):
            mesh_by_cid.setdefault(int(cid), str(mesh_id))

    mesh_by_inchikey: dict[str, str] = {}
    mesh_by_skeleton: dict[str, str] = {}
    if inchikey_by_drug:
        for mesh_id, key in zip(chemicals["chemical_id"], chemicals["inchikey"], strict=True):
            if isinstance(key, str) and key:
                text = key.replace("InChIKey=", "").strip()
                mesh_by_inchikey.setdefault(text, str(mesh_id))
                # The first block alone ignores stereochemistry and salt form,
                # which is what makes it a useful second pass.
                mesh_by_skeleton.setdefault(text.split("-")[0], str(mesh_id))

    rows: list[tuple[str, str, str]] = []
    for drug_id in drug_ids:
        cid = stitch_to_pubchem_cid(drug_id)
        mesh_id = mesh_by_cid.get(cid) if cid is not None else None
        if mesh_id:
            rows.append((str(drug_id), mesh_id, "pubchem_cid"))
            continue
        key = (inchikey_by_drug or {}).get(str(drug_id))
        if not key:
            continue
        mesh_id = mesh_by_inchikey.get(key)
        if mesh_id:
            rows.append((str(drug_id), mesh_id, "inchikey"))
            continue
        mesh_id = mesh_by_skeleton.get(key.split("-")[0])
        if mesh_id:
            rows.append((str(drug_id), mesh_id, "inchikey_skeleton"))
    return rows


def load_inchikeys(root: Path) -> dict[str, str]:
    path = Path(root) / "drug_structures.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path).dropna(subset=["inchikey"])
    return dict(zip(frame["stitch_flat"].astype(str), frame["inchikey"].astype(str), strict=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args(argv)

    graph = build_graph(DataConfig(root=args.root))
    drug_ids = list(graph.mappings[DRUG])
    chemicals = load_ctd_chemicals(args.root)
    print(
        f"{len(drug_ids)} drugs in the graph, "
        f"{int(chemicals['pubchem_cid'].notna().sum())} CTD chemicals carry a PubChem CID"
    )

    inchikey_by_drug = load_inchikeys(args.root)
    rows = build_mapping(drug_ids, chemicals, inchikey_by_drug)
    by_kind: dict[str, int] = {}
    for _, _, how in rows:
        by_kind[how] = by_kind.get(how, 0) + 1
    print(f"matched by: {by_kind}")
    target = args.root / MAP_FILENAME
    with target.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["stitch_flat", "mesh_id", "matched_by"])
        writer.writerows(sorted(rows))
    print(f"wrote {target}: {len(rows)} of {len(drug_ids)} drugs mapped")
    if len(rows) < len(drug_ids) / 2:
        print(
            "warning: fewer than half the drugs mapped. A STITCH stereo id "
            "(CID0...) can name a stereoisomer that CTD files under its parent "
            "compound; those would need a fallback through InChIKey."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Readers for the raw SIDER and CTD files.

The column names are fixed by the upstream files, which ship without a header
row (SIDER) or with a commented one (CTD), so they are declared here once
instead of being re-typed in every notebook.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import pandas as pd

SIDER_SE_COLUMNS = [
    "stitch_flat",
    "stitch_stereo",
    "umls_concept_id",
    "meddra_type",
    "meddra_concept_id",
    "side_effect_name",
]

#: Fallbacks, used only if a CTD file ever ships without its "# Fields:" line.
CTD_CHEM_DISEASE_COLUMNS = [
    "chemical_name",
    "chemical_id",
    "cas_rn",
    "disease_name",
    "disease_id",
    "direct_evidence",
    "organism_terms",
    "inference_gene_symbol",
    "inference_score",
    "omim_ids",
    "pubmed_ids",
]

CTD_CHEM_GENE_COLUMNS = [
    "chemical_name",
    "chemical_id",
    "cas_rn",
    "gene_symbol",
    "gene_id",
    "gene_forms",
    "organism",
    "organism_id",
    "interaction",
    "interaction_actions",
    "pubmed_ids",
]


def ctd_field_names(path: Path, fallback: list[str]) -> list[str]:
    """Read the column names from a CTD file's own ``# Fields:`` comment.

    CTD adds columns between releases without warning: ``OrganismTerms``
    appeared in the chemical-disease report after the original notebooks were
    written. Passing a hard-coded list that is one name short does not raise -
    pandas quietly turns the surplus leading column into an index, so every
    column shifts and the chemical ids end up holding CAS numbers. Reading the
    names from the file is the only way to notice.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        previous = ""
        for line in fh:
            if not line.startswith("#"):
                break
            text = line.lstrip("#").strip()
            if previous.lower().startswith("fields") and text:
                return [_snake(name) for name in text.split(",")]
            previous = text
    return list(fallback)


def _snake(name: str) -> str:
    out = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name.strip())
    return out.replace("-", "_").replace(" ", "_").lower()


def _read_ctd(path: Path, fallback: list[str]) -> pd.DataFrame:
    """Read a CTD report, checking its shape against the expected columns."""
    declared = ctd_field_names(path, fallback)
    if len(declared) == len(fallback):
        names = fallback
    else:
        # CTD has added or dropped a column since this code was written. Going
        # by the file keeps the data aligned, even if the names then differ from
        # the ones the rest of the module uses.
        print(
            f"warning: {path.name} declares {len(declared)} columns, expected "
            f"{len(fallback)}; using the names from the file: {declared}"
        )
        names = declared
    return pd.read_csv(path, comment="#", header=None, names=names, low_memory=False)


def _resolve(root: Path, *names: str) -> Path:
    """Return the first of ``names`` that exists under ``root``.

    Both the plain and the gzipped name are accepted, because the upstream
    servers hand out ``.gz`` while people often decompress before saving.
    """
    for name in names:
        candidate = root / name
        if candidate.exists():
            return candidate
    tried = ", ".join(str(root / n) for n in names)
    raise FileNotFoundError(
        f"none of these files exist: {tried}. Run `python -m adr.data.download --root {root}`."
    )


def load_side_effects(root: Path) -> pd.DataFrame:
    """Drug-side effect pairs, from whichever source is present.

    Prefers the Decagon edge list, because SIDER's own server is offline; falls
    back to SIDER's ``meddra_all_se.tsv`` when someone has it locally.
    """
    decagon = root / "ChSe-Decagon_monopharmacy.csv.gz"
    if not decagon.exists():
        decagon = root / "ChSe-Decagon_monopharmacy.csv"
    if decagon.exists():
        return load_decagon_side_effects(decagon)
    return load_sider_side_effects(root)


def load_decagon_side_effects(path: Path) -> pd.DataFrame:
    """Read ``ChSe-Decagon_monopharmacy.csv(.gz)``.

    The file has a commented header and three columns: STITCH id, UMLS CUI and
    the side effect's name. Column names are normalised to the SIDER ones so
    the rest of the pipeline does not care which source it got.
    """
    frame = pd.read_csv(
        path,
        comment="#",
        header=None,
        names=["stitch_flat", "meddra_concept_id", "side_effect_name"],
    )
    frame = frame.dropna(subset=["stitch_flat", "meddra_concept_id"])
    return frame.drop_duplicates(subset=["stitch_flat", "meddra_concept_id"])


def load_sider_side_effects(root: Path, preferred_term_only: bool = True) -> pd.DataFrame:
    """Drug-side effect pairs.

    ``preferred_term_only`` keeps one row per (drug, side effect) at the MedDRA
    preferred-term level. SIDER lists both lowest-level terms (LLT) and
    preferred terms (PT); keeping both double counts the same reaction and
    inflates the edge count.
    """
    path = _resolve(root, "meddra_all_se.tsv", "meddra_all_se.tsv.gz")
    df = pd.read_csv(path, sep="\t", header=None, names=SIDER_SE_COLUMNS)
    df = df.dropna(subset=["stitch_flat", "meddra_concept_id", "meddra_type"])
    if preferred_term_only:
        df = df[df["meddra_type"].str.upper() == "PT"]
    columns = ["stitch_flat", "meddra_concept_id", "side_effect_name"]
    return df[columns].drop_duplicates(subset=["stitch_flat", "meddra_concept_id"])


def load_drug_names(root: Path) -> pd.DataFrame:
    path = _resolve(root, "drug_names.tsv", "drug_names.tsv.gz")
    return pd.read_csv(path, sep="\t", header=None, names=["stitch_flat", "drug_name"])


def load_ctd_chem_disease(root: Path, direct_evidence_only: bool = False) -> pd.DataFrame:
    path = _resolve(root, "CTD_chemicals_diseases.csv.gz", "CTD_chemicals_diseases.csv")
    df = _read_ctd(path, CTD_CHEM_DISEASE_COLUMNS)
    df = df.dropna(subset=["chemical_id", "disease_id"])
    if direct_evidence_only:
        df = df[df["direct_evidence"].notna()]
    return df[["chemical_id", "disease_id", "inference_score"]].drop_duplicates(
        subset=["chemical_id", "disease_id"]
    )


def load_ctd_chem_gene(root: Path, human_only: bool = True) -> pd.DataFrame:
    path = _resolve(root, "CTD_chem_gene_ixns.csv.gz", "CTD_chem_gene_ixns.csv")
    df = _read_ctd(path, CTD_CHEM_GENE_COLUMNS)
    df = df.dropna(subset=["chemical_id", "gene_id"])
    if human_only:
        df = df[df["organism_id"] == 9606]
    df["gene_id"] = df["gene_id"].astype("int64").astype(str)
    return df[["chemical_id", "gene_id", "interaction_actions"]].drop_duplicates(
        subset=["chemical_id", "gene_id"]
    )


CTD_CHEMICALS_COLUMNS = [
    "chemical_name",
    "chemical_id",
    "cas_rn",
    "pubchem_cid",
    "pubchem_sid",
    "dtxsid",
    "inchikey",
    "definition",
    "parent_ids",
    "tree_numbers",
    "parent_tree_numbers",
    "mesh_synonyms",
    "ctd_curated_synonyms",
]


def load_ctd_chemicals(root: Path) -> pd.DataFrame:
    """CTD chemical vocabulary.

    The vocabulary carries a PubChem CID for most entries, which is the same
    identifier STITCH encodes, so the MeSH <-> STITCH mapping can be built from
    these files alone with no web service involved. ``chemical_id`` is returned
    without the ``MESH:`` prefix, matching the relation files, and
    ``pubchem_cid`` as a nullable integer rather than the raw ``CID:2244``.
    """
    path = _resolve(root, "CTD_chemicals.csv.gz", "CTD_chemicals.csv")
    df = _read_ctd(path, CTD_CHEMICALS_COLUMNS)
    df["chemical_id"] = df["chemical_id"].astype(str).str.replace("MESH:", "", regex=False)
    df["pubchem_cid"] = pd.to_numeric(
        df["pubchem_cid"].astype(str).str.replace("CID:", "", regex=False),
        errors="coerce",
    ).astype("Int64")
    return df


def stitch_to_pubchem_cid(stitch_id: str) -> int | None:
    """Map a STITCH flat compound id (``CID100000085``) to a PubChem CID.

    STITCH encodes the CID in the digits after the first, with flat compounds
    prefixed ``CID1`` and stereo compounds ``CID0``.
    """
    text = str(stitch_id).strip()
    if not text.upper().startswith("CID") or not text[3:].isdigit():
        return None
    return int(text[4:]) if len(text) > 4 else int(text[3:])

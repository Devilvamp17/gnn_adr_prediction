"""Readers for the raw SIDER and CTD files.

The column names are fixed by the upstream files, which ship without a header
row (SIDER) or with a commented one (CTD), so they are declared here once
instead of being re-typed in every notebook.
"""

from __future__ import annotations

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

CTD_CHEM_DISEASE_COLUMNS = [
    "chemical_name",
    "chemical_id",
    "cas_rn",
    "disease_name",
    "disease_id",
    "direct_evidence",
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
    df = pd.read_csv(
        path,
        comment="#",
        header=None,
        names=CTD_CHEM_DISEASE_COLUMNS,
        low_memory=False,
    )
    df = df.dropna(subset=["chemical_id", "disease_id"])
    if direct_evidence_only:
        df = df[df["direct_evidence"].notna()]
    return df[["chemical_id", "disease_id", "inference_score"]].drop_duplicates(
        subset=["chemical_id", "disease_id"]
    )


def load_ctd_chem_gene(root: Path, human_only: bool = True) -> pd.DataFrame:
    path = _resolve(root, "CTD_chem_gene_ixns.csv.gz", "CTD_chem_gene_ixns.csv")
    df = pd.read_csv(
        path,
        comment="#",
        header=None,
        names=CTD_CHEM_GENE_COLUMNS,
        low_memory=False,
    )
    df = df.dropna(subset=["chemical_id", "gene_id"])
    if human_only:
        df = df[df["organism_id"] == 9606]
    df["gene_id"] = df["gene_id"].astype("int64").astype(str)
    return df[["chemical_id", "gene_id", "interaction_actions"]].drop_duplicates(
        subset=["chemical_id", "gene_id"]
    )


def load_ctd_chemicals(root: Path) -> pd.DataFrame:
    """CTD chemical vocabulary, used to map MeSH ids to CAS numbers and names."""
    path = _resolve(root, "CTD_chemicals.csv.gz", "CTD_chemicals.csv")
    df = pd.read_csv(path, comment="#", header=None, low_memory=False)
    df = df.iloc[:, :4]
    df.columns = ["chemical_name", "chemical_id", "cas_rn", "definition"]
    df["chemical_id"] = df["chemical_id"].astype(str).str.replace("MESH:", "", regex=False)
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

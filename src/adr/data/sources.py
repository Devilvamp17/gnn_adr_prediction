"""The public files this project is built from.

Every source here is downloadable without a licence request, so a reader of the
paper can reproduce the dataset from scratch. DrugBank is deliberately absent:
it needs an academic licence that not every reader can obtain.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    key: str
    filename: str
    url: str
    description: str
    #: Extra note shown to the user, e.g. a manual step or a licence reminder.
    note: str = ""


SOURCES: dict[str, Source] = {
    "decagon_se": Source(
        key="decagon_se",
        filename="ChSe-Decagon_monopharmacy.csv.gz",
        url=(
            "https://snap.stanford.edu/biodata/datasets/10018/files/"
            "ChSe-Decagon_monopharmacy.csv.gz"
        ),
        description=(
            "Drug-side effect pairs: 640 drugs, 10,185 side effects, 174,978 "
            "edges, keyed by STITCH id and UMLS CUI. This is the supervision "
            "signal the project trains on."
        ),
        note=(
            "Used in place of SIDER's own download, whose server "
            "(sideeffects.embl.de) does not resolve. Cite Zitnik et al. 2018, "
            "Tatonetti et al. 2012 and Kuhn et al. 2016 together, since the "
            "file pools label-derived and FAERS-derived associations."
        ),
    ),
    "ctd_chem_disease": Source(
        key="ctd_chem_disease",
        filename="CTD_chemicals_diseases.csv.gz",
        url="https://ctdbase.org/reports/CTD_chemicals_diseases.csv.gz",
        description="CTD chemical-disease associations.",
    ),
    "ctd_chem_gene": Source(
        key="ctd_chem_gene",
        filename="CTD_chem_gene_ixns.csv.gz",
        url="https://ctdbase.org/reports/CTD_chem_gene_ixns.csv.gz",
        description="CTD chemical-gene interactions.",
    ),
    "ctd_chemicals": Source(
        key="ctd_chemicals",
        filename="CTD_chemicals.csv.gz",
        url="https://ctdbase.org/reports/CTD_chemicals.csv.gz",
        description="CTD chemical vocabulary (MeSH ids, CAS, drug classes).",
    ),
    "ctd_genes": Source(
        key="ctd_genes",
        filename="CTD_genes.csv.gz",
        url="https://ctdbase.org/reports/CTD_genes.csv.gz",
        description="CTD gene vocabulary.",
    ),
}

#: SIDER's own files, kept for the record. The EMBL host has been unreachable
#: since at least December 2026, so :data:`SOURCES` uses the Decagon edge list
#: instead; if the host comes back these can be downloaded with
#: ``python -m adr.data.download --sider``.
SIDER_SOURCES: dict[str, Source] = {
    "sider_se": Source(
        key="sider_se",
        filename="meddra_all_se.tsv.gz",
        url="http://sideeffects.embl.de/media/download/meddra_all_se.tsv.gz",
        description="SIDER drug-side effect pairs, MedDRA coded.",
        note="Host currently offline.",
    ),
    "sider_names": Source(
        key="sider_names",
        filename="drug_names.tsv",
        url="http://sideeffects.embl.de/media/download/drug_names.tsv",
        description="STITCH compound id to drug name.",
        note="Host currently offline.",
    ),
}

#: Sources used by the patient-conditioned part of the project. FAERS is
#: distributed as one zip per quarter; the loader expects the extracted ASCII
#: files (DEMO, DRUG, REAC) under ``data/faers/<quarter>/``.
PATIENT_SOURCES: dict[str, Source] = {
    "faers": Source(
        key="faers",
        filename="faers_ascii_2024q1.zip",
        url=(
            "https://fis.fda.gov/content/Exports/faers_ascii_2024q1.zip"
        ),
        description=(
            "FDA Adverse Event Reporting System, one quarter. Each report "
            "carries patient age, sex and weight, which is what lets the "
            "patient-conditioned model be evaluated rather than only asserted."
        ),
        note=(
            "FAERS reports are spontaneous and unverified: they support "
            "relative signal comparisons between patient strata, not incidence "
            "rates or causal claims. Say so in the paper."
        ),
    ),
}

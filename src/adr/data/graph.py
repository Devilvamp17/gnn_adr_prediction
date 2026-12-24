"""Build the heterogeneous graph from the raw tables.

Node types: ``drug``, ``side_effect``, ``disease``, ``gene``.
Edge types: ``drug -causes-> side_effect``, ``drug -associates-> disease``,
``drug -interacts-> gene`` and the reverse of each.

The reverse of the supervised relation (``side_effect -is_caused_by-> drug``)
is created here but is *not* added to the training graph by
:func:`adr.splits.split_edges`; see that module for why.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from adr.config import DataConfig
from adr.data.loaders import (
    load_ctd_chem_disease,
    load_ctd_chem_gene,
    load_drug_names,
    load_side_effects,
)

DRUG = "drug"
SIDE_EFFECT = "side_effect"
DISEASE = "disease"
GENE = "gene"

CAUSES = (DRUG, "causes", SIDE_EFFECT)
CAUSED_BY = (SIDE_EFFECT, "is_caused_by", DRUG)
ASSOCIATES = (DRUG, "associates", DISEASE)
ASSOCIATED_WITH = (DISEASE, "is_associated_with", DRUG)
INTERACTS = (DRUG, "interacts", GENE)
INTERACTED_BY = (GENE, "is_interacted_by", DRUG)


@dataclass
class GraphBundle:
    """Index maps and edge lists, free of any torch dependency.

    Keeping the graph as plain arrays makes it easy to test, to cache and to
    hand to a non-GNN baseline.
    """

    #: node id (source identifier) -> contiguous index, per node type
    mappings: dict[str, dict[str, int]]
    #: edge type -> (2, num_edges) int64 array
    edges: dict[tuple[str, str, str], np.ndarray]
    #: human readable labels, per node type, aligned with the index
    labels: dict[str, list[str]] = field(default_factory=dict)

    def num_nodes(self, node_type: str) -> int:
        return len(self.mappings[node_type])

    def summary(self) -> str:
        lines = [
            f"{node_type}: {len(mapping)} nodes" for node_type, mapping in self.mappings.items()
        ]
        lines += [
            f"{'-'.join(edge_type)}: {array.shape[1]} edges"
            for edge_type, array in self.edges.items()
        ]
        return "\n".join(lines)


def _index(values) -> dict[str, int]:
    return {value: i for i, value in enumerate(values)}


def _to_edge_array(
    frame: pd.DataFrame,
    src_column: str,
    dst_column: str,
    src_map: dict[str, int],
    dst_map: dict[str, int],
) -> np.ndarray:
    """Vectorised id -> index translation, dropping rows outside the maps."""
    src = frame[src_column].map(src_map)
    dst = frame[dst_column].map(dst_map)
    keep = src.notna() & dst.notna()
    if not keep.any():
        return np.zeros((2, 0), dtype=np.int64)
    return np.stack(
        [src[keep].to_numpy(dtype=np.int64), dst[keep].to_numpy(dtype=np.int64)]
    )


def build_graph(config: DataConfig, root: Path | None = None, seed: int = 0) -> GraphBundle:
    """Load the raw files and assemble :class:`GraphBundle`."""
    root = Path(root or config.root)
    rng = np.random.default_rng(seed)

    sider = load_side_effects(root)
    chem_disease = load_ctd_chem_disease(root, config.ctd_direct_evidence_only)
    chem_gene = load_ctd_chem_gene(root, config.ctd_human_genes_only)

    # Only drugs that carry at least one side effect can take part in the
    # supervised task, so the drug vocabulary starts from SIDER.
    drug_ids = pd.Index(sider["stitch_flat"].unique())

    if config.drug_sample_fraction < 1.0:
        size = max(1, int(len(drug_ids) * config.drug_sample_fraction))
        drug_ids = pd.Index(rng.choice(drug_ids.to_numpy(), size=size, replace=False))

    sider = sider[sider["stitch_flat"].isin(drug_ids)]
    sider = _prune_by_degree(
        sider,
        "stitch_flat",
        "meddra_concept_id",
        min_src_degree=config.min_drug_degree,
        min_dst_degree=config.min_side_effect_degree,
    )
    drug_ids = pd.Index(sider["stitch_flat"].unique())

    drug_map = _index(drug_ids)
    se_ids = pd.Index(sider["meddra_concept_id"].unique())
    se_map = _index(se_ids)

    # CTD identifies chemicals by MeSH id, the side effect file by STITCH id.
    # Without the mapping built by `python -m adr.scripts.map_chemicals` the two
    # namespaces never meet: the CTD edges would hang off drug nodes that carry
    # no side effect edges, the graph would fall into disconnected pieces, and
    # the disease and gene relations could not affect the prediction at all.
    stitch_by_mesh = load_mesh_to_stitch(root)
    if stitch_by_mesh:
        chem_disease = chem_disease.assign(
            chemical_id=chem_disease["chemical_id"].map(stitch_by_mesh)
        ).dropna(subset=["chemical_id"])
        chem_gene = chem_gene.assign(
            chemical_id=chem_gene["chemical_id"].map(stitch_by_mesh)
        ).dropna(subset=["chemical_id"])
    chem_disease = chem_disease[chem_disease["chemical_id"].isin(drug_map)]
    chem_gene = chem_gene[chem_gene["chemical_id"].isin(drug_map)]
    if not stitch_by_mesh and (len(chem_disease) == 0 or len(chem_gene) == 0):
        print(
            "warning: no MeSH->STITCH mapping found, so the drug-disease and "
            "drug-gene relations are empty. Run "
            "`python -m adr.scripts.map_chemicals --root "
            f"{root}` to build it."
        )

    disease_map = _index(pd.Index(chem_disease["disease_id"].unique()))
    gene_map = _index(pd.Index(chem_gene["gene_id"].unique()))

    causes = _to_edge_array(sider, "stitch_flat", "meddra_concept_id", drug_map, se_map)
    associates = _to_edge_array(chem_disease, "chemical_id", "disease_id", drug_map, disease_map)
    interacts = _to_edge_array(chem_gene, "chemical_id", "gene_id", drug_map, gene_map)

    edges = {
        CAUSES: causes,
        CAUSED_BY: causes[::-1].copy(),
        ASSOCIATES: associates,
        ASSOCIATED_WITH: associates[::-1].copy(),
        INTERACTS: interacts,
        INTERACTED_BY: interacts[::-1].copy(),
    }

    labels = {
        SIDE_EFFECT: _label_list(sider, "meddra_concept_id", "side_effect_name", se_map),
        DRUG: _drug_labels(root, drug_map),
    }

    return GraphBundle(
        mappings={DRUG: drug_map, SIDE_EFFECT: se_map, DISEASE: disease_map, GENE: gene_map},
        edges=edges,
        labels=labels,
    )


def load_mesh_to_stitch(root: Path) -> dict[str, str]:
    """Read the cached MeSH -> STITCH mapping, if it has been built."""
    path = Path(root) / "drug_mesh_map.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    frame = frame.dropna(subset=["stitch_flat", "mesh_id"])
    return dict(zip(frame["mesh_id"].astype(str), frame["stitch_flat"].astype(str), strict=True))


def _prune_by_degree(
    frame: pd.DataFrame,
    src_column: str,
    dst_column: str,
    min_src_degree: int,
    min_dst_degree: int,
) -> pd.DataFrame:
    """Drop rare rows until both degree thresholds hold.

    Pruning one side can push the other side below its threshold, so the two
    filters are applied until the frame stops shrinking.
    """
    if min_src_degree <= 1 and min_dst_degree <= 1:
        return frame
    while True:
        before = len(frame)
        if min_dst_degree > 1:
            counts = frame[dst_column].value_counts()
            frame = frame[frame[dst_column].isin(counts[counts >= min_dst_degree].index)]
        if min_src_degree > 1:
            counts = frame[src_column].value_counts()
            frame = frame[frame[src_column].isin(counts[counts >= min_src_degree].index)]
        if len(frame) == before or frame.empty:
            return frame


def _label_list(
    frame: pd.DataFrame, id_column: str, name_column: str, mapping: dict[str, int]
) -> list[str]:
    names = ["" for _ in range(len(mapping))]
    seen = frame.drop_duplicates(subset=[id_column])
    for node_id, name in zip(seen[id_column], seen[name_column], strict=True):
        index = mapping.get(node_id)
        if index is not None:
            names[index] = str(name)
    return names


def _drug_labels(root: Path, mapping: dict[str, int]) -> list[str]:
    try:
        names = load_drug_names(root)
    except FileNotFoundError:
        return [""] * len(mapping)
    return _label_list(names, "stitch_flat", "drug_name", mapping)

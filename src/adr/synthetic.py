"""A small synthetic graph with the same shape as the real one.

Used by the tests, and handy for a smoke run before the 2 GB of CTD files have
finished downloading.
"""

from __future__ import annotations

import numpy as np

from adr.data.graph import (
    ASSOCIATED_WITH,
    ASSOCIATES,
    CAUSED_BY,
    CAUSES,
    DISEASE,
    DRUG,
    GENE,
    INTERACTED_BY,
    INTERACTS,
    SIDE_EFFECT,
    GraphBundle,
)


def synthetic_graph(
    num_drugs: int = 60,
    num_side_effects: int = 40,
    num_diseases: int = 20,
    num_genes: int = 25,
    edges_per_drug: int = 6,
    seed: int = 0,
) -> GraphBundle:
    """Drug-side effect edges with a skewed side-effect popularity, as in SIDER."""
    rng = np.random.default_rng(seed)
    # Zipf-ish popularity so the frequency shortcut exists in tests too.
    weights = 1.0 / np.arange(1, num_side_effects + 1)
    weights /= weights.sum()

    pairs: set[tuple[int, int]] = set()
    for drug in range(num_drugs):
        count = max(1, rng.poisson(edges_per_drug))
        for side_effect in rng.choice(num_side_effects, size=min(count, num_side_effects),
                                      replace=False, p=weights):
            pairs.add((drug, int(side_effect)))
    causes = np.array(sorted(pairs), dtype=np.int64).T

    associates = _random_edges(rng, num_drugs, num_diseases, num_drugs * 2)
    interacts = _random_edges(rng, num_drugs, num_genes, num_drugs * 3)

    return GraphBundle(
        mappings={
            DRUG: {f"CID1{i:08d}": i for i in range(num_drugs)},
            SIDE_EFFECT: {f"C{i:07d}": i for i in range(num_side_effects)},
            DISEASE: {f"MESH:D{i:06d}": i for i in range(num_diseases)},
            GENE: {str(1000 + i): i for i in range(num_genes)},
        },
        edges={
            CAUSES: causes,
            CAUSED_BY: causes[::-1].copy(),
            ASSOCIATES: associates,
            ASSOCIATED_WITH: associates[::-1].copy(),
            INTERACTS: interacts,
            INTERACTED_BY: interacts[::-1].copy(),
        },
        labels={
            DRUG: [f"drug {i}" for i in range(num_drugs)],
            SIDE_EFFECT: [f"side effect {i}" for i in range(num_side_effects)],
        },
    )


def _random_edges(rng: np.random.Generator, num_src: int, num_dst: int, count: int) -> np.ndarray:
    src = rng.integers(0, num_src, size=count)
    dst = rng.integers(0, num_dst, size=count)
    pairs = np.unique(np.stack([src, dst]).T, axis=0)
    return pairs.T.astype(np.int64)

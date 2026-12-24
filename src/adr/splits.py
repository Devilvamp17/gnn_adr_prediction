"""Train / validation / test splits for the supervised relation.

Two properties matter here and neither held in the original notebook.

1. **No leakage through the reverse edge.** The graph carries both
   ``drug -causes-> side_effect`` and its reverse. If a held-out edge is left in
   the message-passing graph in either direction, two rounds of message passing
   let the model read the answer off the graph. Both directions of the held-out
   edges are therefore removed from the training graph.
2. **A cold-start split.** A random edge split only asks whether the model can
   complete the profile of a drug it has already seen. The clinically useful
   question is what a *new* drug will do, so ``cold_start_drug`` holds out every
   edge of a set of drugs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adr.data.graph import CAUSED_BY, CAUSES


@dataclass
class EdgeSplit:
    """Supervision edges plus the graph the model is allowed to see."""

    train_pos: np.ndarray
    val_pos: np.ndarray
    test_pos: np.ndarray
    #: Edge type -> (2, E) array, with held-out edges removed in both directions.
    message_edges: dict[tuple[str, str, str], np.ndarray]
    strategy: str
    #: Drug indices held out entirely, for the cold-start strategy.
    val_drugs: np.ndarray | None = None
    test_drugs: np.ndarray | None = None

    @property
    def all_pos(self) -> np.ndarray:
        return np.concatenate([self.train_pos, self.val_pos, self.test_pos], axis=1)

    def summary(self) -> str:
        return (
            f"strategy={self.strategy} "
            f"train={self.train_pos.shape[1]} "
            f"val={self.val_pos.shape[1]} "
            f"test={self.test_pos.shape[1]}"
        )


def split_edges(
    edges: dict[tuple[str, str, str], np.ndarray],
    num_drugs: int,
    strategy: str = "random_edge",
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
) -> EdgeSplit:
    """Split the ``drug -causes-> side_effect`` edges and rebuild the graph."""
    if not 0 <= val_fraction < 1 or not 0 <= test_fraction < 1:
        raise ValueError("fractions must be in [0, 1)")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val + test fractions must leave something for training")

    positives = edges[CAUSES]
    rng = np.random.default_rng(seed)

    if strategy == "random_edge":
        train_pos, val_pos, test_pos = _split_random(positives, val_fraction, test_fraction, rng)
        val_drugs = test_drugs = None
    elif strategy == "cold_start_drug":
        train_pos, val_pos, test_pos, val_drugs, test_drugs = _split_cold_start(
            positives, num_drugs, val_fraction, test_fraction, rng
        )
    else:
        raise ValueError(f"unknown split strategy: {strategy!r}")

    message_edges = dict(edges)
    message_edges[CAUSES] = train_pos
    message_edges[CAUSED_BY] = train_pos[::-1].copy()

    if strategy == "cold_start_drug":
        # A held-out drug must be invisible on every relation, otherwise its
        # disease and gene neighbours still identify it during training.
        held_out = np.concatenate([val_drugs, test_drugs])
        message_edges = _drop_drug_edges(message_edges, held_out)

    return EdgeSplit(
        train_pos=train_pos,
        val_pos=val_pos,
        test_pos=test_pos,
        message_edges=message_edges,
        strategy=strategy,
        val_drugs=val_drugs,
        test_drugs=test_drugs,
    )


def _split_random(
    positives: np.ndarray,
    val_fraction: float,
    test_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_edges = positives.shape[1]
    order = rng.permutation(num_edges)
    num_val = int(num_edges * val_fraction)
    num_test = int(num_edges * test_fraction)
    val_idx = order[:num_val]
    test_idx = order[num_val : num_val + num_test]
    train_idx = order[num_val + num_test :]
    return positives[:, train_idx], positives[:, val_idx], positives[:, test_idx]


def _split_cold_start(
    positives: np.ndarray,
    num_drugs: int,
    val_fraction: float,
    test_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    drugs_with_edges = np.unique(positives[0])
    order = rng.permutation(drugs_with_edges)
    num_val = int(len(order) * val_fraction)
    num_test = int(len(order) * test_fraction)
    val_drugs = np.sort(order[:num_val])
    test_drugs = np.sort(order[num_val : num_val + num_test])

    in_val = np.isin(positives[0], val_drugs)
    in_test = np.isin(positives[0], test_drugs)
    in_train = ~(in_val | in_test)
    return (
        positives[:, in_train],
        positives[:, in_val],
        positives[:, in_test],
        val_drugs,
        test_drugs,
    )


def _drop_drug_edges(
    edges: dict[tuple[str, str, str], np.ndarray], drugs: np.ndarray
) -> dict[tuple[str, str, str], np.ndarray]:
    out: dict[tuple[str, str, str], np.ndarray] = {}
    for edge_type, array in edges.items():
        src_type, _, dst_type = edge_type
        if array.size == 0:
            out[edge_type] = array
            continue
        keep = np.ones(array.shape[1], dtype=bool)
        if src_type == "drug":
            keep &= ~np.isin(array[0], drugs)
        if dst_type == "drug":
            keep &= ~np.isin(array[1], drugs)
        out[edge_type] = array[:, keep]
    return out


def check_no_leakage(split: EdgeSplit) -> None:
    """Raise if any held-out edge is still reachable in the training graph.

    Called at the start of every run: a silent leak is the one bug in this
    project that would invalidate the whole paper, so it is checked rather than
    trusted.
    """
    held_out = np.concatenate([split.val_pos, split.test_pos], axis=1)
    if held_out.size == 0:
        return
    held_codes = set(_codes(held_out).tolist())

    forward = split.message_edges[CAUSES]
    if held_codes & set(_codes(forward).tolist()):
        raise AssertionError("held-out edges are present in the training graph")

    reverse = split.message_edges[CAUSED_BY]
    if held_codes & set(_codes(reverse[::-1]).tolist()):
        raise AssertionError("held-out edges are present as reverse edges")

    if split.strategy == "cold_start_drug":
        held_drugs = np.concatenate([split.val_drugs, split.test_drugs])
        for edge_type, array in split.message_edges.items():
            src_type, _, dst_type = edge_type
            if array.size == 0:
                continue
            if src_type == "drug" and np.isin(array[0], held_drugs).any():
                raise AssertionError(f"held-out drug appears in {edge_type}")
            if dst_type == "drug" and np.isin(array[1], held_drugs).any():
                raise AssertionError(f"held-out drug appears in {edge_type}")


def _codes(edges: np.ndarray) -> np.ndarray:
    # A large multiplier keeps (src, dst) pairs distinct without needing the
    # node counts, which the checker does not receive.
    return edges[0].astype(np.int64) * (1 << 32) + edges[1].astype(np.int64)

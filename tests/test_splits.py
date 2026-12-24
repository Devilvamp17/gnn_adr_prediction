import numpy as np
import pytest

from adr.data.graph import CAUSED_BY, CAUSES, DRUG
from adr.splits import check_no_leakage, split_edges
from adr.synthetic import synthetic_graph


@pytest.fixture
def graph():
    return synthetic_graph(seed=1)


def test_random_split_covers_every_edge_once(graph):
    split = split_edges(graph.edges, graph.num_nodes(DRUG), "random_edge", 0.1, 0.1, seed=0)
    total = split.train_pos.shape[1] + split.val_pos.shape[1] + split.test_pos.shape[1]
    assert total == graph.edges[CAUSES].shape[1]
    codes = {
        tuple(pair)
        for part in (split.train_pos, split.val_pos, split.test_pos)
        for pair in part.T.tolist()
    }
    assert len(codes) == total


def test_held_out_edges_are_absent_in_both_directions(graph):
    split = split_edges(graph.edges, graph.num_nodes(DRUG), "random_edge", 0.1, 0.1, seed=0)
    check_no_leakage(split)

    held = {tuple(p) for p in split.test_pos.T.tolist()}
    forward = {tuple(p) for p in split.message_edges[CAUSES].T.tolist()}
    reverse = {tuple(p) for p in split.message_edges[CAUSED_BY][::-1].T.tolist()}
    assert not held & forward
    assert not held & reverse


def test_leak_checker_catches_a_reintroduced_edge(graph):
    split = split_edges(graph.edges, graph.num_nodes(DRUG), "random_edge", 0.1, 0.1, seed=0)
    leaked = np.concatenate([split.message_edges[CAUSES], split.test_pos[:, :1]], axis=1)
    split.message_edges[CAUSES] = leaked
    with pytest.raises(AssertionError):
        check_no_leakage(split)


def test_cold_start_removes_the_drug_from_every_relation(graph):
    split = split_edges(graph.edges, graph.num_nodes(DRUG), "cold_start_drug", 0.2, 0.2, seed=0)
    check_no_leakage(split)

    held_drugs = set(np.concatenate([split.val_drugs, split.test_drugs]).tolist())
    assert held_drugs
    assert not held_drugs & set(split.train_pos[0].tolist())
    for (src_type, _, dst_type), array in split.message_edges.items():
        if array.size == 0:
            continue
        if src_type == DRUG:
            assert not held_drugs & set(array[0].tolist())
        if dst_type == DRUG:
            assert not held_drugs & set(array[1].tolist())


def test_bad_fractions_are_rejected(graph):
    with pytest.raises(ValueError):
        split_edges(graph.edges, graph.num_nodes(DRUG), "random_edge", 0.6, 0.6, seed=0)
    with pytest.raises(ValueError):
        split_edges(graph.edges, graph.num_nodes(DRUG), "nonsense", 0.1, 0.1, seed=0)

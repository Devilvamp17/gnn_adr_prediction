import numpy as np
import pytest

from adr.data.graph import CAUSES, DRUG, SIDE_EFFECT
from adr.negatives import popularity, sample_negatives
from adr.synthetic import synthetic_graph


@pytest.fixture
def graph():
    return synthetic_graph(seed=2)


def test_negatives_are_never_positives(graph):
    positives = graph.edges[CAUSES]
    negatives = sample_negatives(
        positives,
        graph.num_nodes(DRUG),
        graph.num_nodes(SIDE_EFFECT),
        num_samples=200,
        rng=np.random.default_rng(0),
    )
    assert negatives.shape == (2, 200)
    pos = {tuple(p) for p in positives.T.tolist()}
    assert not pos & {tuple(p) for p in negatives.T.tolist()}


def test_negatives_are_distinct(graph):
    negatives = sample_negatives(
        graph.edges[CAUSES],
        graph.num_nodes(DRUG),
        graph.num_nodes(SIDE_EFFECT),
        num_samples=300,
        rng=np.random.default_rng(0),
    )
    assert len({tuple(p) for p in negatives.T.tolist()}) == negatives.shape[1]


def test_forbidden_pairs_are_avoided(graph):
    positives = graph.edges[CAUSES]
    held_out = positives[:, :50]
    train = positives[:, 50:]
    negatives = sample_negatives(
        train,
        graph.num_nodes(DRUG),
        graph.num_nodes(SIDE_EFFECT),
        num_samples=150,
        rng=np.random.default_rng(0),
        forbidden=held_out,
    )
    assert not {tuple(p) for p in held_out.T.tolist()} & {tuple(p) for p in negatives.T.tolist()}


def test_frequency_matched_negatives_track_popularity(graph):
    """The whole point: the side-effect popularity of negatives should look like
    that of the positives, which uniform sampling does not achieve."""
    positives = graph.edges[CAUSES]
    num_se = graph.num_nodes(SIDE_EFFECT)
    rng = np.random.default_rng(0)
    counts = np.bincount(positives[1], minlength=num_se)

    matched = sample_negatives(
        positives, graph.num_nodes(DRUG), num_se, 500, "frequency_matched", rng
    )
    uniform = sample_negatives(positives, graph.num_nodes(DRUG), num_se, 500, "uniform", rng)

    positive_mean = counts[positives[1]].mean()
    assert abs(counts[matched[1]].mean() - positive_mean) < abs(
        counts[uniform[1]].mean() - positive_mean
    )


def test_popularity_sums_to_one(graph):
    probabilities = popularity(graph.edges[CAUSES], graph.num_nodes(SIDE_EFFECT), axis=1)
    assert probabilities.shape == (graph.num_nodes(SIDE_EFFECT),)
    assert np.isclose(probabilities.sum(), 1.0)


def test_asking_for_too_many_negatives_fails_loudly():
    positives = np.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=np.int64)
    with pytest.raises(ValueError):
        sample_negatives(positives, 2, 2, num_samples=1)

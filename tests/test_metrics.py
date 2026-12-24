import numpy as np

from adr.metrics import evaluate


def test_perfect_separation():
    metrics = evaluate(np.array([1.0, 2.0, 3.0]), np.array([-1.0, -2.0]))
    assert metrics.auc == 1.0
    assert metrics.auprc == 1.0
    assert metrics.num_positive == 3
    assert metrics.num_negative == 2


def test_ranking_metrics_are_per_drug():
    pos_edges = np.array([[0, 1], [0, 0]])
    neg_edges = np.array([[0, 0, 1, 1], [1, 2, 1, 2]])
    # Drug 0's positive beats its negatives; drug 1's loses to both of its own.
    pos_scores = np.array([5.0, 0.0])
    neg_scores = np.array([1.0, 0.5, 9.0, 8.0])

    metrics = evaluate(pos_scores, neg_scores, pos_edges, neg_edges, ks=(1,))
    assert metrics.recall_at_k[1] == 0.5
    assert np.isclose(metrics.mrr, (1.0 + 1 / 3) / 2)


def test_ties_count_as_half():
    pos_edges = np.array([[0], [0]])
    neg_edges = np.array([[0, 0], [1, 2]])
    metrics = evaluate(np.array([1.0]), np.array([1.0, 1.0]), pos_edges, neg_edges, ks=(1,))
    assert np.isclose(metrics.mrr, 0.5)

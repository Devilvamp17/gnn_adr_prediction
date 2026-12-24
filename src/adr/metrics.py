"""Evaluation metrics.

AUC and AUPRC over a pooled set of positives and negatives are what the original
notebook reported. They are kept for comparability, but a clinician reads a
ranked list for one drug, so per-drug ranking metrics are reported alongside.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class Metrics:
    auc: float
    auprc: float
    #: Recall@k averaged over drugs, keyed by k.
    recall_at_k: dict[int, float] = field(default_factory=dict)
    mrr: float = float("nan")
    num_positive: int = 0
    num_negative: int = 0

    def as_dict(self) -> dict[str, float]:
        out = {
            "auc": self.auc,
            "auprc": self.auprc,
            "mrr": self.mrr,
            "num_positive": float(self.num_positive),
            "num_negative": float(self.num_negative),
        }
        out.update({f"recall@{k}": v for k, v in sorted(self.recall_at_k.items())})
        return out

    def __str__(self) -> str:
        parts = [f"AUC {self.auc:.4f}", f"AUPRC {self.auprc:.4f}"]
        if not np.isnan(self.mrr):
            parts.append(f"MRR {self.mrr:.4f}")
        parts += [f"R@{k} {v:.4f}" for k, v in sorted(self.recall_at_k.items())]
        return "  ".join(parts)


def evaluate(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    pos_edges: np.ndarray | None = None,
    neg_edges: np.ndarray | None = None,
    ks: tuple[int, ...] = (5, 10, 20),
) -> Metrics:
    """Pooled AUC/AUPRC plus, when edges are given, per-drug ranking metrics."""
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones_like(pos_scores), np.zeros_like(neg_scores)])
    auc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else float("nan")
    auprc = (
        float(average_precision_score(labels, scores))
        if len(np.unique(labels)) > 1
        else float("nan")
    )

    metrics = Metrics(
        auc=auc,
        auprc=auprc,
        num_positive=int(pos_scores.size),
        num_negative=int(neg_scores.size),
    )
    if pos_edges is not None and neg_edges is not None and pos_edges.size:
        metrics.recall_at_k, metrics.mrr = _ranking_metrics(
            pos_scores, neg_scores, pos_edges, neg_edges, ks
        )
    return metrics


def _ranking_metrics(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    pos_edges: np.ndarray,
    neg_edges: np.ndarray,
    ks: tuple[int, ...],
) -> tuple[dict[int, float], float]:
    """Rank each drug's positives among that drug's negatives."""
    recalls: dict[int, list[float]] = {k: [] for k in ks}
    reciprocal_ranks: list[float] = []

    neg_by_drug: dict[int, list[float]] = {}
    for drug, score in zip(neg_edges[0].tolist(), neg_scores.tolist(), strict=True):
        neg_by_drug.setdefault(drug, []).append(score)

    pos_by_drug: dict[int, list[float]] = {}
    for drug, score in zip(pos_edges[0].tolist(), pos_scores.tolist(), strict=True):
        pos_by_drug.setdefault(drug, []).append(score)

    for drug, positives in pos_by_drug.items():
        negatives = np.asarray(neg_by_drug.get(drug, []), dtype=np.float64)
        if negatives.size == 0:
            continue
        positives_array = np.asarray(positives, dtype=np.float64)
        # Rank of each positive among (its own score + this drug's negatives).
        # Ties count as half, the usual convention for a shared score.
        greater = (negatives[None, :] > positives_array[:, None]).sum(axis=1)
        equal = (negatives[None, :] == positives_array[:, None]).sum(axis=1)
        ranks = greater + 0.5 * equal + 1
        reciprocal_ranks.extend((1.0 / ranks).tolist())
        for k in ks:
            recalls[k].append(float((ranks <= k).mean()))

    recall_at_k = {k: float(np.mean(v)) if v else float("nan") for k, v in recalls.items()}
    mrr = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else float("nan")
    return recall_at_k, mrr

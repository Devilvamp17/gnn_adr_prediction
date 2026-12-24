"""Negative sampling for drug-side effect link prediction.

Why this module exists: side effect frequency in SIDER is extremely skewed.
"Nausea" sits on thousands of drugs, most MedDRA terms on a handful. If
negatives are drawn uniformly over all (drug, side effect) pairs, a negative is
almost always a rare side effect while a positive is often a common one, so a
model can score well by learning side-effect frequency alone and never learning
anything drug specific. Frequency-matched negatives remove that shortcut by
drawing the side effect of a negative from the same popularity distribution as
the positives, which is what makes the reported AUC mean something.
"""

from __future__ import annotations

import numpy as np

_MAX_TRIES = 64


def _encode(edges: np.ndarray, num_dst: int) -> np.ndarray:
    return edges[0].astype(np.int64) * num_dst + edges[1].astype(np.int64)


def popularity(edges: np.ndarray, num_nodes: int, axis: int = 1) -> np.ndarray:
    """Empirical degree distribution of one endpoint, as probabilities."""
    counts = np.bincount(edges[axis], minlength=num_nodes).astype(np.float64)
    total = counts.sum()
    if total == 0:
        return np.full(num_nodes, 1.0 / num_nodes)
    return counts / total


def sample_negatives_for_sources(
    sources: np.ndarray,
    positive_edges: np.ndarray,
    num_dst: int,
    per_source: int = 1,
    rng: np.random.Generator | None = None,
    forbidden: np.ndarray | None = None,
    scheme: str = "frequency_matched",
) -> np.ndarray:
    """Draw negatives that keep the source node of each positive.

    Evaluation needs this. A ranked list is read per drug, so a negative is only
    informative if it competes with that drug's own positives, and per-drug
    Recall@k and MRR are undefined without same-drug negatives. It also matters
    for the cold-start split: held-out drugs do not appear in the training
    edges, so a sampler that draws the drug from the training popularity
    distribution would give them no negatives at all and silently score the
    held-out positives against other drugs' pairs.

    Args:
        sources: the source index of each positive, repeated ``per_source``
            times in the output.
        positive_edges: positives whose destination popularity is matched.
        forbidden: pairs never to return, typically every known positive.

    Returns:
        ``(2, len(sources) * per_source)`` int64 array.
    """
    rng = rng or np.random.default_rng()
    if scheme == "uniform":
        dst_p = None
    elif scheme == "frequency_matched":
        dst_p = popularity(positive_edges, num_dst, axis=1)
    else:
        raise ValueError(f"unknown negative sampling scheme: {scheme!r}")

    blocked = set(_encode(positive_edges, num_dst).tolist())
    if forbidden is not None and forbidden.size:
        blocked.update(_encode(forbidden, num_dst).tolist())

    src = np.repeat(np.asarray(sources, dtype=np.int64), per_source)
    if src.size == 0:
        return np.zeros((2, 0), dtype=np.int64)

    cdf = None if dst_p is None else np.cumsum(dst_p)
    dst = _draw_dst(rng, num_dst, cdf, src.size)
    pending = np.ones(src.size, dtype=bool)

    # Redraw the slots that landed on a known positive or repeated a pair.
    for _ in range(_MAX_TRIES):
        codes = src * num_dst + dst
        taken: set[int] = set()
        for i in np.flatnonzero(pending).tolist():
            code = int(codes[i])
            if code in blocked or code in taken:
                continue
            taken.add(code)
            pending[i] = False
        if not pending.any():
            break
        blocked.update(taken)
        dst[pending] = _draw_dst(rng, num_dst, cdf, int(pending.sum()))
    else:
        # A drug linked to nearly every side effect has no room left; dropping
        # those slots is better than looping, and the metrics report the counts.
        pass

    keep = ~pending
    return np.stack([src[keep], dst[keep]])


def _draw_dst(
    rng: np.random.Generator, num_dst: int, cdf: np.ndarray | None, size: int
) -> np.ndarray:
    if cdf is None:
        return rng.integers(0, num_dst, size=size)
    # searchsorted on the cumulative distribution is far cheaper than
    # rng.choice(p=...), which rebuilds the distribution on every call.
    return np.searchsorted(cdf, rng.random(size), side="right").clip(0, num_dst - 1)


def sample_negatives(
    positive_edges: np.ndarray,
    num_src: int,
    num_dst: int,
    num_samples: int,
    scheme: str = "frequency_matched",
    rng: np.random.Generator | None = None,
    forbidden: np.ndarray | None = None,
) -> np.ndarray:
    """Draw ``num_samples`` (src, dst) pairs that are not known positives.

    Args:
        positive_edges: ``(2, E)`` array of positives used both as the
            distribution to match and, together with ``forbidden``, as the set
            of pairs to avoid.
        scheme: ``"uniform"`` draws both endpoints uniformly.
            ``"frequency_matched"`` draws the destination from the empirical
            destination-degree distribution and the source from the empirical
            source-degree distribution.
        forbidden: extra ``(2, F)`` positives to avoid, e.g. the validation and
            test edges, so that a "negative" is never a held-out true edge.

    Returns:
        ``(2, num_samples)`` int64 array.
    """
    rng = rng or np.random.default_rng()
    if num_samples <= 0:
        return np.zeros((2, 0), dtype=np.int64)

    blocked = set(_encode(positive_edges, num_dst).tolist())
    if forbidden is not None and forbidden.size:
        blocked.update(_encode(forbidden, num_dst).tolist())

    capacity = num_src * num_dst - len(blocked)
    if capacity <= 0:
        raise ValueError("no negative pairs left: the graph is complete")
    if num_samples > capacity:
        raise ValueError(
            f"asked for {num_samples} negatives but only {capacity} pairs are not positive"
        )

    if scheme == "uniform":
        src_p = dst_p = None
    elif scheme == "frequency_matched":
        src_p = popularity(positive_edges, num_src, axis=0)
        dst_p = popularity(positive_edges, num_dst, axis=1)
    else:
        raise ValueError(f"unknown negative sampling scheme: {scheme!r}")

    collected: list[np.ndarray] = []
    seen: set[int] = set()
    needed = num_samples
    for attempt in range(_MAX_TRIES):
        # Oversample, then filter, which is far cheaper than drawing one at a
        # time. The factor grows with each attempt: when the request is close to
        # the number of available pairs, or the popularity distribution is very
        # peaked, most draws collide with something already taken.
        draw = min(int(needed * 1.5 * (attempt + 1)) + 16, 4 * capacity + 16)
        src = rng.choice(num_src, size=draw, p=src_p)
        dst = rng.choice(num_dst, size=draw, p=dst_p)
        codes = src.astype(np.int64) * num_dst + dst.astype(np.int64)
        keep = np.array([c not in blocked and c not in seen for c in codes.tolist()], dtype=bool)
        if keep.any():
            kept = codes[keep]
            # Oversampling can repeat a pair inside one draw as well.
            kept = np.unique(kept)
            kept = kept[: needed]
            seen.update(kept.tolist())
            collected.append(kept)
            needed = num_samples - len(seen)
        if needed <= 0:
            break
    else:
        raise RuntimeError(
            f"could only draw {num_samples - needed} of {num_samples} negatives; "
            "the graph is probably too dense for this scheme"
        )

    codes = np.concatenate(collected)[:num_samples]
    return np.stack([codes // num_dst, codes % num_dst]).astype(np.int64)

"""Measure how much of the reported AUC comes from leakage and easy negatives.

Runs the same model four ways and prints a table:

1. leaky graph  + uniform negatives   (what the original notebooks did)
2. leaky graph  + matched negatives
3. clean graph  + uniform negatives
4. clean graph  + matched negatives   (the honest number)

"Leaky" means the held-out edges are put back into the message-passing graph in
both directions, which is what happens when a split touches only the supervision
edges. Runs on the synthetic graph by default, so it works before the real files
are in place:

    python -m adr.scripts.leakage_demo --epochs 60
    python -m adr.scripts.leakage_demo --real --config configs/notebook_baseline.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from adr.config import Config
from adr.data.graph import CAUSED_BY, CAUSES
from adr.synthetic import synthetic_graph
from adr.train import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/leakage_demo"))
    parser.add_argument("--real", action="store_true", help="use the real graph, not synthetic")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.real:
        from adr.data.graph import build_graph

        base = Config.from_yaml(args.config or Path("configs/notebook_baseline.yaml"))
        graph = build_graph(base.data, seed=args.seed)
    else:
        base = Config.from_dict({"features": {"drug": "random"}})
        graph = synthetic_graph(seed=args.seed + 7)

    rows: list[tuple[str, str, float, float, float]] = []
    for leaky in (True, False):
        for negatives in ("uniform", "frequency_matched"):
            config = Config.from_dict(
                {
                    "seed": args.seed,
                    "out_dir": str(args.out_dir),
                    "run_name": f"{'leaky' if leaky else 'clean'}_{negatives}",
                    "data": base.data.__dict__ | {"root": str(base.data.root)},
                    "features": {"drug": "random"},
                    "model": {"hidden_channels": 32, "num_layers": 2, "dropout": 0.0},
                    "split": {
                        "strategy": "random_edge",
                        "val_fraction": 0.1,
                        "test_fraction": 0.1,
                        "negatives": negatives,
                        "eval_negatives_per_positive": 1,
                    },
                    "train": {"epochs": args.epochs, "patience": args.epochs, "monitor": "auprc"},
                }
            )
            result = run(config, graph=_leak(graph) if leaky else graph)
            rows.append(
                (
                    "leaky" if leaky else "clean",
                    negatives,
                    result["test"]["auc"],
                    result["test"]["auprc"],
                    result["baselines"]["frequency_test"]["auc"],
                )
            )

    print("\ngraph  negatives           model AUC  model AUPRC  frequency-only AUC")
    for graph_kind, negatives, auc, auprc, freq_auc in rows:
        print(f"{graph_kind:6s} {negatives:18s} {auc:9.4f} {auprc:12.4f} {freq_auc:19.4f}")
    return 0


def _leak(graph):
    """Return a copy whose supervised relation is never pruned.

    :func:`adr.splits.split_edges` rebuilds the message graph from the training
    edges, so leakage is re-created by handing it a graph whose reverse relation
    is a *separate* edge type it does not touch.
    """
    import copy

    leaked = copy.deepcopy(graph)
    leaked.edges[(CAUSED_BY[0], "leaked_is_caused_by", CAUSED_BY[2])] = graph.edges[CAUSES][
        ::-1
    ].copy()
    return leaked


if __name__ == "__main__":
    raise SystemExit(main())




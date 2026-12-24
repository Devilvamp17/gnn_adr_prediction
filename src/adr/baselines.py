"""Non-graph baselines, trained and scored on exactly the same split.

The point of these is to find out whether anything on this dataset beats
predicting side-effect popularity, and whether the graph relations buy anything
over plain matrix factorisation of the drug x side-effect matrix. A graph model
that cannot beat these is not using the graph.

    python -m adr.baselines --config configs/base.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from adr.config import Config
from adr.data.graph import DRUG, SIDE_EFFECT, build_graph
from adr.metrics import Metrics, evaluate
from adr.models import FrequencyBaseline, MatrixFactorizationBaseline
from adr.negatives import sample_negatives_for_sources
from adr.splits import check_no_leakage, split_edges
from adr.train import build_eval_sets, set_seed


def run_frequency(split, eval_sets, num_side_effects: int) -> dict[str, Metrics]:
    model = FrequencyBaseline(num_side_effects).fit(split.train_pos)
    return {
        name: evaluate(
            model.predict(eval_set.pos), model.predict(eval_set.neg), eval_set.pos, eval_set.neg
        )
        for name, eval_set in eval_sets.items()
    }


def run_matrix_factorization(
    split,
    eval_sets,
    num_drugs: int,
    num_side_effects: int,
    dim: int = 64,
    epochs: int = 300,
    lr: float = 0.01,
    weight_decay: float = 1e-5,
    patience: int = 30,
    negatives: str = "frequency_matched",
    seed: int = 0,
    device: str = "cpu",
) -> tuple[dict[str, Metrics], int]:
    """Dot-product matrix factorisation with the same negatives as the GNN."""
    torch_device = torch.device(device)
    model = MatrixFactorizationBaseline(num_drugs, num_side_effects, dim).to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    train_pos = torch.as_tensor(split.train_pos, dtype=torch.long, device=torch_device)
    rng = np.random.default_rng(seed + 3)

    best_score = -float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        negative_edges = sample_negatives_for_sources(
            sources=split.train_pos[0],
            positive_edges=split.train_pos,
            num_dst=num_side_effects,
            per_source=1,
            scheme=negatives,
            rng=rng,
            forbidden=split.all_pos,
        )
        neg = torch.as_tensor(negative_edges, dtype=torch.long, device=torch_device)
        scores = torch.cat([model(train_pos), model(neg)])
        labels = torch.cat(
            [
                torch.ones(train_pos.size(1), device=torch_device),
                torch.zeros(neg.size(1), device=torch_device),
            ]
        )
        loss = loss_fn(scores, labels)
        loss.backward()
        optimizer.step()

        metrics = _score(model, eval_sets["val"], torch_device)
        if metrics.auprc > best_score:
            best_score = metrics.auprc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
        if epoch % 25 == 0:
            print(f"  mf epoch {epoch:04d}  loss {loss.item():.4f}  val {metrics}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return {name: _score(model, eval_set, torch_device) for name, eval_set in eval_sets.items()}, (
        best_epoch
    )


@torch.no_grad()
def _score(model, eval_set, device: torch.device) -> Metrics:
    model.eval()
    pos, neg = eval_set.to_torch(device)
    return evaluate(
        model(pos).cpu().numpy(),
        model(neg).cpu().numpy(),
        eval_set.pos,
        eval_set.neg,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args(argv)

    config = Config.from_yaml(args.config)
    set_seed(config.seed)
    graph = build_graph(config.data, seed=config.seed)
    split = split_edges(
        graph.edges,
        num_drugs=graph.num_nodes(DRUG),
        strategy=config.split.strategy,
        val_fraction=config.split.val_fraction,
        test_fraction=config.split.test_fraction,
        seed=config.seed,
    )
    check_no_leakage(split)
    num_drugs = graph.num_nodes(DRUG)
    num_side_effects = graph.num_nodes(SIDE_EFFECT)
    eval_sets = build_eval_sets(
        split,
        num_side_effects,
        config.split.negatives,
        config.split.eval_negatives_per_positive,
        config.seed,
    )
    print(split.summary())

    frequency = run_frequency(split, eval_sets, num_side_effects)
    print(f"frequency  test {frequency['test']}")

    matrix, best_epoch = run_matrix_factorization(
        split,
        eval_sets,
        num_drugs,
        num_side_effects,
        dim=args.dim,
        epochs=args.epochs,
        negatives=config.split.negatives,
        seed=config.seed,
        device=config.device,
    )
    print(f"mf (best epoch {best_epoch})  test {matrix['test']}")

    out_dir = Path(config.out_dir) / f"{config.run_name}_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "config": config.to_dict(),
                "split": split.summary(),
                "frequency": {name: m.as_dict() for name, m in frequency.items()},
                "matrix_factorization": {name: m.as_dict() for name, m in matrix.items()},
                "matrix_factorization_best_epoch": best_epoch,
            },
            indent=2,
        )
    )
    print(f"wrote {out_dir}/metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

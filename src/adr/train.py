"""Train and evaluate one configuration.

Everything a result depends on is fixed here: the seed, the split, the negative
sampling scheme and the features. One run writes ``config.json``,
``metrics.json`` and ``checkpoint.pt`` into ``runs/<run_name>/``.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from adr.config import Config
from adr.data.graph import DISEASE, DRUG, GENE, SIDE_EFFECT, GraphBundle, build_graph
from adr.features import build_drug_features
from adr.metrics import Metrics, evaluate
from adr.models import ADRLinkModel, HeteroGNN, LinkPredictor, NodeEncoder
from adr.negatives import sample_negatives, sample_negatives_for_sources
from adr.splits import EdgeSplit, check_no_leakage, split_edges


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class EvalSet:
    """Fixed positives and negatives, so every epoch is scored on the same pairs."""

    pos: np.ndarray
    neg: np.ndarray

    def to_torch(self, device: torch.device) -> tuple[Tensor, Tensor]:
        return (
            torch.as_tensor(self.pos, dtype=torch.long, device=device),
            torch.as_tensor(self.neg, dtype=torch.long, device=device),
        )


def build_eval_sets(
    split: EdgeSplit,
    num_side_effects: int,
    negatives: str,
    negatives_per_positive: int,
    seed: int,
) -> dict[str, EvalSet]:
    rng = np.random.default_rng(seed + 1)
    all_pos = split.all_pos
    out: dict[str, EvalSet] = {}
    for name, positives in (("val", split.val_pos), ("test", split.test_pos)):
        # Negatives keep the drug of the positive they stand against. Scoring a
        # held-out pair against another drug's pair would measure nothing a
        # ranked list shows, and under the cold-start split a global sampler
        # would give the held-out drugs no negatives at all, since they are
        # absent from the training edges it draws from.
        out[name] = EvalSet(
            pos=positives,
            neg=sample_negatives_for_sources(
                sources=positives[0],
                positive_edges=split.train_pos,
                num_dst=num_side_effects,
                per_source=negatives_per_positive,
                scheme=negatives,
                rng=rng,
                forbidden=all_pos,
            ),
        )
    return out


def keep_relations(
    message_edges: dict[tuple[str, str, str], np.ndarray], relations: list[str]
) -> dict[tuple[str, str, str], np.ndarray]:
    """Drop the relations an ablation does not keep.

    "causes" always stays: without it the supervised relation has no graph at
    all and the run would measure nothing.
    """
    if not relations:
        return message_edges
    wanted = set(relations) | {"causes"}
    reverse = {
        "causes": "is_caused_by",
        "associates": "is_associated_with",
        "interacts": "is_interacted_by",
    }
    wanted |= {reverse[name] for name in wanted if name in reverse}
    return {
        edge_type: array for edge_type, array in message_edges.items() if edge_type[1] in wanted
    }


def _edge_index_dict(
    message_edges: dict[tuple[str, str, str], np.ndarray], device: torch.device
) -> dict[tuple[str, str, str], Tensor]:
    return {
        edge_type: torch.as_tensor(array, dtype=torch.long, device=device)
        for edge_type, array in message_edges.items()
        if array.size > 0
    }


def build_model(
    config: Config,
    graph: GraphBundle,
    edge_types: list[tuple[str, str, str]],
    device: torch.device,
) -> ADRLinkModel:
    drug_ids = list(graph.mappings[DRUG])
    features, has_structure = build_drug_features(
        drug_ids, config.features, Path(config.data.root), seed=config.seed
    )

    feature_tensors: dict[str, Tensor] = {}
    feature_masks: dict[str, Tensor] = {}
    if features is not None:
        feature_tensors[DRUG] = torch.as_tensor(features, dtype=torch.float32, device=device)
        feature_masks[DRUG] = torch.as_tensor(has_structure, dtype=torch.bool, device=device)

    num_nodes = {
        node_type: max(1, graph.num_nodes(node_type))
        for node_type in (DRUG, SIDE_EFFECT, DISEASE, GENE)
    }
    encoder = NodeEncoder(
        num_nodes=num_nodes,
        out_channels=config.model.hidden_channels,
        features=feature_tensors,
        feature_mask=feature_masks,
    )
    gnn = HeteroGNN(
        edge_types=edge_types,
        hidden_channels=config.model.hidden_channels,
        num_layers=config.model.num_layers,
        heads=config.model.heads,
        dropout=config.model.dropout,
        conv="gat" if config.model.name == "hetero_gat" else "sage",
        residual=config.model.residual,
    )
    predictor = LinkPredictor(config.model.hidden_channels)
    return ADRLinkModel(encoder, gnn, predictor).to(device)


@torch.no_grad()
def score_eval_set(
    model: ADRLinkModel,
    edge_index_dict: dict[tuple[str, str, str], Tensor],
    eval_set: EvalSet,
    device: torch.device,
) -> Metrics:
    model.eval()
    embeddings = model.embed(edge_index_dict)
    pos, neg = eval_set.to_torch(device)
    pos_scores = model.score(embeddings, pos).cpu().numpy()
    neg_scores = model.score(embeddings, neg).cpu().numpy()
    return evaluate(pos_scores, neg_scores, eval_set.pos, eval_set.neg)


def run(config: Config, graph: GraphBundle | None = None) -> dict[str, object]:
    """Train one model and return its metrics."""
    set_seed(config.seed)
    device = torch.device(config.device)

    if graph is None:
        graph = build_graph(config.data, seed=config.seed)
    print(graph.summary())

    split = split_edges(
        graph.edges,
        num_drugs=graph.num_nodes(DRUG),
        strategy=config.split.strategy,
        val_fraction=config.split.val_fraction,
        test_fraction=config.split.test_fraction,
        seed=config.seed,
    )
    check_no_leakage(split)
    print(split.summary())

    num_drugs = graph.num_nodes(DRUG)
    num_side_effects = graph.num_nodes(SIDE_EFFECT)
    eval_sets = build_eval_sets(
        split,
        num_side_effects,
        config.split.negatives,
        config.split.eval_negatives_per_positive,
        config.seed,
    )

    message_edges = keep_relations(split.message_edges, config.model.relations)
    edge_types = [edge_type for edge_type, array in message_edges.items() if array.size > 0]
    model = build_model(config, graph, edge_types, device)
    edge_index_dict = _edge_index_dict(message_edges, device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    train_pos = torch.as_tensor(split.train_pos, dtype=torch.long, device=device)
    rng = np.random.default_rng(config.seed + 2)

    best_score = -float("inf")
    best_state: dict[str, Tensor] | None = None
    best_epoch = 0
    history: list[dict[str, float]] = []
    started = time.time()

    for epoch in range(1, config.train.epochs + 1):
        model.train()
        optimizer.zero_grad()
        embeddings = model.embed(edge_index_dict)
        # Fresh negatives every epoch: a fixed negative set is memorised.
        negatives = sample_negatives(
            positive_edges=split.train_pos,
            num_src=num_drugs,
            num_dst=num_side_effects,
            num_samples=split.train_pos.shape[1],
            scheme=config.split.negatives,
            rng=rng,
            forbidden=split.all_pos,
        )
        neg = torch.as_tensor(negatives, dtype=torch.long, device=device)
        scores = torch.cat([model.score(embeddings, train_pos), model.score(embeddings, neg)])
        labels = torch.cat(
            [torch.ones(train_pos.size(1), device=device), torch.zeros(neg.size(1), device=device)]
        )
        loss = loss_fn(scores, labels)
        loss.backward()
        optimizer.step()

        val_metrics = score_eval_set(model, edge_index_dict, eval_sets["val"], device)
        monitored = getattr(val_metrics, config.train.monitor)
        history.append({"epoch": epoch, "loss": float(loss.item()), **val_metrics.as_dict()})

        if monitored > best_score:
            best_score = monitored
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= config.train.patience:
            print(f"early stop at epoch {epoch} (best {config.train.monitor} {best_score:.4f})")
            break

        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:04d}  loss {loss.item():.4f}  val {val_metrics}")

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = score_eval_set(model, edge_index_dict, eval_sets["test"], device)
    val_metrics = score_eval_set(model, edge_index_dict, eval_sets["val"], device)
    print(f"test {test_metrics}")

    result = {
        "config": config.to_dict(),
        "split": split.summary(),
        "best_epoch": best_epoch,
        "seconds": round(time.time() - started, 1),
        "val": val_metrics.as_dict(),
        "test": test_metrics.as_dict(),
        "baselines": baseline_metrics(split, eval_sets, num_side_effects),
        "history": history,
    }

    out_dir = Path(config.out_dir) / config.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    torch.save({"model": model.state_dict(), "config": config.to_dict()}, out_dir / "checkpoint.pt")
    print(f"wrote {out_dir}/metrics.json")
    return result


def baseline_metrics(
    split: EdgeSplit, eval_sets: dict[str, EvalSet], num_side_effects: int
) -> dict[str, dict[str, float]]:
    """Score the frequency control on the same pairs as the model."""
    from adr.models import FrequencyBaseline

    baseline = FrequencyBaseline(num_side_effects).fit(split.train_pos)
    out: dict[str, dict[str, float]] = {}
    for name, eval_set in eval_sets.items():
        metrics = evaluate(
            baseline.predict(eval_set.pos),
            baseline.predict(eval_set.neg),
            eval_set.pos,
            eval_set.neg,
        )
        out[f"frequency_{name}"] = metrics.as_dict()
    return out


__all__ = ["run", "set_seed", "build_eval_sets", "build_model", "EvalSet"]

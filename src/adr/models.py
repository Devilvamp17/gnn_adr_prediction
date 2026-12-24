"""Models: the heterogeneous GNN and the baselines it has to beat."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import GATConv, HeteroConv, SAGEConv

EdgeType = tuple[str, str, str]


class NodeEncoder(nn.Module):
    """Input features per node type.

    A node type either has real features (drugs with a fingerprint) or a learned
    embedding (everything else, and drugs whose structure is unknown). Keeping
    both in one module means the rest of the code never has to care which.
    """

    def __init__(
        self,
        num_nodes: dict[str, int],
        out_channels: int,
        features: dict[str, Tensor] | None = None,
        feature_mask: dict[str, Tensor] | None = None,
    ) -> None:
        super().__init__()
        features = features or {}
        feature_mask = feature_mask or {}
        self.node_types = list(num_nodes)
        self.embeddings = nn.ModuleDict(
            {node_type: nn.Embedding(count, out_channels) for node_type, count in num_nodes.items()}
        )
        self.projections = nn.ModuleDict(
            {
                node_type: nn.Linear(tensor.size(1), out_channels)
                for node_type, tensor in features.items()
            }
        )
        for node_type, tensor in features.items():
            self.register_buffer(f"features_{node_type}", tensor, persistent=False)
        for node_type, mask in feature_mask.items():
            self.register_buffer(f"mask_{node_type}", mask, persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for embedding in self.embeddings.values():
            nn.init.normal_(embedding.weight, std=0.1)
        for projection in self.projections.values():
            projection.reset_parameters()

    def forward(self) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for node_type in self.node_types:
            embedded = self.embeddings[node_type].weight
            if node_type not in self.projections:
                out[node_type] = embedded
                continue
            projected = self.projections[node_type](getattr(self, f"features_{node_type}"))
            mask = getattr(self, f"mask_{node_type}", None)
            if mask is None:
                out[node_type] = projected
            else:
                # Drugs with a known structure use the fingerprint projection;
                # the rest fall back to their embedding row.
                keep = mask.unsqueeze(-1).to(projected.dtype)
                out[node_type] = keep * projected + (1 - keep) * embedded
        return out


class HeteroGNN(nn.Module):
    """Stack of heterogeneous convolutions over the drug/SE/disease/gene graph."""

    def __init__(
        self,
        edge_types: list[EdgeType],
        hidden_channels: int = 64,
        num_layers: int = 2,
        heads: int = 1,
        dropout: float = 0.5,
        conv: str = "gat",
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        # Without a skip connection a node's own embedding is thrown away at
        # every layer: these convolutions add no self-loop, so a drug would be
        # represented purely by its neighbours. For link prediction that costs
        # most of the signal, and it is why the first version of this model
        # scored below plain matrix factorisation.
        self.residual = residual
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                HeteroConv(
                    {
                        edge_type: _make_conv(conv, hidden_channels, heads)
                        for edge_type in edge_types
                    },
                    aggr="sum",
                )
            )

    def forward(self, x_dict: dict[str, Tensor], edge_index_dict: dict[EdgeType, Tensor]):
        for i, conv in enumerate(self.convs):
            updated = conv(x_dict, edge_index_dict)
            out: dict[str, Tensor] = {}
            for key, value in x_dict.items():
                # A node type with no incoming edge in this split keeps its
                # current representation rather than being dropped, which would
                # break the next layer.
                message = updated.get(key)
                if message is None:
                    out[key] = value
                    continue
                if self.residual and message.shape == value.shape:
                    message = message + value
                out[key] = message
            # No activation after the last layer: a ReLU there would zero every
            # negative coordinate before the predictor ever sees it.
            if i < len(self.convs) - 1:
                out = {
                    key: F.dropout(F.relu(value), p=self.dropout, training=self.training)
                    for key, value in out.items()
                }
            x_dict = out
        return x_dict


def _make_conv(kind: str, hidden_channels: int, heads: int) -> nn.Module:
    if kind == "gat":
        return GATConv(
            (-1, -1),
            hidden_channels,
            heads=heads,
            concat=False,
            add_self_loops=False,
        )
    if kind == "sage":
        return SAGEConv((-1, -1), hidden_channels)
    raise ValueError(f"unknown convolution: {kind!r}")


class LinkPredictor(nn.Module):
    """Two-layer MLP over the concatenated endpoint embeddings."""

    def __init__(self, in_channels: int, hidden_channels: int | None = None) -> None:
        super().__init__()
        hidden_channels = hidden_channels or in_channels
        self.net = nn.Sequential(
            nn.Linear(in_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, src: Tensor, dst: Tensor) -> Tensor:
        return self.net(torch.cat([src, dst], dim=-1)).squeeze(-1)


class ADRLinkModel(nn.Module):
    """Encoder, GNN and predictor as one module, so a run saves one checkpoint."""

    def __init__(self, encoder: NodeEncoder, gnn: HeteroGNN, predictor: LinkPredictor) -> None:
        super().__init__()
        self.encoder = encoder
        self.gnn = gnn
        self.predictor = predictor

    def embed(self, edge_index_dict: dict[EdgeType, Tensor]) -> dict[str, Tensor]:
        return self.gnn(self.encoder(), edge_index_dict)

    def score(
        self,
        embeddings: dict[str, Tensor],
        edges: Tensor,
        src_type: str = "drug",
        dst_type: str = "side_effect",
    ) -> Tensor:
        return self.predictor(embeddings[src_type][edges[0]], embeddings[dst_type][edges[1]])

    def forward(self, edge_index_dict: dict[EdgeType, Tensor], edges: Tensor) -> Tensor:
        return self.score(self.embed(edge_index_dict), edges)


class FrequencyBaseline:
    """Score a pair by how many training drugs carry that side effect.

    This is the control the GNN must beat. If it does not, the reported AUC is
    measuring side-effect popularity and nothing else.
    """

    def __init__(self, num_side_effects: int) -> None:
        self.num_side_effects = num_side_effects
        self.counts = np.zeros(num_side_effects, dtype=np.float64)

    def fit(self, train_edges: np.ndarray) -> FrequencyBaseline:
        self.counts = np.bincount(train_edges[1], minlength=self.num_side_effects).astype(float)
        return self

    def predict(self, edges: np.ndarray) -> np.ndarray:
        return self.counts[edges[1]]


class MatrixFactorizationBaseline(nn.Module):
    """Plain dot-product matrix factorisation of the drug x side-effect matrix.

    A graph model that cannot beat this is not using the disease and gene
    relations for anything.
    """

    def __init__(self, num_drugs: int, num_side_effects: int, dim: int = 64) -> None:
        super().__init__()
        self.drug = nn.Embedding(num_drugs, dim)
        self.side_effect = nn.Embedding(num_side_effects, dim)
        self.drug_bias = nn.Embedding(num_drugs, 1)
        self.side_effect_bias = nn.Embedding(num_side_effects, 1)
        for embedding in (self.drug, self.side_effect):
            nn.init.normal_(embedding.weight, std=0.1)
        for bias in (self.drug_bias, self.side_effect_bias):
            nn.init.zeros_(bias.weight)

    def forward(self, edges: Tensor) -> Tensor:
        src, dst = edges[0], edges[1]
        dot = (self.drug(src) * self.side_effect(dst)).sum(-1)
        return dot + self.drug_bias(src).squeeze(-1) + self.side_effect_bias(dst).squeeze(-1)

"""Experiment configuration.

Every run is described by one :class:`Config`, loaded from a YAML file so that a
result in the paper can be traced back to the exact settings that produced it.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class DataConfig:
    """Where the raw files live and how much of the graph to use."""

    root: Path = Path("data")
    #: Fraction of drugs to keep (1.0 = all). Sampling is seeded.
    drug_sample_fraction: float = 1.0
    #: Drop side effects seen on fewer than this many drugs.
    min_side_effect_degree: int = 1
    #: Drop drugs with fewer than this many side effects.
    min_drug_degree: int = 1
    #: Keep only CTD chemical-disease rows with direct evidence.
    ctd_direct_evidence_only: bool = False
    #: Keep only human (tax id 9606) chemical-gene interactions.
    ctd_human_genes_only: bool = True


@dataclass
class FeatureConfig:
    """Node feature construction."""

    #: One of "random", "fingerprint". "fingerprint" needs SMILES for drugs and
    #: falls back to a learned embedding for drugs whose structure is unknown.
    drug: str = "fingerprint"
    fingerprint_bits: int = 1024
    fingerprint_radius: int = 2
    #: Width of the learned embedding used for non-drug node types.
    embedding_dim: int = 64


@dataclass
class SplitConfig:
    """How drug-side-effect edges are divided."""

    #: "random_edge" (transductive) or "cold_start_drug" (unseen drugs).
    strategy: str = "random_edge"
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    #: Negative sampling scheme: "uniform" or "frequency_matched".
    negatives: str = "frequency_matched"
    #: Negatives per positive in the evaluation sets.
    eval_negatives_per_positive: int = 1


@dataclass
class ModelConfig:
    name: str = "hetero_gat"
    #: Relations kept in the message-passing graph, for the relation ablation.
    #: Any of "causes", "associates", "interacts"; empty means all of them. The
    #: supervised relation itself is always available to the predictor.
    relations: list[str] = field(default_factory=list)
    hidden_channels: int = 64
    num_layers: int = 2
    heads: int = 1
    dropout: float = 0.5
    #: Skip connection around each convolution. Off reproduces the original
    #: notebook's architecture, which discarded each node's own embedding.
    residual: bool = True


@dataclass
class TrainConfig:
    epochs: int = 300
    lr: float = 1e-3
    weight_decay: float = 0.0
    patience: int = 20
    #: Metric watched for early stopping, one of "auprc", "auc".
    monitor: str = "auprc"


@dataclass
class Config:
    seed: int = 0
    device: str = "cpu"
    out_dir: Path = Path("runs")
    run_name: str = "default"
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        if overrides:
            raw = _deep_merge(raw, overrides)
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        return _build(cls, raw)

    def to_dict(self) -> dict[str, Any]:
        return _as_plain(dataclasses.asdict(self))


def _build(cls: type, raw: dict[str, Any]) -> Any:
    kwargs: dict[str, Any] = {}
    # ``from __future__ import annotations`` leaves field.type as a string, so
    # resolve the real types before deciding how to convert each value.
    hints = get_type_hints(cls)
    unknown = set(raw) - set(hints)
    if unknown:
        raise ValueError(f"unknown config keys for {cls.__name__}: {sorted(unknown)}")
    for name, value in raw.items():
        ftype = hints[name]
        if dataclasses.is_dataclass(ftype) and isinstance(value, dict):
            kwargs[name] = _build(ftype, value)
        elif ftype is Path:
            kwargs[name] = Path(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _as_plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _as_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value

"""End-to-end smoke test on the synthetic graph, no downloads needed."""

from adr.config import Config
from adr.synthetic import synthetic_graph
from adr.train import run


def _config(tmp_path, **overrides):
    raw = {
        "seed": 0,
        "device": "cpu",
        "out_dir": str(tmp_path / "runs"),
        "run_name": "smoke",
        "features": {"drug": "random"},
        "model": {"hidden_channels": 16, "num_layers": 2, "dropout": 0.0},
        "train": {"epochs": 3, "patience": 3, "monitor": "auprc"},
    }
    raw.update(overrides)
    return Config.from_dict(raw)


def test_run_writes_metrics(tmp_path):
    result = run(_config(tmp_path), graph=synthetic_graph(seed=3))

    assert (tmp_path / "runs" / "smoke" / "metrics.json").exists()
    assert (tmp_path / "runs" / "smoke" / "checkpoint.pt").exists()
    assert 0.0 <= result["test"]["auc"] <= 1.0
    assert result["test"]["num_positive"] > 0
    # The frequency control is scored on the same pairs, for comparison.
    assert "frequency_test" in result["baselines"]


def test_cold_start_run(tmp_path):
    config = _config(
        tmp_path,
        split={
            "strategy": "cold_start_drug",
            "val_fraction": 0.1,
            "test_fraction": 0.1,
            "negatives": "frequency_matched",
            "eval_negatives_per_positive": 1,
        },
    )
    result = run(config, graph=synthetic_graph(seed=4))
    assert result["split"].startswith("strategy=cold_start_drug")
    assert result["test"]["num_positive"] > 0


def test_cold_start_ranking_metrics_are_defined(tmp_path):
    """Held-out drugs must get their own negatives, or MRR and Recall@k are NaN."""
    import math

    config = _config(
        tmp_path,
        run_name="cold_start_ranking",
        split={
            "strategy": "cold_start_drug",
            "val_fraction": 0.2,
            "test_fraction": 0.2,
            "negatives": "frequency_matched",
            "eval_negatives_per_positive": 5,
        },
    )
    result = run(config, graph=synthetic_graph(seed=5))
    assert not math.isnan(result["test"]["mrr"])
    assert not math.isnan(result["test"]["recall@5"])

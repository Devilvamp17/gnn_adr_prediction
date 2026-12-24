"""Command line entry point.

    python -m adr.cli train --config configs/baseline_random_features.yaml
    python -m adr.cli train --config configs/base.yaml --set seed=1 \
        --set split.strategy=cold_start_drug
    python -m adr.cli graph --config configs/base.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from adr.config import Config


def _parse_override(text: str) -> dict[str, Any]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"--set expects key=value, got {text!r}")
    key, raw = text.split("=", 1)
    value: Any = raw
    for caster in (int, float):
        try:
            value = caster(raw)
            break
        except ValueError:
            continue
    else:
        if raw.lower() in {"true", "false"}:
            value = raw.lower() == "true"
    out: dict[str, Any] = {}
    cursor = out
    parts = key.split(".")
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value
    return out


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="adr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("train", "train one configuration and write metrics"),
        ("graph", "build the graph and print its size"),
    ):
        sub_parser = sub.add_parser(name, help=help_text)
        sub_parser.add_argument("--config", type=Path, required=True)
        sub_parser.add_argument(
            "--set",
            dest="overrides",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="override a config value, e.g. --set train.epochs=5",
        )

    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {}
    for item in args.overrides:
        _merge(overrides, _parse_override(item))
    config = Config.from_yaml(args.config, overrides)

    if args.command == "graph":
        from adr.data.graph import build_graph

        graph = build_graph(config.data, seed=config.seed)
        print(graph.summary())
        return 0

    from adr.train import run

    result = run(config)
    print(json.dumps({"val": result["val"], "test": result["test"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

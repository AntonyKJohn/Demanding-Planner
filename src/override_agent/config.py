"""Config loading. Policy values are read from YAML and exposed with attribute access."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def _box(obj: Any) -> Any:
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _box(v) for k, v in obj.items()})
    return obj


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_policy(config_dir: Path | str | None = None, overrides: dict | None = None) -> SimpleNamespace:
    """Load policy.yaml. `overrides` is a nested dict merged on top (used by the sweep)."""
    cfg = _load_yaml(Path(config_dir or DEFAULT_CONFIG_DIR) / "policy.yaml")
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return _box(cfg)


def load_columns(config_dir: Path | str | None = None) -> dict:
    return _load_yaml(Path(config_dir or DEFAULT_CONFIG_DIR) / "columns.yaml")


def load_events(config_dir: Path | str | None = None) -> dict:
    return _load_yaml(Path(config_dir or DEFAULT_CONFIG_DIR) / "events.yaml")


def _deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def to_plain(obj: Any) -> Any:
    """Convert a boxed policy back to plain dicts (for run-report snapshots)."""
    if isinstance(obj, SimpleNamespace):
        return {k: to_plain(v) for k, v in vars(obj).items()}
    return obj


def load_agent_config(config_dir: Path | str | None = None) -> SimpleNamespace:
    return _box(_load_yaml(Path(config_dir or DEFAULT_CONFIG_DIR) / "agents.yaml"))


def load_outcome_config(config_dir: Path | str | None = None) -> SimpleNamespace:
    return _box(_load_yaml(Path(config_dir or DEFAULT_CONFIG_DIR) / "outcomes.yaml"))

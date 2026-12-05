"""Loading of the YAML configs with optional overrides (e.g. for the simulation)."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def deep_merge(base: dict, overrides: dict) -> dict:
    """Return a copy of base with the values of overrides (nested dicts merged).

    Args:
        base: Config.
        overrides: Values to replace, nested sections are merged key by key.

    Returns:
        The merged config.
    """
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path, overrides_path: str | Path | None = None) -> dict:
    """Load a YAML config and merge an optional override file into it.

    Args:
        path: Config file.
        overrides_path: File with the values to replace (None or "": none).

    Returns:
        The config.
    """
    with Path(path).open() as file:
        config = yaml.safe_load(file)
    if overrides_path:
        with Path(overrides_path).open() as file:
            config = deep_merge(config, yaml.safe_load(file) or {})
    return config

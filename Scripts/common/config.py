"""Reads the pipeline configuration.

    from Scripts.common.config import config_from_cli
    from Scripts.common.paths import RunLayout

    cfg = config_from_cli()
    layout = RunLayout(cfg)

A step takes one flag, --config, and reads every setting from the file it
names:

    python Scripts/verify.py
    python Scripts/verify.py --config configs/smoke.yaml
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "default.yaml"

_ENV_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: str) -> str:
    """Expand ${VAR} and ${VAR:-fallback}, leaving unset bare vars untouched."""

    def replace(match: re.Match[str]) -> str:
        name, fallback = match.group(1), match.group(2)
        env = os.environ.get(name)
        if env:
            return env
        if fallback is not None:
            return fallback
        return match.group(0)

    return _ENV_VAR.sub(replace, value)


class Config:
    """Attribute access over the merged YAML.

    Nested mappings come back as Config, so `cfg.verify.workers` reads the way
    the file is written. Strings are env-expanded on the way out.
    """

    def __init__(
        self,
        data: dict,
        source: Path | None = None,
        section: str = "",
    ) -> None:
        self._data = data
        self._section = section
        # Provenance: which file produced this object.
        self.source_config = source

    # --- reading -----------------------------------------------------------

    def __getattr__(self, name: str) -> Any:
        # Only reached when normal attribute lookup fails, i.e. for config keys.
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._wrap(name, self._data[name])
        except KeyError:
            raise AttributeError(self._missing(name)) from None

    def get(self, name: str, default: Any = None) -> Any:
        """Read a key that the config is allowed not to have."""
        if name not in self._data:
            return default
        return self._wrap(name, self._data[name])

    def _wrap(self, name: str, value: Any) -> Any:
        if isinstance(value, dict):
            where = f"{self._section}.{name}" if self._section else name
            return Config(value, self.source_config, where)
        if isinstance(value, str):
            return expand_env(value)
        return value

    def _missing(self, name: str) -> str:
        where = f"section '{self._section}'" if self._section else "the top level"
        known = ", ".join(sorted(self._data)) or "(empty)"
        return (
            f"No key {name!r} in {where} of {self.source_config or 'the config'}.\n"
            f"  available: {known}"
        )

    def to_dict(self) -> dict:
        """The raw merged mapping, unexpanded. For snapshotting a run, not for
        reading settings - use attribute access for that."""
        return self._data

    def __repr__(self) -> str:
        where = self._section or "config"
        return f"<Config {where}: {', '.join(sorted(self._data))}>"


# --- loading ---------------------------------------------------------------------


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml_chain(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    """Read a YAML config, resolving a chain of `extends:` parents first."""
    path = path.resolve()
    if path in seen:
        chain = " -> ".join(p.name for p in (*seen, path))
        raise SystemExit(f"Circular 'extends' in config: {chain}")
    if not path.exists():
        raise SystemExit(f"Config not found: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"Config must be a mapping at the top level: {path}")

    parent_ref = data.pop("extends", None)
    if parent_ref is None:
        return data
    # 'extends' is resolved relative to the file that declares it.
    parent = _read_yaml_chain(path.parent / str(parent_ref), (*seen, path))
    return _deep_merge(parent, data)


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    return Config(_read_yaml_chain(Path(path)), source=Path(path))


def config_from_cli(description: str | None = None, argv: list[str] | None = None) -> Config:
    """The config named on the command line, else the default.

    --config is the only flag a step takes. Everything else is a config key, so
    a run is described by one file that can be read months later, rather than by
    a file plus whatever flags happened to be typed alongside it.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Pipeline config YAML (default: {DEFAULT_CONFIG.relative_to(REPO_ROOT)}).",
    )
    args = parser.parse_args(argv)
    return load_config(args.config)

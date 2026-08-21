"""Load pipeline settings from YAML with inheritance and environment expansion.

Typical use, from a step:

    cfg, step, layout = load_step(__file__, __doc__)   # see common/paths.py
    workers = step.workers

Nested mappings support attribute access, such as ``cfg.verify.workers``.
"""

# Refactored by OpenAI Codex on 2026-08-15.
# OpenAI. (2026). Codex [AI coding agent]. https://developers.openai.com/codex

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
    """Attribute access over a merged YAML mapping.

    Nested mappings come back as Config, so `cfg.verify.workers` reads the way
    the file is written. Strings are env-expanded on the way out.
    """

    def __init__(
        self,
        data: dict[str, Any],
        source: Path | None = None,
        section: str = "",
    ) -> None:
        self._data = data
        self._section = section
        self.source_config = source

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._wrap(name, self._data[name])
        except KeyError:
            where = f"section '{self._section}'" if self._section else "the top level"
            known = ", ".join(sorted(self._data)) or "(empty)"
            raise AttributeError(
                f"No key {name!r} in {where} of {self.source_config or 'the config'}.\n"
                f"  available: {known}"
            ) from None

    def _wrap(self, name: str, value: Any) -> Any:
        if isinstance(value, dict):
            section = f"{self._section}.{name}" if self._section else name
            return Config(value, self.source_config, section)
        if isinstance(value, str):
            return expand_env(value)
        return value

    def to_dict(self) -> dict[str, Any]:
        return dict(self._data)


def _deep_merge(
    base: dict[str, Any],
    override: dict[str, Any],
) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml_chain(
    path: Path,
    seen: tuple[Path, ...] = (),
) -> dict[str, Any]:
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
    parent = _read_yaml_chain(path.parent / str(parent_ref), (*seen, path))
    return _deep_merge(parent, data)


def model_key(cfg: Config) -> str:
    """The key inside responses{} that every step reads and writes.

    One hard source of truth. It used to be derived from model.name in five
    places with three different rules - split("/")[1], rsplit("/", 1)[-1] and a
    scan of the records - which disagreed on local paths and on names without a
    slash, and which meant setting model_key in the config changed nothing in
    half the pipeline.
    """
    key = cfg.model_key
    if not key:
        raise SystemExit(
            "model_key is not set. It names the key inside responses{} that "
            f"generate.py writes and every later step reads (e.g. "
            f"{str(cfg.model.name).rsplit('/', 1)[-1]!r}); set it in "
            f"{cfg.source_config or 'the config'}."
        )
    return str(key)


def config_from_cli(description: str | None = None, argv: list[str] | None = None) -> Config:
    """Load the config named by ``--config``, or the default config.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Pipeline config YAML (default: {DEFAULT_CONFIG.relative_to(REPO_ROOT)}).",
    )
    args = parser.parse_args(argv)
    source = args.config.expanduser().resolve()
    return Config(_read_yaml_chain(source), source=source)

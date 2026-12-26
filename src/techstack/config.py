from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


class ConfigError(ValueError):
    """Raised when the configuration is missing or invalid."""


@dataclass(frozen=True)
class BoardConfig:
    token: str
    company: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class ReportDefaults:
    location: str | None = None
    role_title_regex: str | None = None


@dataclass(frozen=True)
class AppConfig:
    source: str
    boards: tuple[BoardConfig, ...]
    report_defaults: ReportDefaults
    path: Path | None = None


DEFAULT_DATABASE_URL = "postgresql+psycopg://techstack:techstack@localhost:5432/techstack"


def get_database_url(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    load_dotenv(override=False)
    return (
        os.environ.get("TECHSTACK_DATABASE_URL")
        or os.environ.get("DATABASE_URL")
        or DEFAULT_DATABASE_URL
    )


def resolve_config_path(explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit)
    load_dotenv(override=False)
    env_path = os.environ.get("TECHSTACK_CONFIG")
    if env_path:
        return Path(env_path)
    candidates = [
        Path("config/boards.yaml"),
        Path(__file__).resolve().parents[2] / "config" / "boards.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_config(path: str | Path | None = None) -> AppConfig:
    config_path = resolve_config_path(path)
    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config file {config_path}: {exc}") from exc
    try:
        raw: Any = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"config in {config_path} must be a mapping")

    source = raw.get("source") or "greenhouse"
    if source != "greenhouse":
        raise ConfigError(
            f"unsupported source {source!r}; only 'greenhouse' is implemented"
        )

    raw_boards = raw.get("boards")
    if not isinstance(raw_boards, list) or not raw_boards:
        raise ConfigError("config must define a non-empty 'boards' list")

    boards: list[BoardConfig] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_boards):
        if not isinstance(item, dict):
            raise ConfigError(f"boards[{index}] must be a mapping")
        token = item.get("token")
        if not isinstance(token, str) or not token.strip():
            raise ConfigError(f"boards[{index}] is missing a string 'token'")
        token = token.strip()
        if token in seen:
            raise ConfigError(f"duplicate board token {token!r}")
        seen.add(token)
        company = item.get("company")
        if company is not None and (not isinstance(company, str) or not company.strip()):
            raise ConfigError(
                f"boards[{index}].company must be a non-empty string when provided"
            )
        note = item.get("note")
        boards.append(
            BoardConfig(
                token=token,
                company=company.strip() if company else None,
                note=note if isinstance(note, str) else None,
            )
        )

    defaults_raw = raw.get("report_defaults") or {}
    if not isinstance(defaults_raw, dict):
        raise ConfigError("report_defaults must be a mapping")
    location = defaults_raw.get("location")
    if location is not None and not isinstance(location, str):
        raise ConfigError("report_defaults.location must be a string")
    role_title_regex = defaults_raw.get("role_title_regex")
    if role_title_regex is not None and not isinstance(role_title_regex, str):
        raise ConfigError("report_defaults.role_title_regex must be a string")

    return AppConfig(
        source=source,
        boards=tuple(boards),
        report_defaults=ReportDefaults(
            location=location or None,
            role_title_regex=role_title_regex or None,
        ),
        path=config_path,
    )

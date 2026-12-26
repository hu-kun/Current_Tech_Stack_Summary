"""Load the reviewed skill names and aliases used for evaluation."""
from __future__ import annotations

from pathlib import Path

import yaml

from .extraction import normalize_skill


class VocabularyError(ValueError):
    """The vocabulary cannot be read or contains conflicting names."""


def _skill_key(value: object, *, context: str) -> str:
    if not isinstance(value, str):
        raise VocabularyError(f"{context} must be a skill name")
    key = normalize_skill(value)[0]
    if not key:
        raise VocabularyError(f"{context} must contain a skill name")
    return key


def load_skill_vocabulary(path: str | Path) -> dict[str, str]:
    """Map normalized names and explicit aliases to normalized canonical names."""
    source = Path(path)
    try:
        document = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise VocabularyError(f"cannot load skill vocabulary {source}: {exc}") from exc
    if (
        not isinstance(document, dict)
        or type(document.get("version")) is not int
        or document["version"] != 1
    ):
        raise VocabularyError(f"{source} must be a version 1 skill vocabulary")
    groups = document.get("groups")
    if not isinstance(groups, list) or not groups:
        raise VocabularyError(f"{source} must contain a nonempty 'groups' list")

    canonical: set[str] = set()
    keys: dict[str, str] = {}
    for group_number, group in enumerate(groups, start=1):
        context = f"{source}, group {group_number}"
        if not isinstance(group, dict) or not isinstance(group.get("skills"), list):
            raise VocabularyError(f"{context} must contain a 'skills' list")
        for entry_number, entry in enumerate(group["skills"], start=1):
            entry_context = f"{context}, skill {entry_number}"
            if not isinstance(entry, dict):
                raise VocabularyError(f"{entry_context} must be a mapping")
            name = entry.get("name")
            key = _skill_key(name, context=f"{entry_context} name")
            if key in canonical:
                raise VocabularyError(f"{entry_context} repeats canonical skill {name!r}")
            canonical.add(key)
            aliases = entry.get("aliases", [])
            if not isinstance(aliases, list):
                raise VocabularyError(f"{entry_context} aliases must be a list")
            for term in [name, *aliases]:
                term_key = _skill_key(term, context=f"{entry_context} name or alias")
                previous = keys.setdefault(term_key, key)
                if previous != key:
                    raise VocabularyError(
                        f"{entry_context} maps {term!r} to both {previous!r} and {key!r}"
                    )
    if not canonical:
        raise VocabularyError(f"{source} must contain at least one skill")
    return keys

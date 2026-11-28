"""Saved collection groups / scopes.

A group is a named bundle of collection IDs the UI can select in one click —
e.g. ``ldmx + pflib + greenpt`` instead of ticking every collection. Groups
are persisted to ``collection/groups.json``.

Two mechanisms, both fed by a single resolver used by app and tests:
- Built-in prefix groups, auto-computed from existing collection IDs:
  every distinct leading part before a ``-`` acts as a group key.
- Custom groups saved by the user.

Stored groups keep stale collection IDs around (so groups survive builds
that temporarily remove a collection), but resolution only ever returns
collections that are currently indexed.
"""

import json
from pathlib import Path
import re

GROUPS_FILE = Path("collection") / "groups.json"


def load_groups():
    """All stored groups as ``{group_name: [collection_id, …]}``."""
    try:
        with open(GROUPS_FILE, encoding="utf-8") as f:
            groups = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return groups if isinstance(groups, dict) else {}


def save_group(name, collection_ids):
    """Create or replace a group. Raises on empty names or empty selections."""
    name = (name or "").strip()
    if not name:
        raise ValueError("Group name must not be empty")
    ids = list(dict.fromkeys(str(c) for c in collection_ids if str(c).strip()))
    if not ids:
        raise ValueError(f"Group '{name}' needs at least one collection")
    groups = load_groups()
    groups[name] = ids
    GROUPS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(GROUPS_FILE, "w", encoding="utf-8") as f:
        json.dump(groups, f, ensure_ascii=False, indent=2)
    return name


def delete_group(name):
    """Remove a group; returns True when it existed."""
    groups = load_groups()
    if name not in groups:
        return False
    del groups[name]
    GROUPS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(GROUPS_FILE, "w", encoding="utf-8") as f:
        json.dump(groups, f, ensure_ascii=False, indent=2)
    return True


def rename_group(old_name, new_name):
    """Rename a group, preserving member order. Returns the new name."""
    new_name = (new_name or "").strip()
    if not new_name:
        raise ValueError("Group name must not be empty")
    groups = load_groups()
    if old_name not in groups:
        raise KeyError(f"No such group: {old_name!r}")
    groups[new_name] = groups.pop(old_name)
    GROUPS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(GROUPS_FILE, "w", encoding="utf-8") as f:
        json.dump(groups, f, ensure_ascii=False, indent=2)
    return new_name


def _prefix_of(collection_id):
    """Leading part of a collection ID before the first ``-`` (or whole ID)."""
    return collection_id.split("-", 1)[0] or collection_id


def builtin_groups(available_ids):
    """Derive prefix groups from the currently indexed collections.

    Only prefixes covering at least two collections become a group, so lone
    collections don't produce noise. Returns ``{prefix: sorted [ids]}``.
    """
    buckets = {}
    for collection_id in available_ids:
        buckets.setdefault(_prefix_of(collection_id), []).append(collection_id)
    return {
        prefix: sorted(ids)
        for prefix, ids in sorted(buckets.items())
        if len(ids) >= 2
    }

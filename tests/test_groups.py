import json

import pytest

import zotero_search.groups as groups


@pytest.fixture(autouse=True)
def groups_in_tmp(tmp_path, monkeypatch):
    """Point GROUPS_FILE at a per-test temp dir."""
    monkeypatch.setattr(groups, "GROUPS_FILE", tmp_path / "collection" / "groups.json")
    return tmp_path / "collection" / "groups.json"


def test_save_and_load_roundtrip():
    groups.save_group("ldmx+pflib", ["ldmx-sw-code", "pflib-code", "pflib-code"])
    assert groups.load_groups() == {"ldmx+pflib": ["ldmx-sw-code", "pflib-code"]}


def test_save_group_rejects_empty_name():
    with pytest.raises(ValueError, match="empty"):
        groups.save_group("   ", ["any"])


def test_save_group_rejects_empty_members():
    with pytest.raises(ValueError, match="at least one"):
        groups.save_group("a", [])


def test_save_group_deduplicates_members():
    groups.save_group("dup", ["b", "b", "a", "b"])
    assert groups.load_groups()["dup"] == ["b", "a"]


def test_delete_group():
    groups.save_group("gone", ["x"])
    assert groups.delete_group("gone") is True
    assert groups.load_groups() == {}
    assert groups.delete_group("gone") is False


def test_rename_group_preserves_members():
    groups.save_group("old", ["a", "b"])
    new_name = groups.rename_group("old", "new")
    assert new_name == "new"
    assert groups.load_groups() == {"new": ["a", "b"]}
    with pytest.raises(KeyError):
        groups.rename_group("missing", "other")


def test_rename_group_rejects_empty_name():
    groups.save_group("old", ["a"])
    with pytest.raises(ValueError):
        groups.rename_group("old", "  ")


def test_load_groups_tolerates_bad_file():
    groups_file = groups.GROUPS_FILE
    groups_file.parent.mkdir(parents=True, exist_ok=True)
    groups_file.write_text("{not json", encoding="utf-8")
    assert groups.load_groups() == {}


def test_load_groups_tolerates_missing_file():
    assert groups.load_groups() == {}


def test_builtin_groups_require_two_plus_members():
    ids = ["ldmx-code", "ldmx-pdfs", "solo"]
    assert groups.builtin_groups(ids) == {"ldmx": ["ldmx-code", "ldmx-pdfs"]}


def test_builtin_groups_use_prefix_before_first_dash():
    ids = ["pflib-code", "pflib-wiki-md", "zotero-pdfs", "zotero-search-code"]
    result = groups.builtin_groups(ids)
    assert result == {
        "pflib": ["pflib-code", "pflib-wiki-md"],
        "zotero": ["zotero-pdfs", "zotero-search-code"],
    }


def test_builtin_groups_empty_for_no_collections():
    assert groups.builtin_groups([]) == {}


def test_builtin_groups_hardcoded_combinations():
    """ldmx + pflib, pflib alone, ldmx + pflib + tlhe all resolve to expected sets."""
    saved_ids = [
        "ldmx-articles-pdfs",
        "ldmx-sw-code",
        "pflib-code",
        "pflib-wiki-md",
        "tlhe",
        "tlhe-gpt",
    ]
    prefix_groups = groups.builtin_groups(saved_ids)

    ldmx = prefix_groups["ldmx"]
    pflib = prefix_groups["pflib"]

    groups.save_group("ldmx+pflib", [*ldmx, *pflib])
    groups.save_group("ldmx+pflib+tlhe", [*ldmx, *pflib, *prefix_groups["tlhe"]])

    saved = groups.load_groups()
    assert saved["ldmx+pflib"] == [
        "ldmx-articles-pdfs",
        "ldmx-sw-code",
        "pflib-code",
        "pflib-wiki-md",
    ]
    # Union preserves first-seen order, no duplicates.
    assert saved["ldmx+pflib+tlhe"] == [
        "ldmx-articles-pdfs",
        "ldmx-sw-code",
        "pflib-code",
        "pflib-wiki-md",
        "tlhe",
        "tlhe-gpt",
    ]

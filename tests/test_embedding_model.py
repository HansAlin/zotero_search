import json

from zotero_search.main import resolve_embedding_model


def test_resolve_embedding_model_uses_collection_metadata(tmp_path, monkeypatch):
    collection_dir = tmp_path / "collection"
    collection_dir.mkdir()
    (collection_dir / "metadata.json").write_text(
        json.dumps({"embedding_model": "BAAI/bge-small-en-v1.5"}),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)

    assert resolve_embedding_model() == "BAAI/bge-small-en-v1.5"

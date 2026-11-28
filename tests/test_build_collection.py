import json

import numpy as np
import pytest

import zotero_search.build as build_module
from zotero_search.vector_index import VectorIndex


@pytest.mark.parametrize(
    ("existing_model", "expected_message"),
    [
        ("BAAI/bge-large-en-v1.5", "This collection uses"),
        ("BAAI/bge-small-en-v1.5", "index expects 1024-dimensional"),
    ],
)
def test_build_collection_rejects_incompatible_existing_index(
    tmp_path, monkeypatch, existing_model, expected_message
):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    collection_dir = tmp_path / "collection" / "test-collection"
    collection_dir.mkdir(parents=True)
    (collection_dir / "chunks.json").write_text("[]", encoding="utf-8")
    (collection_dir / "metadata.json").write_text(
        json.dumps(
            {
                "chunking_version": build_module.CHUNKING_VERSION,
                "embedding_model": existing_model,
                "backend": "local",
            }
        ),
        encoding="utf-8",
    )
    existing_index = VectorIndex()
    existing_index.build(np.zeros((1, 1024), dtype="float32"))
    existing_index.save(collection_dir / "index.faiss")

    class FakeCollection:
        def __init__(self, *args, **kwargs):
            pass

        def load(self, folder):
            pass

        def prune(self, data_dir):
            return [], []

        def build(self):
            return [{"text": "new chunk"}]

    class FakeEmbedder:
        def __init__(self, model_name, backend):
            self.model_name = model_name

        def encode(self, chunks):
            return np.zeros((1, 384), dtype="float32")

    monkeypatch.setattr(build_module, "Collection", FakeCollection)
    monkeypatch.setattr(build_module, "Embedder", FakeEmbedder)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match=expected_message):
        build_module.build_collection(
            data_dir=source_dir,
            model_name="BAAI/bge-small-en-v1.5",
            backend="local",
            source="notes",
            collection_name="test-collection",
        )

    unchanged_index = VectorIndex()
    unchanged_index.load(collection_dir / "index.faiss")
    assert unchanged_index.index.d == 1024
    assert unchanged_index.index.ntotal == 1

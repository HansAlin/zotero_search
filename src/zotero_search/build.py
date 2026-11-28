import json
from pathlib import Path
import os
import re

from zotero_search.collection import Collection
from zotero_search.embedder import Embedder
from zotero_search.vector_index import VectorIndex

DATA_PATH = "data"
CHUNKING_VERSION = 6

# source -> (folder, file globs, chunker)
SOURCES = {
    "pdfs": {"dir": "data", "globs": ["*.pdf"], "chunker": "pdf"},
    "code": {
        "dir": "code",
        "globs": [
            "*.py",
            "*.js",
            "*.ts",
            "*.c",
            "*.cc",
            "*.cpp",
            "*.cxx",
            "*.h",
            "*.hh",
            "*.hpp",
            "*.hxx",
        ],
        "chunker": "code",
    },
    "notes": {"dir": "notes", "globs": ["*.md", "*.txt"], "chunker": "markdown"},
}


def suggest_collection_name(data_dir, source):
    src = SOURCES[source]
    data_path = Path(data_dir)
    if data_path.is_file():
        filetypes = {data_path.suffix.lower().lstrip(".")}
        name = data_path.parent.resolve().name
    else:
        filetypes = {
            path.suffix.lower().lstrip(".")
            for glob in src["globs"]
            for path in data_path.rglob(glob)
        }
        name = data_path.resolve().name
    if source == "notes" and filetypes == {"md"}:
        type_label = "md"
    elif source == "notes" and filetypes == {"txt"}:
        type_label = "txt"
    else:
        type_label = source
    return f"{name} {type_label}"


def build_collection(
    data_dir="data",
    model_name="BAAI/bge-small-en-v1.5",
    backend="local",
    source="pdfs",
    collection_name=None,
    force_rebuild=False,
):
    src = SOURCES[source]
    data_path = Path(data_dir)
    if data_path.is_file():
        allowed_extensions = {Path(glob).suffix.lower() for glob in src["globs"]}
        if data_path.suffix.lower() not in allowed_extensions:
            raise ValueError(
                f"File '{data_path}' is not supported by source '{source}'"
            )
    elif not data_path.is_dir():
        raise FileNotFoundError(f"Source path does not exist: {data_path}")

    if collection_name is None:
        collection_name = suggest_collection_name(data_path, source)

    collection_id = re.sub(r"[^a-z0-9]+", "-", collection_name.lower()).strip("-")
    if not collection_id:
        raise ValueError("Collection name must contain at least one letter or number")

    coll_dir = Path("collection") / collection_id
    coll_dir.mkdir(parents=True, exist_ok=True)
    index_path = coll_dir / "index.faiss"
    metadata_path = coll_dir / "metadata.json"
    old_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    rebuild_required = force_rebuild or (
        (coll_dir / "chunks.json").exists()
        and old_metadata.get("chunking_version", 1) < CHUNKING_VERSION
    )
    if not rebuild_required and index_path.exists():
        existing_model = old_metadata.get("embedding_model")
        existing_backend = old_metadata.get("backend", "local")
        if existing_model and (existing_model, existing_backend) != (
            model_name,
            backend,
        ):
            raise ValueError(
                f"This collection uses {existing_model} ({existing_backend}), "
                f"but the update uses {model_name} ({backend}). "
                "Enable 'Rebuild collection from source' to replace the index."
            )

    collection = Collection(data_path, source=source, globs=src["globs"])
    if (coll_dir / "chunks.json").exists() and not rebuild_required:
        collection.load(coll_dir)

    removed_paper_ids, removed_chunk_positions = collection.prune(data_path)

    new_chunks = collection.build()

    embedder = Embedder(model_name=model_name, backend=backend)
    if new_chunks:
        new_embeddings = embedder.encode(new_chunks)
        index = VectorIndex()

        if rebuild_required or not index_path.exists():
            index.build(new_embeddings)
        else:
            index.load(index_path)
            if index.index.d != new_embeddings.shape[1]:
                raise ValueError(
                    f"This collection's index expects {index.index.d}-dimensional "
                    f"embeddings, but the selected model produces "
                    f"{new_embeddings.shape[1]}. Enable 'Rebuild collection from "
                    "source' to replace the index."
                )
            index.remove(removed_chunk_positions)
            index.add(new_embeddings)

        collection.save(coll_dir)
        index.save(index_path)
    elif removed_paper_ids and index_path.exists():
        index = VectorIndex()
        index.load(index_path)
        index.remove(removed_chunk_positions)
        index.save(index_path)

    if removed_paper_ids and not new_chunks:
        collection.save(coll_dir)

    metadata = old_metadata
    metadata.update(
        {
            "source": source,
            "collection_id": collection_id,
            "collection_name": collection_name,
            "data_dir": str(data_path),
            "normalized": True,
            "num_papers": len(collection.papers),
            "num_chunks": len(collection.chunks),
            "chunking_version": CHUNKING_VERSION,
        }
    )
    if new_chunks:
        metadata["embedding_model"] = embedder.model_name
        metadata["backend"] = backend
        metadata["embedding_dimension"] = int(new_embeddings.shape[1])

    with open(coll_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "papers": len(collection.papers),
        "chunks": len(collection.chunks),
        "new_chunks": len(new_chunks),
        "source": source,
        "collection_id": collection_id,
        "collection_name": collection_name,
    }


if __name__ == "__main__":
    # -------------------------
    # Load existing collection
    # -------------------------

    collection = Collection(DATA_PATH)

    if (COLLECTION_PATH / "chunks.json").exists():
        print("Loading existing collection...")

        collection.load(COLLECTION_PATH)

    # -------------------------
    # Find new papers
    # -------------------------

    new_chunks = collection.build()

    print(f"Papers: {len(collection.papers)}")

    print(f"Chunks: {len(collection.chunks)}")

    print(f"New chunks: {len(new_chunks)}")

    # -------------------------
    # Nothing new
    # -------------------------

    if not new_chunks:
        print("No new papers found.")

        exit()

    # -------------------------
    # Create embeddings
    # -------------------------

    embedder = Embedder(
        backend=os.getenv("ZOTERO_EMBEDDER_BACKEND", "local"),
        model_name=os.getenv("ZOTERO_EMBEDDER_MODEL", "BAAI/bge-large-en-v1.5"),
    )

    new_embeddings = embedder.encode(new_chunks)

    print(f"New embedding shape: {new_embeddings.shape}")

    # -------------------------
    # Load or create FAISS index
    # -------------------------

    index = VectorIndex()

    index_path = COLLECTION_PATH / "index.faiss"

    if index_path.exists():
        print("Loading existing FAISS index...")

        index.load(index_path)

        index.add(new_embeddings)

    else:
        print("Creating new FAISS index...")

        index.build(new_embeddings)

    # -------------------------
    # Save collection
    # -------------------------

    collection.save(COLLECTION_PATH)

    index.save(index_path)

    # -------------------------
    # Save metadata
    # -------------------------

    metadata = {
        "embedding_model": embedder.model_name,
        "backend": os.getenv("ZOTERO_EMBEDDER_BACKEND", "local"),
        "embedding_dimension": int(new_embeddings.shape[1]),
        "normalized": True,
        "num_papers": len(collection.papers),
        "num_chunks": len(collection.chunks),
    }

    with open(COLLECTION_PATH / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Collection saved.")

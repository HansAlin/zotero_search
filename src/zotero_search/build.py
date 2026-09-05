import json
from pathlib import Path
import os

from zotero_search.collection import Collection
from zotero_search.embedder import Embedder
from zotero_search.vector_index import VectorIndex


COLLECTION_PATH = Path("collection")
DATA_PATH = "data"


def build_collection(
    data_dir="data", model_name="BAAI/bge-small-en-v1.5", backend="local"
):
    collection = Collection(data_dir)

    if (Path("collection") / "chunks.json").exists():
        collection.load("collection")

    # ------------------------------------------------
    # Remove papers whose PDFs were deleted
    # ------------------------------------------------

    removed_paper_ids, removed_chunk_positions = collection.prune(data_dir)

    index = VectorIndex()
    index_path = Path("collection/index.faiss")

    if removed_paper_ids and index_path.exists():
        index.load(index_path)
        index.remove(removed_chunk_positions)
        index.save(index_path)

    new_chunks = collection.build()

    if not new_chunks:
        return {
            "papers": len(collection.papers),
            "chunks": len(collection.chunks),
            "new_chunks": 0,
        }

    embedder = Embedder(model_name=model_name, backend=backend)

    if new_chunks:
        new_embeddings = embedder.encode(new_chunks)

    if not index_path.exists():
        if not new_chunks:
            raise RuntimeError("No collection found and no new papers to index.")
        index.build(new_embeddings)
    elif new_chunks:
        index.add(new_embeddings)

    collection.save("collection")
    index.save(index_path)

    metadata = {
        "embedding_model": embedder.model_name,
        "backend": backend,
        "embedding_dimension": int(new_embeddings.shape[1]),
        "normalized": True,
    }
    with open(Path("collection") / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "papers": len(collection.papers),
        "chunks": len(collection.chunks),
        "new_chunks": len(new_chunks),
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

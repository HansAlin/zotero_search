import json
from pathlib import Path

from zotero_search.collection import Collection
from zotero_search.embedder import Embedder
from zotero_search.vector_index import VectorIndex


COLLECTION_PATH = Path("collection")
DATA_PATH = "data"


if __name__ == "__main__":

    # -------------------------
    # Load existing collection
    # -------------------------

    collection = Collection(DATA_PATH)

    if (COLLECTION_PATH / "chunks.json").exists():

        print("Loading existing collection...")

        collection.load(
            COLLECTION_PATH
        )

    # -------------------------
    # Find new papers
    # -------------------------

    new_chunks = collection.build()

    print(
        f"Papers: {len(collection.papers)}"
    )

    print(
        f"Chunks: {len(collection.chunks)}"
    )

    print(
        f"New chunks: {len(new_chunks)}"
    )

    # -------------------------
    # Nothing new
    # -------------------------

    if not new_chunks:

        print("No new papers found.")

        exit()

    # -------------------------
    # Create embeddings
    # -------------------------

    embedder = Embedder()

    new_embeddings = embedder.encode(
        new_chunks
    )

    print(
        f"New embedding shape: "
        f"{new_embeddings.shape}"
    )

    # -------------------------
    # Load or create FAISS index
    # -------------------------

    index = VectorIndex()

    index_path = (
        COLLECTION_PATH / "index.faiss"
    )

    if index_path.exists():

        print("Loading existing FAISS index...")

        index.load(index_path)

        index.add(
            new_embeddings
        )

    else:

        print("Creating new FAISS index...")

        index.build(
            new_embeddings
        )

    # -------------------------
    # Save collection
    # -------------------------

    collection.save(
        COLLECTION_PATH
    )

    index.save(
        index_path
    )

    # -------------------------
    # Save metadata
    # -------------------------

    metadata = {
        "embedding_model": embedder.model_name,
        "embedding_dimension": int(
            new_embeddings.shape[1]
        ),
        "normalized": True,
        "num_papers": len(
            collection.papers
        ),
        "num_chunks": len(
            collection.chunks
        )
    }

    with open(
        COLLECTION_PATH / "metadata.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=2
        )

    print("Collection saved.")
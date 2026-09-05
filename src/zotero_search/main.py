from zotero_search.embedder import Embedder
from zotero_search.vector_index import VectorIndex

import json
from pathlib import Path

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"


def collection_exists(path="collection"):
    return all(
        __import__("pathlib").Path(path).joinpath(name).exists()
        for name in ("chunks.json", "papers.json", "index.faiss")
    )


def load_chunks(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_embedding_model(path="collection/metadata.json"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except FileNotFoundError:
        return DEFAULT_EMBEDDING_MODEL

    return metadata.get("embedding_model", DEFAULT_EMBEDDING_MODEL)

def resolve_embedding_model_and_backend():
    metadata_path = Path("collection") / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
        return metadata.get("embedding_model", "BAAI/bge-small-en-v1.5"), \
               metadata.get("backend", "local")
    return "BAAI/bge-small-en-v1.5", "local"


def search_collection(query, k=5):
    if not collection_exists():
        return []

    try:
        chunks = load_chunks("collection/chunks.json")
        papers = load_json("collection/papers.json")
    except FileNotFoundError:
        return []

    papers_by_id = {paper["paper_id"]: paper for paper in papers}

    model_name, backend = resolve_embedding_model_and_backend()
    embedder = Embedder(model_name=model_name, backend=backend)
    index = VectorIndex()
    index.load("collection/index.faiss")

    query_embedding = embedder.encode([query])

    try:
        scores, indices = index.search(query_embedding, k=k)
    except AssertionError as exc:
        raise RuntimeError(
            "Embedding dimension mismatch. The collection was probably built with a different model "
            f"than '{model_name}'. Rebuild the collection or update collection/metadata.json."
        ) from exc

    results = []
    for score, chunk_id in zip(scores[0], indices[0]):
        chunk = chunks[chunk_id]
        paper = papers_by_id[chunk["paper_id"]]
        results.append(
            {
                "score": float(score),
                "paper": paper["name"],
                "paper_id": chunk["paper_id"],
                "pages": chunk["pages"],
                "text": chunk["text"],
                "path": paper.get("path")
            }
        )

    return results

def main():
    model_name, backend = resolve_embedding_model_and_backend()

    chunks = load_chunks("collection/chunks.json")
    papers = load_json("collection/papers.json")
    papers_by_id = {paper["paper_id"]: paper for paper in papers}
    embedder = Embedder(model_name=model_name, backend=backend)

    index = VectorIndex()
    index.load("collection/index.faiss")

    while True:
        query = input("\nQuery: ")

        if query.lower() == "exit":
            break

        query_embedding = embedder.encode([query])

        scores, indices = index.search(query_embedding, k=5)

        for score, chunk_id in zip(scores[0], indices[0]):
            chunk = chunks[chunk_id]
            paper = papers_by_id[chunk["paper_id"]]

            print("=" * 80)
            print(f"Similarity: {score:.3f}")
            print(f"Paper: {paper['name']}")
            print(f"Pages: {chunk['pages']}")
            if paper.get("path"):
                print(f"File: {Path(paper['path']).resolve()}")
            print()
            print(chunk["text"])



if __name__ == "__main__":
    main()

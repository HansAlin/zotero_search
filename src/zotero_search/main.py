import json
from pathlib import Path

from zotero_search.embedder import Embedder
from zotero_search.vector_index import VectorIndex
from zotero_search.build import SOURCES

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
COLLECTION_ROOT = Path("collection")


def source_dir(source):
    """Per-source collection dir, falling back to the pre-migration layout."""
    per_source = COLLECTION_ROOT / source
    if (per_source / "chunks.json").exists():
        return per_source
    # Legacy: pdfs used to live directly in collection/
    if source == "pdfs" and (COLLECTION_ROOT / "chunks.json").exists():
        return COLLECTION_ROOT
    return per_source


def collection_exists(source):
    d = source_dir(source)
    return all(
        (d / name).exists() for name in ("chunks.json", "papers.json", "index.faiss")
    )


def list_collections():
    """Return searchable collection IDs mapped to display names.

    Display names carry the embedder used ("name · backend · model") so the
    Build/Search/Chat UIs show which index was built with which embedder.
    The IDs (keys) stay bare and are what scoping/session state store.
    """
    collections = {}
    if COLLECTION_ROOT.exists():
        for directory in COLLECTION_ROOT.iterdir():
            if not directory.is_dir() or not collection_exists(directory.name):
                continue
            metadata_path = directory / "metadata.json"
            metadata = load_json(metadata_path) if metadata_path.exists() else {}
            name = metadata.get("collection_name", directory.name)
            backend = metadata.get("backend", "local")
            model = metadata.get("embedding_model", "?")
            collections[directory.name] = f"{name} · {backend} · {model}"

    # Include indexes created before collections were stored by custom name.
    for source in SOURCES:
        if collection_exists(source):
            collections.setdefault(source, source)
    return collections


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_model_and_backend(source):
    metadata_path = source_dir(source) / "metadata.json"
    if metadata_path.exists():
        metadata = load_json(metadata_path)
        return (
            metadata.get("embedding_model", DEFAULT_EMBEDDING_MODEL),
            metadata.get("backend", "local"),
        )
    return "BAAI/bge-small-en-v1.5", "local"


def _search_one(query, query_embeddings, source, k):
    """Search a single source. Returns result dicts or [] if not indexed."""
    if not collection_exists(source):
        return []

    d = source_dir(source)
    chunks = load_json(d / "chunks.json")
    papers = load_json(d / "papers.json")
    papers_by_id = {paper["paper_id"]: paper for paper in papers}

    model_name, backend = resolve_model_and_backend(source)
    key = (model_name, backend)
    if key not in query_embeddings:
        embedder = Embedder(model_name=model_name, backend=backend)
        query_embeddings[key] = embedder.encode([query])
    query_embedding = query_embeddings[key]

    index = VectorIndex()
    index.load(d / "index.faiss")

    try:
        scores, indices = index.search(query_embedding, k=k)
    except AssertionError as exc:
        raise RuntimeError(
            f"Embedding dimension mismatch for source '{source}'. The index was "
            f"probably built with a different model than '{model_name}'. "
            f"Rebuild that source."
        ) from exc

    results = []
    for score, chunk_id in zip(scores[0], indices[0]):
        if chunk_id < 0 or chunk_id >= len(chunks):  # FAISS pads with -1
            continue
        chunk = chunks[chunk_id]
        paper = papers_by_id[chunk["paper_id"]]
        results.append(
            {
                "score": float(score),
                "paper": paper["name"],
                "paper_id": chunk["paper_id"],
                "pages": chunk.get("pages"),
                "text": chunk["text"],
                "path": paper.get("path"),
                "folder": chunk.get("folder", source),
                "filetype": chunk.get("filetype", ""),
                "lines": chunk.get("lines"),
                "heading": chunk.get("heading"),
                "source": source,
            }
        )
    return results


def search_collection(query, k=5, sources=None):
    """Search one or more sources. sources=None searches everything indexed."""
    if sources is None:
        sources = list_collections()
    elif isinstance(sources, str):
        sources = [sources]

    # Cache query embeddings per (model, backend) so multi-source search
    # with a shared model embeds the query only once.
    query_embeddings = {}

    results = []
    for source in sources:
        try:
            results.extend(_search_one(query, query_embeddings, source, k))
        except RuntimeError:
            raise
        except Exception as exc:  # unindexed/corrupt source: skip, don't crash
            print(f"Skipping source '{source}': {exc}")
            continue

    # Merge across sources, best score first.
    # NOTE: scores are only comparable between sources using the SAME model.
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:k]


def main():
    """CLI: interactive search across all indexed sources."""
    while True:
        query = input("\nQuery (or 'exit'): ")
        if query.lower() == "exit":
            break

        try:
            results = search_collection(query, k=5)
        except RuntimeError as exc:
            print(f"Error: {exc}")
            continue

        if not results:
            print("No results. Build a collection first.")
            continue

        for i, r in enumerate(results, 1):
            print("=" * 80)
            print(f"[{i}] Similarity: {r['score']:.3f} · source: {r['source']}")
            print(f"File: {r['path']}")
            if r.get("pages"):
                print(f"Pages: {r['pages']}")
            if r.get("lines"):
                print(f"Lines: {r['lines']}")
            if r.get("heading"):
                print(f"Heading: {r['heading']}")
            print()
            print(r["text"][:2000])


if __name__ == "__main__":
    main()

    main()

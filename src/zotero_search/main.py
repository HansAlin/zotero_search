from zotero_search.embedder import Embedder
from zotero_search.vector_index import VectorIndex

import json
def load_chunks(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def search_collection(query, k=5):
    chunks = load_chunks("collection/chunks.json")
    papers = load_json("collection/papers.json")
    papers_by_id = {paper["paper_id"]: paper for paper in papers}

    embedder = Embedder()
    index = VectorIndex()
    index.load("collection/index.faiss")

    query_embedding = embedder.model.encode(
        [query],
        normalize_embeddings=True
    )

    scores, indices = index.search(query_embedding, k=k)

    results = []
    for score, chunk_id in zip(scores[0], indices[0]):
        chunk = chunks[chunk_id]
        results.append({
            "score": float(score),
            "paper": papers_by_id[chunk["paper_id"]]["name"],
            "pages": chunk["pages"],
            "text": chunk["text"],
        })

    return results

def main():



    chunks = load_chunks(
        "collection/chunks.json"
    )

    papers = load_json(
        "collection/papers.json"
    )
    papers_by_id = {
    paper["paper_id"]: paper
    for paper in papers
    }
    embedder = Embedder()

    index = VectorIndex()

    index.load(
        "collection/index.faiss"
    )

    while True:

        query = input("\nQuery: ")

        if query.lower() == "exit":
            break

        query_embedding = embedder.model.encode(
            [query],
            normalize_embeddings=True
        )

        scores, indices = index.search(
            query_embedding,
            k=5
        )

        for score, chunk_id in zip(
            scores[0],
            indices[0]
        ):

            chunk = chunks[chunk_id]

            print("=" * 80)

            print(
                f"Similarity: {score:.3f}"
            )

            print(
                f"Paper: {papers_by_id[chunk['paper_id']]['name']}"
            )

            print(
                f"Pages: {chunk['pages']}"
            )

            print()

            print(chunk["text"])


if __name__ == "__main__":
    main()

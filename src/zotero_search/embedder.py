from sentence_transformers import SentenceTransformer
import numpy as np


class Embedder:

    def __init__(
        self,
        model_name="BAAI/bge-small-en-v1.5"
    ):
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name

    def encode(self, chunks):

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        return np.asarray(
            embeddings,
            dtype="float32"
        )




if __name__ == "__main__":
    from zotero_search.collection import Collection

    collection = Collection("data")

    collection.build()
    collection.save("collection")

    print(
        f"Papers: {len(collection.papers)}"
    )

    print(
        f"Chunks: {len(collection.chunks)}"
    )

    embedder = Embedder()

    embeddings = embedder.encode(
        collection.chunks
    )

    print()
    print("Embedding shape:")
    print(embeddings.shape)
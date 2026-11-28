import faiss
import numpy as np


class VectorIndex:
    def __init__(self):
        self.index = None

    def build(self, embeddings):

        embeddings = np.asarray(embeddings, dtype="float32")

        self.index = faiss.IndexFlatIP(embeddings.shape[1])

        self.index.add(embeddings)

    def save(self, path):

        faiss.write_index(self.index, str(path))

    def load(self, path):

        self.index = faiss.read_index(str(path))

    def search(self, query_embedding, k=5):

        query_embedding = np.asarray(query_embedding, dtype="float32")

        return self.index.search(query_embedding, k)

    def add(self, embeddings):

        embeddings = np.asarray(embeddings, dtype="float32")

        if embeddings.ndim != 2 or embeddings.shape[1] != self.index.d:
            raise ValueError(
                f"Index expects {self.index.d}-dimensional embeddings, "
                f"received shape {embeddings.shape}"
            )

        self.index.add(embeddings)

    def remove(self, positions):

        if not positions:
            return

        positions = np.asarray(positions, dtype="int64")

        self.index.remove_ids(
            faiss.IDSelectorBatch(positions.size, faiss.swig_ptr(positions))
        )

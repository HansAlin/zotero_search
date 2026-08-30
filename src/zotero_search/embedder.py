import os
import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from mistralai import Mistral
except ImportError:
    Mistral = None


class Embedder:
    def __init__(self, backend=None, model_name="BAAI/bge-large-en-v1.5"):
        self.backend = backend or os.getenv("ZOTERO_EMBEDDER_BACKEND", "local")
        self.model_name = model_name

        if self.backend == "local":
            self.model = SentenceTransformer(model_name)

        elif self.backend == "mistral":
            if Mistral is None:
                raise RuntimeError("Install mistralai to use Mistral embeddings.")
            self.client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
            self.model_name = model_name

        elif self.backend == "nebius":
            if OpenAI is None:
                raise RuntimeError("Install openai to use Nebius embeddings.")
            self.client = OpenAI(
                api_key=os.environ["NEBIUS_API_KEY"],
                base_url=os.environ.get(
                    "NEBIUS_BASE_URL",
                    "https://api.studio.nebius.com/v1"
                ),
            )
            self.model_name = model_name

        else:
            raise ValueError(f"Unknown embedding backend: {self.backend}")

    def encode(self, chunks):
        texts = [chunk["text"] for chunk in chunks]

        if self.backend == "local":
            embeddings = self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            return np.asarray(embeddings, dtype="float32")

        if self.backend == "mistral":
            resp = self.client.embeddings.create(
                model=self.model_name,
                inputs=texts,
            )
            embeddings = [item.embedding for item in resp.data]
            return np.asarray(embeddings, dtype="float32")

        if self.backend == "nebius":
            resp = self.client.embeddings.create(
                model=self.model_name,
                input=texts,
            )
            embeddings = [item.embedding for item in resp.data]
            return np.asarray(embeddings, dtype="float32")

        raise ValueError(f"Unsupported backend: {self.backend}")
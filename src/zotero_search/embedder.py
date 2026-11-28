import os
import numpy as np

from dotenv import load_dotenv

load_dotenv()  # reads the .env file

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from mistralai import Mistral
except ImportError:
    Mistral = None

# Texts per embeddings.create() call for API backends — avoids one HTTP
# request per chunk when building large collections.
API_BATCH_SIZE = 64


class Embedder:
    def __init__(self, backend=None, model_name="BAAI/bge-large-en-v1.5"):
        self.backend = backend or os.getenv("ZOTERO_EMBEDDER_BACKEND", "local")
        self.model_name = model_name

        if self.backend == "local":
            from sentence_transformers import SentenceTransformer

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
                    "NEBIUS_BASE_URL", "https://api.studio.nebius.com/v1"
                ),
            )
            self.model_name = model_name

        elif self.backend == "greenpt":
            if OpenAI is None:
                raise RuntimeError("Install openai to use GreenPT embeddings.")
            self.client = OpenAI(
                api_key=os.environ["GREENPT_API_KEY"],
                base_url=os.environ.get(
                    "GREENPT_BASE_URL", "https://api.greenpt.ai/v1"
                ),
            )
            self.model_name = model_name

        else:
            raise ValueError(f"Unknown embedding backend: {self.backend}")

    def encode(self, chunks_or_texts):
        if isinstance(chunks_or_texts[0], dict):
            texts = [chunk["text"] for chunk in chunks_or_texts]
        else:
            texts = list(chunks_or_texts)

        if self.backend == "local":
            embeddings = self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            return np.asarray(embeddings, dtype="float32")

        if self.backend == "mistral":
            return self._create_api_embeddings(texts, input_key="inputs")

        if self.backend in ("nebius", "greenpt"):
            return self._create_api_embeddings(texts, input_key="input")

        raise ValueError(f"Unsupported backend: {self.backend}")

    def _create_api_embeddings(self, texts, input_key):
        """Call the OpenAI-compatible embeddings endpoint in batches.

        Responses are L2-normalized to match the local backend
        (``normalize_embeddings=True``): the FAISS index is IndexFlatIP, so
        inner product equals cosine similarity only for unit-length vectors.
        """
        embeddings = []
        for start in range(0, len(texts), API_BATCH_SIZE):
            batch = texts[start : start + API_BATCH_SIZE]
            kwargs = {input_key: batch}
            resp = self.client.embeddings.create(model=self.model_name, **kwargs)
            embeddings.extend(item.embedding for item in resp.data)
        vectors = np.asarray(embeddings, dtype="float32")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

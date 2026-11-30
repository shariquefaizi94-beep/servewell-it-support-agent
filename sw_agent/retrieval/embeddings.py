"""Dense embedding backends.

* ``sentence-transformers`` (default model BAAI/bge-small-en-v1.5, 384-d) when
  the package and model weights are available — the production choice
  (in Snowflake this is ``SNOWFLAKE.CORTEX.EMBED_TEXT_768`` / Cortex Search).
* ``lsa`` fallback: TF-IDF (1-2 grams, sublinear tf) → TruncatedSVD → L2 norm.
  Zero downloads, deterministic, runs anywhere — used so the POC works
  air-gapped.  Retrieval eval reports which backend produced the numbers.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class LSAEmbedder:
    name = "lsa-tfidf-svd"

    def __init__(self, dims: int = 192, seed: int = 7):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_df=0.6,
                                   stop_words="english", token_pattern=r"(?u)\b[\w.\-]{2,}\b")
        self.svd = TruncatedSVD(n_components=dims, random_state=seed)

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        X = self.vec.fit_transform(texts)
        self.svd.n_components = min(self.svd.n_components, X.shape[1] - 1, X.shape[0] - 1)
        self.svd.fit(X)
        return self

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        return normalize(self.svd.transform(self.vec.transform(texts)))


class STEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model = SentenceTransformer(model_name)
        self.name = f"st:{model_name}"
        self._qprefix = "Represent this sentence for searching relevant passages: " if "bge" in model_name else ""

    def fit(self, texts: list[str]) -> "STEmbedder":
        return self

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query and self._qprefix:
            texts = [self._qprefix + t for t in texts]
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=32))


def make_embedder(backend: str, model_name: str, lsa_dims: int):
    if backend in ("auto", "st"):
        try:
            return STEmbedder(model_name)
        except Exception:  # noqa: BLE001 — package or weights unavailable
            if backend == "st":
                raise
    return LSAEmbedder(lsa_dims)

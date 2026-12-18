"""Text embeddings for retrieval.

Two backends (settings.embedding_backend):

    "ollama"  calls Ollama's /api/embeddings with settings.rag_embedding_model.
              Use a multilingual model for Nepali; bge-m3 is recommended
              (`ollama pull bge-m3`). nomic-embed-text is mostly English.

    "tfidf"   character n-gram TF-IDF with the hashing trick, computed with
              numpy. Needs no model and no network, so tests and the
              evaluation can run anywhere. Character n-grams suit Nepali
              because they tolerate attached suffixes (काठमाडौंको ≈ काठमाडौं).
              IDF weights are fitted on the indexed passages and saved next
              to the FAISS index.

All vectors are L2-normalised float32, so inner product = cosine similarity.
The index records which backend built it; mixing backends is refused,
because vectors from different models are not comparable.
"""

from __future__ import annotations

import json
import os
import re
import zlib
from typing import Dict, List, Optional

import numpy as np

from backend.config import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)

_TOKEN = re.compile(r"[\u0900-\u097F]+|[A-Za-z]+|\d+")


def _normalize_rows(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    if v.ndim == 1:
        v = v[None, :]
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.clip(norms, 1e-12, None)


def info_path() -> str:
    return os.path.join(settings.vector_store_dir, "embedding_info.json")


def current_signature() -> Dict:
    backend = settings.embedding_backend.lower()
    if backend == "tfidf":
        return {"backend": "tfidf", "model": f"char-ngram-2-4/hash{settings.tfidf_dim}"}
    return {"backend": "ollama", "model": settings.rag_embedding_model}


def stored_signature() -> Optional[Dict]:
    try:
        with open(info_path(), "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def save_signature() -> None:
    os.makedirs(settings.vector_store_dir, exist_ok=True)
    with open(info_path(), "w", encoding="utf-8") as f:
        json.dump(current_signature(), f, ensure_ascii=False, indent=2)


def check_signature() -> None:
    """Raise if the saved index was built with a different embedding setup."""
    stored = stored_signature()
    if stored and stored != current_signature():
        raise RuntimeError(
            f"Vector index was built with {stored}, but settings now say "
            f"{current_signature()}. Rebuild it: python scripts/build_index.py"
        )


# ── TF-IDF backend ────────────────────────────────────────────────────────────

class HashedTfidf:
    """Character 2–4-gram TF-IDF, hashed into a fixed number of dimensions."""

    def __init__(self, dim: int):
        self.dim = dim
        self.idf = np.ones(dim, dtype=np.float32)

    @property
    def idf_path(self) -> str:
        return os.path.join(settings.vector_store_dir, "tfidf_idf.npy")

    def _features(self, text: str) -> Dict[int, float]:
        from backend.services.entity_extractor import normalize

        feats: Dict[int, float] = {}
        for tok in _TOKEN.findall(normalize(text).casefold()):
            padded = f"<{tok}>"
            for n in (2, 3, 4):
                for i in range(len(padded) - n + 1):
                    h = zlib.crc32(padded[i:i + n].encode("utf-8")) % self.dim
                    feats[h] = feats.get(h, 0.0) + 1.0
            # whole word, so exact word matches count extra
            h = zlib.crc32(("W:" + tok).encode("utf-8")) % self.dim
            feats[h] = feats.get(h, 0.0) + 2.0
        return feats

    def _tf_matrix(self, texts: List[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, t in enumerate(texts):
            for h, c in self._features(t).items():
                m[row, h] = 1.0 + np.log(c)  # sublinear tf
        return m

    def fit(self, texts: List[str]) -> None:
        tf = self._tf_matrix(texts)
        df = (tf > 0).sum(axis=0)
        n = max(len(texts), 1)
        self.idf = (np.log((1 + n) / (1 + df)) + 1.0).astype(np.float32)
        os.makedirs(settings.vector_store_dir, exist_ok=True)
        np.save(self.idf_path, self.idf)

    def load(self) -> None:
        if os.path.exists(self.idf_path):
            idf = np.load(self.idf_path)
            if idf.shape == (self.dim,):
                self.idf = idf.astype(np.float32)

    def transform(self, texts: List[str]) -> np.ndarray:
        return _normalize_rows(self._tf_matrix(texts) * self.idf)


_tfidf: Optional[HashedTfidf] = None


def _get_tfidf() -> HashedTfidf:
    global _tfidf
    if _tfidf is None or _tfidf.dim != settings.tfidf_dim:
        _tfidf = HashedTfidf(settings.tfidf_dim)
        _tfidf.load()
    return _tfidf


# ── Ollama backend ────────────────────────────────────────────────────────────

def _ollama_embed(texts: List[str]) -> np.ndarray:
    import httpx

    base = settings.ollama_base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    model = settings.rag_embedding_model
    out = []
    with httpx.Client(timeout=120.0, trust_env=False) as client:
        for i, text in enumerate(texts):
            r = client.post(f"{base}/api/embeddings", json={"model": model, "prompt": text})
            if r.status_code == 404:
                raise RuntimeError(
                    f"Ollama embedding model '{model}' not found. Run: ollama pull {model}"
                )
            r.raise_for_status()
            emb = r.json().get("embedding")
            if not emb:
                raise ValueError(f"Ollama returned no embedding for text {i + 1}")
            out.append(emb)
    return _normalize_rows(np.array(out, dtype=np.float32))


# ── Public API ────────────────────────────────────────────────────────────────

def fit(texts: List[str]) -> None:
    """Prepare the backend on the full passage collection (TF-IDF only)."""
    if settings.embedding_backend.lower() == "tfidf":
        _get_tfidf().fit(texts)


def embed_texts(texts: List[str]) -> np.ndarray:
    """Embed texts → (n, dim) float32, L2-normalised."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    backend = settings.embedding_backend.lower()
    logger.debug(f"Embedding {len(texts)} texts with {backend}")
    if backend == "tfidf":
        return _get_tfidf().transform(texts)
    if backend == "ollama":
        return _ollama_embed(texts)
    raise ValueError(f"Unknown EMBEDDING_BACKEND '{settings.embedding_backend}'")


_query_cache: Dict[tuple, np.ndarray] = {}


def embed_query(text: str) -> np.ndarray:
    """Embed one question. Results are cached (the evaluation asks each
    question in several modes; the chat may repeat questions)."""
    key = (json.dumps(current_signature(), sort_keys=True), text)
    vec = _query_cache.get(key)
    if vec is None:
        vec = embed_texts([text])[0]
        if len(_query_cache) > 2048:
            _query_cache.clear()
        _query_cache[key] = vec
    return vec


def reset_cache() -> None:
    """Forget the in-memory TF-IDF model and cached query vectors
    (after a rebuild or a settings change)."""
    global _tfidf
    _tfidf = None
    _query_cache.clear()

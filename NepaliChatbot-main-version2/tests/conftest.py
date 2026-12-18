"""Shared test setup: every test runs against a throw-away copy of the data
folders with the offline TF-IDF backend, so no Ollama is needed and the real
index is never touched."""

import os
import shutil
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.setdefault("EMBEDDING_BACKEND", "tfidf")


@pytest.fixture(scope="session")
def built_index(tmp_path_factory):
    """Index data/corpus into a temporary folder once per test session."""
    from backend.config import settings
    from backend.services import embeddings, rag_service

    tmp = tmp_path_factory.mktemp("kb")
    docs = tmp / "documents"
    shutil.copytree(os.path.join(ROOT, "data", "corpus"), docs)
    for attr, val in {
        "documents_dir": str(docs),
        "vector_store_dir": str(tmp / "vector_store"),
        "hypergraph_path": str(tmp / "hypergraph" / "hypergraph.json"),
        "embedding_backend": "tfidf",
        "database_url": f"sqlite:///{tmp / 'test.db'}",
    }.items():
        object.__setattr__(settings, attr, val)
    embeddings.reset_cache()
    result = rag_service.build_from_directory(str(docs))
    return {"tmp": tmp, "result": result}

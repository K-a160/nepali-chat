"""Retrieval modes for HyperNepaliRAG.

Every mode returns at most k passages, so they can be compared fairly.

    chunk         conventional RAG baseline: FAISS cosine search over chunks
    hypergraph    HyperNepaliRAG: entity + dense seeds, then multi-hop expansion
    hybrid        reciprocal-rank fusion of the two lists above

Ablations (used by the evaluation to show which part helps):

    hypergraph_noexp   seeds only (entity + dense), no multi-hop expansion
    hypergraph_noent   dense seeds + expansion, no entity seeding

Each result dict has text, source, section, page, score and chunk_id, so
rag_service.format_context_for_prompt() works for every mode.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from backend.config import settings
from backend.services import embeddings, rag_service
from backend.services.hypergraph_service import HyperGraphService
from backend.utils.logger import get_logger

logger = get_logger(__name__)

MODES = ["chunk", "hypergraph", "hybrid"]
ABLATION_MODES = ["hypergraph_noexp", "hypergraph_noent"]

_graph_cache: Tuple[Optional[float], Optional[HyperGraphService]] = (None, None)


def load_graph() -> HyperGraphService:
    """Load the saved hypergraph, reusing it while the file is unchanged."""
    global _graph_cache
    graph = HyperGraphService()
    if not os.path.exists(graph.graph_path):
        return graph
    mtime = os.path.getmtime(graph.graph_path)
    if _graph_cache[0] != mtime or _graph_cache[1] is None:
        _graph_cache = (mtime, graph.load())
    return _graph_cache[1]


def _key(item: Dict):
    return item.get("chunk_id") or (item.get("source"), item.get("page"), item.get("chunk_index"))


def retrieve_hypergraph(
    query: str,
    k: int,
    query_vector: Optional[np.ndarray] = None,
    hops: Optional[int] = None,
    use_entities: bool = True,
) -> List[Dict]:
    graph = load_graph()
    if not graph.hyperedges:
        return []
    if query_vector is None and graph.edge_vectors is not None:
        query_vector = embeddings.embed_query(query)
    results = graph.retrieve_graph(query, query_vector, k, hops=hops, use_entities=use_entities)
    n_exp = sum(1 for r in results if r.get("expanded"))
    logger.debug(f"Hypergraph: {len(results) - n_exp} seeds + {n_exp} expanded")
    return results


def retrieve_hybrid(query: str, k: int, query_vector: Optional[np.ndarray] = None) -> List[Dict]:
    """Reciprocal rank fusion (k_rrf = 60) of chunk and hypergraph rankings."""
    chunk_results = rag_service.retrieve_relevant_chunks(query, k, query_vector)
    graph_results = retrieve_hypergraph(query, k, query_vector)

    fused: Dict = {}
    for results in (chunk_results, graph_results):
        for rank, item in enumerate(results, start=1):
            entry = fused.setdefault(_key(item), {"item": dict(item), "rrf": 0.0, "from": set()})
            entry["rrf"] += 1.0 / (60 + rank)
            entry["from"].add(item.get("retriever", "chunk"))
            for field in ("entities", "expanded", "hop", "via", "hyperedge_id", "matched_entities"):
                if field in item:
                    entry["item"][field] = item[field]

    ranked = sorted(fused.values(), key=lambda e: e["rrf"], reverse=True)[:k]
    out = []
    for entry in ranked:
        item = entry["item"]
        item["score"] = round(entry["rrf"] * 60, 4)
        item["retriever"] = "+".join(sorted(entry["from"]))
        out.append(item)
    return out


def retrieve(query: str, mode: Optional[str] = None, k: Optional[int] = None) -> List[Dict]:
    """Run one retrieval mode. Defaults: settings.retrieval_mode, settings.rag_top_k."""
    mode = (mode or settings.retrieval_mode).lower()
    k = k or settings.rag_top_k
    if not rag_service.has_indexed_documents():
        return []

    qv = embeddings.embed_query(query)  # embed once, share across retrievers

    if mode == "chunk":
        return rag_service.retrieve_relevant_chunks(query, k, qv)
    if mode == "hypergraph":
        return retrieve_hypergraph(query, k, qv) or rag_service.retrieve_relevant_chunks(query, k, qv)
    if mode == "hybrid":
        return retrieve_hybrid(query, k, qv)
    if mode == "hypergraph_noexp":
        return retrieve_hypergraph(query, k, qv, hops=0)
    if mode == "hypergraph_noent":
        return retrieve_hypergraph(query, k, qv, use_entities=False)
    raise ValueError(f"Unknown retrieval mode '{mode}'. Use one of {MODES + ABLATION_MODES}")

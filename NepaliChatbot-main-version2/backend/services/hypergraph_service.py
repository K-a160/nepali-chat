"""HyperNepaliRAG knowledge hypergraph: build, store and search.

Model
-----
* Node      = an entity (canonical name from entity_extractor), with a type
              and the passages it occurs in.
* Hyperedge = one passage. Unlike an ordinary graph edge, it can connect any
              number of entities at once ("सगरमाथा … सोलुखुम्बु … ८,८४८.८६
              मिटर" links all entities in that sentence group). The passage
              text is kept on the edge so retrieval can hand it to the LLM.

Retrieval (see retrieve_graph)
------------------------------
1. Seeds. Two rankings of hyperedges are fused with reciprocal-rank fusion:
     a) dense: cosine similarity between the question and the edge embedding;
     b) entity: edges that contain entities named in the question, weighted
        by entity IDF so that rare entities (सोलुखुम्बु) count more than
        hubs (नेपाल).
2. Expansion. From the seed edges, follow shared entities to neighbouring
   edges (multi-hop). A neighbour's score adds up the weights of the entities
   it shares, favours "bridge" entities that the question did not name (they
   bring new information), and is scaled by its similarity to the question,
   so the walk stays on topic.
3. Budget. With k slots in total, expansion gets at most
   min(expand_limit, k // 2), and the seeds get the rest. Chunk retrieval
   gets the same k, so the comparison between modes is fair.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set

import numpy as np

from backend.config import settings
from backend.services.entity_extractor import (
    entity_type,
    extract_entities,
    extract_query_entities,
    tokenize_simple,
)
from backend.utils.logger import get_logger

logger = get_logger(__name__)

RRF_K = 60


def _entity_text(chunk: Dict, text: str) -> str:
    """Passage text without the document-title prefix.

    Chunks start with "[<title> › <section>]". The section is useful, but the
    title is the same for every chunk of a document and would turn its
    entities (e.g. नेपालको संविधान) into hubs linking unrelated passages."""
    title = chunk.get("title")
    if title:
        text = text.replace(f"[{title} › ", "[", 1).replace(f"[{title}]", "", 1)
    return text


class HyperGraphService:
    """Entities, the passages (hyperedges) that connect them, and their vectors."""

    def __init__(self, graph_path: Optional[str] = None):
        self.graph_path = graph_path or settings.hypergraph_path
        self.nodes: Dict[str, Dict] = {}
        self.hyperedges: List[Dict] = []
        self.edge_vectors: Optional[np.ndarray] = None
        self._node_to_edges: Optional[Dict[str, List[int]]] = None

    # ── Persistence ────────────────────────────────────────────────────────

    @property
    def vectors_path(self) -> str:
        return os.path.splitext(self.graph_path)[0] + "_vectors.npy"

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.graph_path) or ".", exist_ok=True)
        data = {
            "stats": self.stats(),
            "nodes": self.nodes,
            "hyperedges": self.hyperedges,
        }
        tmp = self.graph_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.graph_path)

        if self.edge_vectors is not None and len(self.edge_vectors) == len(self.hyperedges):
            np.save(self.vectors_path, self.edge_vectors)
        elif os.path.exists(self.vectors_path):
            os.remove(self.vectors_path)  # stale vectors must never be reused

    def load(self) -> "HyperGraphService":
        if not os.path.exists(self.graph_path):
            raise FileNotFoundError(f"Hypergraph not found: {self.graph_path}")
        with open(self.graph_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.nodes = data.get("nodes", {})
        self.hyperedges = data.get("hyperedges", [])
        self._node_to_edges = None
        self.edge_vectors = None
        if os.path.exists(self.vectors_path):
            vecs = np.load(self.vectors_path)
            if len(vecs) == len(self.hyperedges):
                self.edge_vectors = vecs.astype(np.float32)
        return self

    # ── Building ───────────────────────────────────────────────────────────

    def add_document_chunks(
        self,
        chunks: List[Dict],
        replace: bool = False,
        vectors: Optional[np.ndarray] = None,
    ) -> Dict:
        """Turn chunks into hyperedges. vectors[i] is the embedding of chunks[i]
        (reused from FAISS, so the graph needs no extra embedding calls)."""
        if replace:
            self.nodes, self.hyperedges, self.edge_vectors = {}, [], None
        self._node_to_edges = None

        new_vecs: List[np.ndarray] = []
        added, skipped = 0, 0
        for i, chunk in enumerate(chunks):
            text = (chunk.get("text") or "").strip()
            if not text:
                continue
            entities = extract_entities(_entity_text(chunk, text))
            if not entities:
                skipped += 1
                continue

            edge_id = f"he_{len(self.hyperedges) + 1}"
            for ent in entities:
                node = self.nodes.setdefault(ent, {
                    "id": ent, "label": ent, "type": entity_type(ent), "edges": [],
                })
                node["edges"].append(edge_id)

            self.hyperedges.append({
                "id": edge_id,
                "nodes": entities,
                "text": text,
                "source": chunk.get("source", "unknown"),
                "title": chunk.get("title", ""),
                "section": chunk.get("section", ""),
                "page": chunk.get("page"),
                "chunk_index": chunk.get("chunk_index"),
                "chunk_id": chunk.get("chunk_id"),
            })
            added += 1
            if vectors is not None:
                new_vecs.append(np.asarray(vectors[i], dtype=np.float32))

        if vectors is not None and len(new_vecs) == added:
            block = np.vstack(new_vecs) if new_vecs else np.zeros((0, vectors.shape[1]), np.float32)
            block /= np.clip(np.linalg.norm(block, axis=1, keepdims=True), 1e-12, None)
            had_all = self.edge_vectors is not None and len(self.edge_vectors) == len(self.hyperedges) - added
            if replace or self.edge_vectors is None and len(self.hyperedges) == added:
                self.edge_vectors = block
            elif had_all:
                self.edge_vectors = np.vstack([self.edge_vectors, block])
            else:
                self.edge_vectors = None
        elif added:
            self.edge_vectors = None

        return {
            "nodes": len(self.nodes),
            "hyperedges_added": added,
            "chunks_without_entities": skipped,
            "total_hyperedges": len(self.hyperedges),
        }

    # ── Helpers ────────────────────────────────────────────────────────────

    def stats(self) -> Dict:
        sizes = [len(e["nodes"]) for e in self.hyperedges]
        types = Counter(n.get("type", "OTHER") for n in self.nodes.values())
        degrees = sorted(((len(n.get("edges", [])), k) for k, n in self.nodes.items()), reverse=True)
        return {
            "nodes": len(self.nodes),
            "hyperedges": len(self.hyperedges),
            "avg_entities_per_edge": round(sum(sizes) / len(sizes), 2) if sizes else 0,
            "max_entities_per_edge": max(sizes) if sizes else 0,
            "entity_types": dict(types.most_common()),
            "top_entities": [{"entity": k, "edges": d} for d, k in degrees[:10]],
        }

    @property
    def node_to_edges(self) -> Dict[str, List[int]]:
        if self._node_to_edges is None:
            idx: Dict[str, List[int]] = defaultdict(list)
            for i, e in enumerate(self.hyperedges):
                for n in e["nodes"]:
                    idx[n].append(i)
            self._node_to_edges = dict(idx)
        return self._node_to_edges

    def entity_idf(self, entity: str) -> float:
        df = len(self.node_to_edges.get(entity, []))
        if df == 0:
            return 0.0
        return math.log(1 + len(self.hyperedges) / df)

    def _hub_weight(self, entity: str) -> float:
        df = len(self.node_to_edges.get(entity, []))
        return 1.0 / (1.0 + math.log(max(df, 1)))

    def _result(self, i: int, score: float, **extra) -> Dict:
        e = self.hyperedges[i]
        out = {
            "score": round(float(score), 4),
            "text": e["text"],
            "entities": e["nodes"],
            "source": e["source"],
            "title": e.get("title", ""),
            "section": e.get("section", ""),
            "page": e.get("page"),
            "chunk_index": e.get("chunk_index"),
            "chunk_id": e.get("chunk_id"),
            "hyperedge_id": e["id"],
            "retriever": "hypergraph",
        }
        out.update(extra)
        return out

    def _sims(self, query_vector: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if query_vector is None or self.edge_vectors is None or not len(self.hyperedges):
            return None
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        return self.edge_vectors @ q

    # ── Retrieval ──────────────────────────────────────────────────────────

    def is_hub(self, entity: str) -> bool:
        """An entity in more than hypergraph_hub_ratio of all passages (e.g.
        नेपाल) says almost nothing about relevance — treat it like a stopword."""
        df = len(self.node_to_edges.get(entity, []))
        return bool(self.hyperedges) and df / len(self.hyperedges) > settings.hypergraph_hub_ratio

    def entity_ranking(self, query_entities: List[str], sims: Optional[np.ndarray] = None) -> List[tuple]:
        """[(edge_index, score)] for edges containing question entities,
        IDF-weighted; ties broken by dense similarity."""
        scores: Dict[int, float] = defaultdict(float)
        for ent in query_entities:
            if self.is_hub(ent):
                continue
            w = self.entity_idf(ent)
            for i in self.node_to_edges.get(ent, []):
                scores[i] += w
        tie = (lambda i: -float(sims[i])) if sims is not None else (lambda i: i)
        return sorted(scores.items(), key=lambda kv: (-kv[1], tie(kv[0])))

    def lexical_ranking(self, query: str) -> List[tuple]:
        """Fallback when no vectors exist: share of question words in the edge."""
        q = set(tokenize_simple(query))
        if not q:
            return []
        scored = []
        for i, e in enumerate(self.hyperedges):
            overlap = len(q & set(tokenize_simple(e["text"]))) / len(q)
            if overlap > 0:
                scored.append((i, overlap))
        return sorted(scored, key=lambda kv: -kv[1])

    def seeds(
        self,
        query: str,
        query_vector: Optional[np.ndarray],
        n: int,
        use_entities: bool = True,
    ) -> List[Dict]:
        if n <= 0 or not self.hyperedges:
            return []
        q_ents = extract_query_entities(query) if use_entities else []
        sims = self._sims(query_vector)

        if sims is not None:
            dense = [(int(i), float(sims[i])) for i in np.argsort(-sims)[: max(n * 5, 20)]]
        else:
            dense = self.lexical_ranking(query)[: max(n * 5, 20)]
        ent_rank = self.entity_ranking(q_ents, sims)[: max(n * 5, 20)] if q_ents else []

        # Reciprocal-rank fusion. The entity list is weighted by each edge's
        # share of the best entity score, so an edge matching one minor
        # entity does not count as much as one matching all of them.
        fused: Dict[int, float] = defaultdict(float)
        for rank, (i, _) in enumerate(dense, start=1):
            fused[i] += 1.0 / (RRF_K + rank)
        best = ent_rank[0][1] if ent_rank else 0.0
        for rank, (i, score) in enumerate(ent_rank, start=1):
            fused[i] += (score / best) / (RRF_K + rank)
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:n]
        return [
            self._result(i, s * RRF_K, matched_entities=sorted(set(q_ents) & set(self.hyperedges[i]["nodes"])))
            for i, s in top
        ]

    def expand(
        self,
        seed_results: List[Dict],
        limit: int = 2,
        hops: int = 1,
        query: str = "",
        query_vector: Optional[np.ndarray] = None,
    ) -> List[Dict]:
        """Multi-hop expansion through shared entities (see module docstring)."""
        if not seed_results or hops <= 0 or limit <= 0:
            return []
        id_to_index = {e["id"]: i for i, e in enumerate(self.hyperedges)}
        q_ents = set(extract_query_entities(query)) if query else set()
        sims = self._sims(query_vector)

        seen = {id_to_index[r["hyperedge_id"]] for r in seed_results if r["hyperedge_id"] in id_to_index}
        frontier: Set[str] = set()
        for r in seed_results:
            frontier |= set(r["entities"])

        out: List[Dict] = []
        for hop in range(1, hops + 1):
            scores: Dict[int, float] = defaultdict(float)
            via: Dict[int, Set[str]] = defaultdict(set)
            for ent in frontier:
                if self.is_hub(ent):
                    continue
                w = self._hub_weight(ent) * (1.5 if ent not in q_ents else 1.0)
                for i in self.node_to_edges.get(ent, []):
                    if i not in seen:
                        scores[i] += w
                        via[i].add(ent)
            if not scores:
                break
            if sims is not None:
                for i in scores:
                    scores[i] *= 0.25 + max(float(sims[i]), 0.0)
            ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
            new_frontier: Set[str] = set()
            for i, s in ranked[: limit - len(out)]:
                out.append(self._result(i, s / hop, expanded=True, hop=hop, via=sorted(via[i])))
                seen.add(i)
                new_frontier |= set(self.hyperedges[i]["nodes"])
            frontier = new_frontier - frontier
            if len(out) >= limit or not frontier:
                break
        return out[:limit]

    def retrieve_graph(
        self,
        query: str,
        query_vector: Optional[np.ndarray],
        k: int,
        expand_limit: Optional[int] = None,
        hops: Optional[int] = None,
        use_entities: bool = True,
    ) -> List[Dict]:
        """Seeds + expansion within a budget of k passages."""
        expand_limit = settings.hypergraph_expand_limit if expand_limit is None else expand_limit
        hops = settings.hypergraph_expand_hops if hops is None else hops
        n_expand = min(expand_limit, k // 2) if hops > 0 else 0
        seed_list = self.seeds(query, query_vector, k - n_expand, use_entities=use_entities)
        expanded = self.expand(seed_list, n_expand, hops, query, query_vector) if n_expand else []
        results = seed_list + expanded
        if len(results) < k:  # not enough neighbours: top up with more seeds
            extra = self.seeds(query, query_vector, k, use_entities=use_entities)
            have = {r["hyperedge_id"] for r in results}
            results += [r for r in extra if r["hyperedge_id"] not in have][: k - len(results)]
        return results[:k]

    # Older API kept for scripts that still call it.
    def retrieve_vector(self, query_vector: np.ndarray, top_k: int = 5) -> List[Dict]:
        sims = self._sims(query_vector)
        if sims is None:
            return []
        return [self._result(int(i), sims[i]) for i in np.argsort(-sims)[:top_k]]

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        return self.seeds(query, None, top_k)

    def subgraph(self, edge_ids: List[str]) -> Dict:
        """Nodes and edges for the given hyperedges (used by the UI graph view)."""
        wanted = set(edge_ids)
        edges = [e for e in self.hyperedges if e["id"] in wanted]
        names = sorted({n for e in edges for n in e["nodes"]})
        return {
            "nodes": [{"id": n, "type": self.nodes.get(n, {}).get("type", "OTHER")} for n in names],
            "hyperedges": [{"id": e["id"], "nodes": e["nodes"], "source": e["source"]} for e in edges],
        }

"""
rag_service.py — document ingestion and chunk retrieval
=========================================================

INGESTION (once per document)
    file (.pdf / .txt / .md) → text blocks → sentence-aware chunks →
    embeddings → FAISS index  (+ the same chunks become hypergraph edges)

RETRIEVAL (every question)
    question → embedding → FAISS inner-product search → top-k chunks

Design notes
------------
* Chunking is by sentence, not by tokenizer tokens. Nepali sentences end
  with "।"; cutting Devanagari at arbitrary BPE token boundaries produced
  broken characters in the old version. Chunks never cross a paragraph or
  section, and long paragraphs overlap by `chunk_overlap_sentences`.
* Each chunk is prefixed with its document title and section heading
  ("[नेपालको भूगोल › तराई क्षेत्र] ..."), which helps both embedding search
  and entity extraction.
* metadata.json row i always describes FAISS vector i. Deleting a document
  rebuilds the index from the remaining rows, so its passages really
  disappear from retrieval.
* The hypergraph is rebuilt from the same rows and vectors after every
  change, so chunk mode and hypergraph mode always see the same passages.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from backend.config import settings
from backend.services import embeddings
from backend.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

_lock = threading.RLock()


# ── Paths ─────────────────────────────────────────────────────────────────────

def _p(name: str) -> str:
    return os.path.join(settings.vector_store_dir, name)


def faiss_index_path() -> str:
    return _p("index.faiss")


def metadata_path() -> str:
    return _p("metadata.json")


def documents_list_path() -> str:
    return _p("documents.json")


def _ensure_dirs() -> None:
    os.makedirs(settings.documents_dir, exist_ok=True)
    os.makedirs(settings.vector_store_dir, exist_ok=True)


# ── Small JSON helpers ────────────────────────────────────────────────────────

def _read_json(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, data) -> None:
    _ensure_dirs()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _load_metadata() -> List[Dict]:
    return _read_json(metadata_path(), [])


def _load_documents_list() -> List[Dict]:
    return _read_json(documents_list_path(), [])


# FAISS index cache keyed on file mtime, so each question does not re-read it.
_index_cache: Tuple[Optional[float], Optional[faiss.Index]] = (None, None)


def _load_faiss_index() -> Optional[faiss.Index]:
    global _index_cache
    path = faiss_index_path()
    if not os.path.exists(path):
        return None
    mtime = os.path.getmtime(path)
    if _index_cache[0] != mtime:
        _index_cache = (mtime, faiss.read_index(path))
    return _index_cache[1]


# ── Text extraction ───────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    return re.sub(r"[ \t\u00a0]+", " ", text).strip()


def extract_blocks(path: str) -> Tuple[str, List[Dict]]:
    """Return (title, blocks). A block is one paragraph or PDF page:
    {"text", "page", "section"}."""
    ext = os.path.splitext(path)[1].lower()
    base_title = os.path.splitext(os.path.basename(path))[0]

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        blocks = []
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = " ".join(text.split())
            if text:
                blocks.append({"text": text, "page": page_num, "section": ""})
        return base_title, blocks

    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    title, section = base_title, ""
    blocks, para = [], []

    def flush():
        if para:
            blocks.append({"text": _clean(" ".join(para)), "page": 0, "section": section})
            para.clear()

    for line in raw.splitlines():
        stripped = line.strip()
        if ext == ".md" and stripped.startswith("#"):
            flush()
            level = len(stripped) - len(stripped.lstrip("#"))
            heading = stripped.lstrip("#").strip()
            if level == 1:
                title = heading
            else:
                section = heading
        elif not stripped:
            flush()
        else:
            para.append(stripped)
    flush()
    return title, blocks


# ── Chunking ──────────────────────────────────────────────────────────────────

_SENT_SPLIT = re.compile(r"(?<=[।?!])\s+|(?<=[.])\s+(?=[A-Z\u0900-\u097F])")


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def chunk_blocks(title: str, blocks: List[Dict], source: str) -> List[Dict]:
    max_chars = settings.chunk_max_chars
    overlap = max(0, settings.chunk_overlap_sentences)
    chunks: List[Dict] = []

    for block in blocks:
        sents = split_sentences(block["text"])
        start = 0
        while start < len(sents):
            end, size = start, 0
            while end < len(sents) and (end == start or size + len(sents[end]) <= max_chars):
                size += len(sents[end]) + 1
                end += 1
            body = " ".join(sents[start:end])
            header = f"[{title} › {block['section']}]" if block["section"] else f"[{title}]"
            chunks.append({
                "text": f"{header} {body}",
                "source": source,
                "title": title,
                "section": block["section"],
                "page": block["page"],
                "chunk_index": len(chunks),
                "chunk_id": f"{source}#{len(chunks)}",
            })
            if end >= len(sents):
                break
            start = max(end - overlap, start + 1)
    return chunks


# ── Index building ────────────────────────────────────────────────────────────

def _write_index(metadata: List[Dict], vectors: np.ndarray) -> None:
    global _index_cache
    _ensure_dirs()
    if len(metadata) == 0:
        for path in (faiss_index_path(), metadata_path()):
            if os.path.exists(path):
                os.remove(path)
        _index_cache = (None, None)
    else:
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        faiss.write_index(index, faiss_index_path())
        _write_json(metadata_path(), metadata)
        _index_cache = (None, None)
    embeddings.save_signature()


def _rebuild_graph(metadata: List[Dict], vectors: Optional[np.ndarray]) -> Dict:
    from backend.services.hypergraph_service import HyperGraphService

    graph = HyperGraphService()
    summary = graph.add_document_chunks(metadata, replace=True, vectors=vectors)
    graph.save()
    logger.info(f"Hypergraph rebuilt: {summary}")
    return summary


def _current_vectors() -> Optional[np.ndarray]:
    index = _load_faiss_index()
    if index is None or index.ntotal == 0:
        return None
    return index.reconstruct_n(0, index.ntotal)


def rebuild(metadata: List[Dict], vectors: Optional[np.ndarray] = None) -> Dict:
    """Write FAISS + hypergraph for exactly these chunks.

    vectors may be omitted; then every chunk is embedded (and TF-IDF is
    re-fitted on the collection)."""
    with _lock:
        for i, c in enumerate(metadata):
            c["row"] = i
        texts = [c["text"] for c in metadata]
        if vectors is None and texts:
            embeddings.fit(texts)
            vectors = embeddings.embed_texts(texts)
        if vectors is None:
            vectors = np.zeros((0, 1), dtype=np.float32)
        _write_index(metadata, vectors)
        graph_summary = _rebuild_graph(metadata, vectors if len(metadata) else None)
        return {"chunks": len(metadata), "graph": graph_summary}


def ingest_file(path: str, filename: Optional[str] = None) -> Dict:
    """Add one document. Re-uploading a file with the same name replaces it."""
    filename = filename or os.path.basename(path)
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Use PDF, TXT or MD.")

    title, blocks = extract_blocks(path)
    if not blocks:
        raise ValueError(f"No extractable text found in {filename}. "
                         f"If it is a scanned PDF, run OCR first.")
    new_chunks = chunk_blocks(title, blocks, filename)

    with _lock:
        embeddings.check_signature()
        old_meta = _load_metadata()
        keep = [i for i, c in enumerate(old_meta) if c.get("source") != filename]
        metadata = [old_meta[i] for i in keep] + new_chunks

        if settings.embedding_backend.lower() == "tfidf":
            result = rebuild(metadata)            # cheap: refit IDF on everything
        else:
            old_vecs = _current_vectors()
            new_vecs = embeddings.embed_texts([c["text"] for c in new_chunks])
            if old_vecs is not None and keep:
                vectors = np.vstack([old_vecs[keep], new_vecs])
            else:
                vectors = new_vecs
            result = rebuild(metadata, vectors)

        docs = [d for d in _load_documents_list() if d["filename"] != filename]
        docs.append({
            "filename": filename,
            "title": title,
            "page_count": len({b["page"] for b in blocks}) if ext == ".pdf" else 1,
            "chunk_count": len(new_chunks),
            "indexed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        _write_json(documents_list_path(), docs)

    logger.info(f"Ingested {filename}: {len(new_chunks)} chunks; graph {result['graph']}")
    return {
        "filename": filename,
        "page_count": docs[-1]["page_count"],
        "chunk_count": len(new_chunks),
        "total_vectors": result["chunks"],
        "hyperedges": result["graph"].get("total_hyperedges", 0),
        "entities": result["graph"].get("nodes", 0),
    }


# Backwards-compatible name used by older code.
def ingest_pdf(pdf_path: str, filename: str) -> Dict:
    return ingest_file(pdf_path, filename)


def build_from_directory(directory: Optional[str] = None, reset: bool = True) -> Dict:
    """Index every supported file in a folder (used by scripts/build_index.py)."""
    directory = directory or settings.documents_dir
    files = sorted(
        f for f in os.listdir(directory)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise ValueError(f"No PDF/TXT/MD files in {directory}")

    with _lock:
        embeddings.reset_cache()
        metadata, docs = [], []
        for name in files:
            title, blocks = extract_blocks(os.path.join(directory, name))
            chunks = chunk_blocks(title, blocks, name)
            metadata.extend(chunks)
            docs.append({
                "filename": name,
                "title": title,
                "page_count": len({b["page"] for b in blocks}) if name.lower().endswith(".pdf") else 1,
                "chunk_count": len(chunks),
                "indexed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
        if reset:
            for path in (embeddings.info_path(),):
                if os.path.exists(path):
                    os.remove(path)
        result = rebuild(metadata)
        _write_json(documents_list_path(), docs)
    return {"documents": len(docs), **result}


def delete_document_from_index(filename: str) -> bool:
    """Remove a document's passages from FAISS and the hypergraph."""
    with _lock:
        docs = _load_documents_list()
        if not any(d["filename"] == filename for d in docs):
            return False
        old_meta = _load_metadata()
        keep = [i for i, c in enumerate(old_meta) if c.get("source") != filename]
        metadata = [old_meta[i] for i in keep]
        if settings.embedding_backend.lower() == "tfidf" or not metadata:
            rebuild(metadata)
        else:
            vecs = _current_vectors()
            rebuild(metadata, vecs[keep] if vecs is not None else None)
        _write_json(documents_list_path(), [d for d in docs if d["filename"] != filename])
    logger.info(f"Document removed from index: {filename}")
    return True


# ── Retrieval ─────────────────────────────────────────────────────────────────

def embed_texts(texts: List[str]) -> np.ndarray:
    """Kept for callers that import it from here."""
    return embeddings.embed_texts(texts)


def retrieve_relevant_chunks(
    query: str,
    top_k: Optional[int] = None,
    query_vector: Optional[np.ndarray] = None,
) -> List[Dict]:
    """Top-k chunks by cosine similarity. Returns [] if nothing is indexed."""
    top_k = top_k or settings.rag_top_k
    index = _load_faiss_index()
    if index is None or index.ntotal == 0:
        return []
    metadata = _load_metadata()
    if not metadata:
        return []

    embeddings.check_signature()
    q = query_vector if query_vector is not None else embeddings.embed_query(query)
    q = np.asarray(q, dtype=np.float32).reshape(1, -1)
    D, I = index.search(q, min(top_k, index.ntotal))

    results = []
    for score, idx in zip(D[0], I[0]):
        if 0 <= idx < len(metadata):
            chunk = dict(metadata[idx])
            chunk["score"] = float(score)
            chunk["retriever"] = "chunk"
            results.append(chunk)
    return results


def format_context_for_prompt(chunks: List[Dict]) -> str:
    """Numbered context block placed before the user's question."""
    if not chunks:
        return ""
    lines = ["=== सन्दर्भ दस्तावेज (Reference Documents) ===\n"]
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source", "अज्ञात")
        where = chunk.get("section") or f"पृष्ठ {int(chunk.get('page') or 0) + 1}"
        via = ""
        if chunk.get("expanded"):
            via = f" | सम्बन्ध: {', '.join(chunk.get('via', []))}"
        lines.append(f"[{i}] स्रोत: {source} | {where}{via}\n{chunk.get('text', '').strip()}\n")
    lines.append("=== सन्दर्भ समाप्त (End of Context) ===")
    return "\n".join(lines)


def get_indexed_documents() -> List[Dict]:
    return _load_documents_list()


def has_indexed_documents() -> bool:
    return len(_load_documents_list()) > 0


def vector_count() -> int:
    index = _load_faiss_index()
    return int(index.ntotal) if index is not None else 0

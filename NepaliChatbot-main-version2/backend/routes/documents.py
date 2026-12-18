"""
documents.py — knowledge base (RAG + hypergraph) routes
---------------------------------------------------------
  POST   /api/documents/upload          upload & index a PDF / TXT / MD file
  GET    /api/documents/                list indexed documents
  GET    /api/documents/status          RAG status, retrieval mode, graph stats
  DELETE /api/documents/{filename}      remove a document (vectors + graph edges)
  POST   /api/documents/rag/toggle      enable / disable RAG
  GET    /api/documents/retrieval       current retrieval mode
  PUT    /api/documents/retrieval       change retrieval mode (chunk|hypergraph|hybrid)
  POST   /api/documents/retrieve        run retrieval only (no LLM) — for demos and debugging
  GET    /api/documents/graph           hypergraph statistics
  POST   /api/documents/reindex         rebuild index + graph from DOCUMENTS_DIR
"""

import os
import re

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from backend.config import get_settings, settings
from backend.models.schemas import (
    DocumentInfo, IngestResponse, RAGStatusResponse, RetrievalSettings, RetrieveRequest,
)
from backend.services import embeddings, hybrid_retrieval, rag_service
from backend.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/documents", tags=["documents"])

ALLOWED_EXTENSIONS = rag_service.SUPPORTED_EXTENSIONS
MAX_FILE_SIZE_MB = 50


def _set(name: str, value) -> None:
    """Change a setting for the running server (not written to .env)."""
    object.__setattr__(get_settings(), name, value)


def _safe_filename(name: str) -> str:
    """Keep only the base name and harmless characters (blocks ../ tricks)."""
    name = os.path.basename(name or "").strip()
    name = re.sub(r"[^\w\u0900-\u097F.\- ()]+", "_", name)
    return name.lstrip(".") or "upload"


@router.post("/upload", response_model=IngestResponse, summary="Upload and index a document")
async def upload_document(file: UploadFile = File(...)):
    filename = _safe_filename(file.filename or "upload.pdf")
    ext = os.path.splitext(filename.lower())[1]
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            f"Only PDF, TXT and MD files are supported. Got: '{ext or 'no extension'}'")

    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"File too large: {size_mb:.1f}MB. Maximum: {MAX_FILE_SIZE_MB}MB")
    if ext in (".txt", ".md"):
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Text files must be UTF-8 encoded.")

    os.makedirs(settings.documents_dir, exist_ok=True)
    save_path = os.path.join(settings.documents_dir, filename)
    with open(save_path, "wb") as f:
        f.write(content)
    logger.info(f"Upload saved: {save_path} ({size_mb:.2f}MB)")

    try:
        result = await run_in_threadpool(rag_service.ingest_file, save_path, filename)
    except (ValueError, RuntimeError) as e:
        os.remove(save_path)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(e))
    except Exception as e:
        os.remove(save_path)
        logger.error(f"Ingestion failed for {filename}: {e}")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"Ingestion failed: {e}")

    _set("rag_enabled", True)
    return IngestResponse(
        message=f"'{filename}' सफलतापूर्वक इन्डेक्स गरियो! (Indexed successfully!)",
        rag_enabled=True,
        **{k: result[k] for k in ("filename", "page_count", "chunk_count", "total_vectors", "hyperedges", "entities")},
    )


@router.get("/status", response_model=RAGStatusResponse, summary="RAG status")
def get_rag_status():
    docs = rag_service.get_indexed_documents()
    graph = hybrid_retrieval.load_graph()
    stats = graph.stats() if graph.hyperedges else {}
    sig = embeddings.stored_signature() or embeddings.current_signature()
    return RAGStatusResponse(
        rag_enabled=bool(docs) and settings.rag_enabled,
        document_count=len(docs),
        documents=[
            DocumentInfo(filename=d["filename"], page_count=d.get("page_count", 1),
                         chunk_count=d["chunk_count"], indexed_at=d["indexed_at"])
            for d in docs
        ],
        vector_count=rag_service.vector_count(),
        retrieval_mode=settings.retrieval_mode,
        embedding_backend=sig.get("backend", ""),
        embedding_model=sig.get("model", ""),
        graph={k: stats[k] for k in ("nodes", "hyperedges", "avg_entities_per_edge", "top_entities") if k in stats},
    )


@router.get("/", summary="List indexed documents")
def list_documents():
    docs = rag_service.get_indexed_documents()
    return {"documents": docs, "count": len(docs)}


@router.delete("/{filename}", summary="Remove a document from the index")
async def remove_document(filename: str):
    filename = _safe_filename(filename)
    removed = await run_in_threadpool(rag_service.delete_document_from_index, filename)
    if not removed:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Document '{filename}' not found in index")

    path = os.path.join(settings.documents_dir, filename)
    if os.path.exists(path):
        os.remove(path)
    if not rag_service.has_indexed_documents():
        _set("rag_enabled", False)
    return {
        "message": f"'{filename}' हटाइयो। (Document removed.)",
        "filename": filename,
        "rag_still_enabled": rag_service.has_indexed_documents() and settings.rag_enabled,
    }


@router.post("/rag/toggle", summary="Turn RAG on or off")
def toggle_rag(enabled: bool):
    if enabled and not rag_service.has_indexed_documents():
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            "Cannot enable RAG: no documents indexed yet. Upload a document first.")
    _set("rag_enabled", enabled)
    state = "सक्षम (enabled)" if enabled else "अक्षम (disabled)"
    return {"rag_enabled": enabled, "message": f"RAG {state}"}


@router.get("/retrieval", response_model=RetrievalSettings, summary="Current retrieval mode")
def get_retrieval_mode():
    return RetrievalSettings(retrieval_mode=settings.retrieval_mode)


@router.put("/retrieval", response_model=RetrievalSettings, summary="Change retrieval mode")
def set_retrieval_mode(body: RetrievalSettings):
    _set("retrieval_mode", body.retrieval_mode)
    logger.info(f"Retrieval mode set to {body.retrieval_mode}")
    return body


@router.post("/retrieve", summary="Retrieve passages without calling the LLM")
async def retrieve_only(body: RetrieveRequest):
    if not rag_service.has_indexed_documents():
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "No documents indexed yet.")
    try:
        results = await run_in_threadpool(hybrid_retrieval.retrieve, body.query, body.mode, body.k)
    except RuntimeError as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e))
    from backend.services.entity_extractor import extract_query_entities
    return {
        "query": body.query,
        "mode": body.mode,
        "query_entities": extract_query_entities(body.query),
        "results": [
            {k: r.get(k) for k in ("text", "source", "section", "score", "entities", "expanded", "via",
                                   "retriever", "chunk_id", "matched_entities")}
            for r in results
        ],
    }


@router.get("/graph", summary="Hypergraph statistics")
def graph_stats():
    graph = hybrid_retrieval.load_graph()
    return graph.stats()


@router.post("/reindex", summary="Rebuild the index and hypergraph from DOCUMENTS_DIR")
async def reindex():
    try:
        result = await run_in_threadpool(rag_service.build_from_directory, settings.documents_dir)
    except ValueError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e))
    _set("rag_enabled", True)
    return {"message": "Index rebuilt", **result}

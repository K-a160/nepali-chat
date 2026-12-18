"""
rag.py: the entry point for document-based answers

This is the only RAG file that chat_service.py talks to. It decides whether
RAG should run, asks the retrieval code for relevant passages, and turns them
into a context block for the prompt. The retrieval itself lives in
rag_service.py (document chunks) and hybrid_retrieval.py (hypergraph and
hybrid modes), and settings.retrieval_mode chooses between them.

If anything goes wrong during retrieval, the chat carries on without context
instead of failing.
"""

from typing import Dict, List, Optional, Tuple

from backend.services import rag_service
from backend.services import hybrid_retrieval
from backend.config import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def is_rag_enabled() -> bool:
    """
    Returns True if RAG is active and documents have been indexed.

    Two conditions must both be true:
    1. RAG_ENABLED=True in .env (or switched on in the UI / after an upload)
    2. At least one document has been successfully indexed
    """
    if not settings.rag_enabled:
        return False
    return rag_service.has_indexed_documents()


def retrieve_passages(query: str, mode: Optional[str] = None) -> Tuple[List[Dict], str]:
    """Passages for a question, and the mode that produced them.
    Returns ([], mode) if RAG is off or retrieval fails."""
    mode = mode or settings.retrieval_mode
    if not is_rag_enabled():
        return [], mode
    try:
        return hybrid_retrieval.retrieve(query, mode=mode), mode
    except Exception as e:
        # RAG failure should NOT break the chat — fall back to no context
        logger.error(f"RAG retrieval failed: {e} — continuing without context")
        return [], mode


def format_context(passages: List[Dict]) -> str:
    return rag_service.format_context_for_prompt(passages)


def retrieve_context(query: str) -> str:
    """Formatted context string, or "" if RAG is disabled / no results."""
    passages, _ = retrieve_passages(query)
    return format_context(passages)

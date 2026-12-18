"""
chat_service.py — Chat Business Logic
=======================================
This module contains the core logic that processes every chat message.
It coordinates between the database (memory), RAG (document retrieval),
and the LLM (Ollama).

The process_chat() function follows these steps:

    Step 1: Generate a new session ID if this is a new conversation.
    Step 2: Ensure the session record exists in the SQLite database.
    Step 3: Load conversation history (last N messages) from the database.
    Step 4: If RAG is enabled, retrieve passages with the configured mode
            (chunk, hypergraph or hybrid; see hybrid_retrieval.py).
    Step 5: If passages were found, put them before the question with an
            instruction to answer from them.
    Step 6: Save the user's message to the database.
    Step 7: Call the LLM via llm.get_chat_response() with the history
            and the (possibly augmented) message.
    Step 8: Save the reply to the database.
    Step 9: Return a ChatResult (reply, session id, sources) to the route.

The language parameter controls which language the model responds in.
"""

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from sqlalchemy.orm import Session as DBSession

from backend import memory
from backend import llm
from backend import rag
from backend.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ChatResult:
    reply: str
    session_id: str
    rag_used: bool = False
    retrieval_mode: Optional[str] = None
    sources: List[Dict] = field(default_factory=list)


def build_augmented_message(user_message: str, context: str) -> str:
    """Question with retrieved passages and answering rules in front of it."""
    if not context:
        return user_message
    return (
        f"{context}\n\n"
        "निर्देशन: माथिका सन्दर्भ दस्तावेजमा भएको जानकारीका आधारमा मात्र उत्तर दिनुहोस्। "
        "प्रयोग गरेको सन्दर्भको नम्बर [१], [२] जस्तै गरी उल्लेख गर्नुहोस्। "
        "सन्दर्भमा उत्तर नभए 'दिइएको सन्दर्भमा यो जानकारी छैन' भन्नुहोस्।\n"
        "(Answer only from the context above, cite passages like [1], and say so if the answer is not there.)\n\n"
        f"प्रश्न: {user_message}"
    )


def _source_view(p: Dict) -> Dict:
    return {
        "source": p.get("source"),
        "title": p.get("title") or "",
        "section": p.get("section") or "",
        "score": round(float(p.get("score") or 0), 3),
        "text": p.get("text", ""),
        "entities": p.get("entities", []),
        "expanded": bool(p.get("expanded")),
        "via": p.get("via", []),
        "retriever": p.get("retriever", ""),
    }


def process_chat(
    db: DBSession,
    user_message: str,
    session_id: str | None,
    language: str = "ne",
    retrieval_mode: Optional[str] = None,
) -> ChatResult:
    """Process one user message and return the reply with its sources."""

    # Step 1: Generate session ID for new conversations
    if not session_id:
        session_id = str(uuid.uuid4())
        logger.info(f"New session started: {session_id}")

    # Step 2: Ensure session exists in DB
    memory.ensure_session_exists(
        db=db,
        session_id=session_id,
        first_message=user_message
    )

    # Step 3: Load conversation history from DB
    history = memory.get_history(db=db, session_id=session_id)
    logger.debug(f"Session {session_id[:8]}... | History: {len(history)} messages")

    # Step 4: RAG retrieval
    passages: List[Dict] = []
    mode = None
    if rag.is_rag_enabled():
        passages, mode = rag.retrieve_passages(user_message, retrieval_mode)
    context = rag.format_context(passages)
    if context:
        logger.info(f"RAG ({mode}): {len(passages)} passages, {len(context)} chars")

    # Step 5: Augment message with RAG context if available
    augmented_message = build_augmented_message(user_message, context)

    # Step 6: Save user message to DB
    memory.add_message(
        db=db,
        session_id=session_id,
        role="user",
        content=user_message
    )

    # Step 7: Call the LLM — pass history without the message just saved
    history_for_llm = memory.get_history(db=db, session_id=session_id)[:-1]

    try:
        bot_reply = llm.get_chat_response(
            history=history_for_llm,
            user_message=augmented_message,
            language=language
        )
    except Exception as e:
        logger.error(f"LLM error for session {session_id[:8]}...: {str(e)}")
        raise

    # Step 8: Save bot reply to DB
    memory.add_message(
        db=db,
        session_id=session_id,
        role="assistant",
        content=bot_reply
    )

    logger.info(f"Session {session_id[:8]}... | Response saved to DB")
    return ChatResult(
        reply=bot_reply,
        session_id=session_id,
        rag_used=bool(context),
        retrieval_mode=mode,
        sources=[_source_view(p) for p in passages],
    )
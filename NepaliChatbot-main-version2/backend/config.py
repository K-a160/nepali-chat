"""
config.py — Application Configuration
=======================================
Loads all settings from the .env file using Pydantic BaseSettings.

How it works:
    1. Pydantic reads every field from the .env file automatically.
    2. The @lru_cache() decorator ensures settings are loaded only ONCE
    for the entire lifetime of the server process.
    3. Use `from backend.config import settings` anywhere in the project.

All settings have defaults; see .env.example for the full list.
Common ones:
    OLLAMA_BASE_URL — Ollama server (default: http://127.0.0.1:11434)
    OLLAMA_MODEL    — chat model (default: gemma3:12b)
    EMBEDDING_BACKEND / RAG_EMBEDDING_MODEL — how passages are embedded
    RETRIEVAL_MODE  — chunk | hypergraph | hybrid
    DEBUG           — Enable debug mode and auto-reload (default: False)
    PORT            — Server port (default: 8000)
    DATABASE_URL    — SQLite path (default: sqlite:///./data/chatbot.db)
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache



class Settings(BaseSettings):

    # --- Ollama ---
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="gemma3:12b")
    ollama_max_tokens: int = Field(default=1024)


    # --- Application ---
    app_name: str = Field(default="Nepali Language Intelligent Chatbot")
    app_version: str = Field(default="1.0.0")
    debug: bool = Field(default=False)

    # --- Server ---
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    cors_origins: str = Field(default="")   # comma-separated; empty = same origin only (debug allows all)

    # --- Memory ---
    max_history_length: int = Field(default=20)

    # --- Database ---
    database_url: str = Field(default="sqlite:///./data/chatbot.db")

    # --- RAG ---
    rag_enabled: bool = Field(default=True)            # used only when documents are indexed
    rag_top_k: int = Field(default=5)                   # passages given to the LLM
    chunk_max_chars: int = Field(default=700)           # sentence-aware chunk size
    chunk_overlap_sentences: int = Field(default=1)     # sentences repeated between chunks
    documents_dir: str = Field(default="./data/documents")
    vector_store_dir: str = Field(default="./data/vector_store")

    # --- Embeddings ---
    # "ollama": real embedding model served by Ollama (recommended: bge-m3,
    #           which is multilingual and handles Nepali well).
    # "tfidf":  character n-gram TF-IDF computed locally. No model or network
    #           needed; used for offline tests and as a lexical baseline.
    embedding_backend: str = Field(default="ollama")
    rag_embedding_model: str = Field(default="bge-m3")
    tfidf_dim: int = Field(default=16384)

    # --- Hypergraph retrieval (HyperNepaliRAG) ---
    retrieval_mode: str = Field(default="hybrid")   # "chunk" | "hypergraph" | "hybrid"
    hypergraph_path: str = Field(default="./data/hypergraph/hypergraph.json")
    hypergraph_expand_hops: int = Field(default=1)
    hypergraph_expand_limit: int = Field(default=2)  # at most this many of the k slots
    hypergraph_hub_ratio: float = Field(default=0.2) # entities in >20% of passages are ignored
    gazetteer_path: str = Field(default="./data/gazetteer/nepali_entities.json")
    entity_extractor: str = Field(default="gazetteer")  # "gazetteer" | "llm" | "hybrid"
    entity_pattern_rules: bool = Field(default=True)
    entity_llm_model: str = Field(default="")          # empty = use ollama_model

    # --- Authentication ---
    secret_key: str = Field(default="change-me-in-production")
    algorithm: str = Field(default="HS256")
    access_token_expire_minutes: int = Field(default=1440)

    # --- Evaluation ---
    eval_output_dir: str = Field(default="./evaluation/eval_results")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

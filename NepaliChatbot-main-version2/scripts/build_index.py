"""Build the FAISS index and the hypergraph from a folder of documents.

    python scripts/build_index.py                      # data/corpus → index
    python scripts/build_index.py --backend tfidf      # offline, no Ollama
    python scripts/build_index.py --source my_docs/    # your own files

Files from --source are copied into DOCUMENTS_DIR (data/documents), so the
web UI lists them and can delete them later. The old index is replaced.
"""

import argparse
import json
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from backend.config import settings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="data/corpus", help="folder with .pdf/.txt/.md files")
    ap.add_argument("--backend", choices=["ollama", "tfidf"], help="override EMBEDDING_BACKEND")
    ap.add_argument("--model", help="override RAG_EMBEDDING_MODEL (ollama backend)")
    ap.add_argument("--extractor", choices=["gazetteer", "llm", "hybrid"], help="override ENTITY_EXTRACTOR")
    ap.add_argument("--keep-existing", action="store_true",
                    help="keep files already in DOCUMENTS_DIR instead of clearing it")
    args = ap.parse_args()

    if args.backend:
        object.__setattr__(settings, "embedding_backend", args.backend)
    if args.model:
        object.__setattr__(settings, "rag_embedding_model", args.model)
    if args.extractor:
        object.__setattr__(settings, "entity_extractor", args.extractor)

    from backend.services import rag_service
    from backend.services.rag_service import SUPPORTED_EXTENSIONS

    docs_dir = settings.documents_dir
    os.makedirs(docs_dir, exist_ok=True)
    if os.path.abspath(args.source) != os.path.abspath(docs_dir):
        if not args.keep_existing:
            for f in os.listdir(docs_dir):
                if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS:
                    os.remove(os.path.join(docs_dir, f))
        for f in sorted(os.listdir(args.source)):
            if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS:
                shutil.copy2(os.path.join(args.source, f), os.path.join(docs_dir, f))

    print(f"Embedding: {settings.embedding_backend} ({settings.rag_embedding_model if settings.embedding_backend == 'ollama' else 'char n-gram'})")
    print(f"Entities:  {settings.entity_extractor}")
    result = rag_service.build_from_directory(docs_dir)

    from backend.services.hypergraph_service import HyperGraphService
    stats = HyperGraphService().load().stats()
    print(json.dumps({"documents": result["documents"], "chunks": result["chunks"], "hypergraph": stats},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

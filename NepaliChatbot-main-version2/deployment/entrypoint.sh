#!/bin/sh
# Build the knowledge base on first start (the data volume is empty then).
set -e
if [ ! -f data/vector_store/index.faiss ]; then
  echo "No index yet — building from data/corpus ..."
  python scripts/build_index.py || echo "Index build failed (is Ollama reachable and the embedding model pulled?)"
fi
exec "$@"

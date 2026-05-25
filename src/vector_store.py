from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "BAAI/bge-m3"
CHROMA_DIR = Path("data/chroma")


def load_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL_NAME)


def load_client() -> chromadb.api.ClientAPI:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )


def get_or_create_collection(client: chromadb.api.ClientAPI, pdf_id: str):
    name = f"pdf_{pdf_id}"
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def collection_is_populated(collection) -> bool:
    try:
        return collection.count() > 0
    except Exception:
        return False


def add_chunks(collection, embedder: SentenceTransformer, chunks: list[str]) -> None:
    if not chunks:
        return
    embeddings = embedder.encode(chunks, show_progress_bar=False, normalize_embeddings=True).tolist()
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"index": i} for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)


def query(collection, embedder: SentenceTransformer, question: str, k: int = 4) -> list[str]:
    if not question.strip():
        return []
    q_emb = embedder.encode([question], normalize_embeddings=True).tolist()
    result = collection.query(query_embeddings=q_emb, n_results=k)
    docs = result.get("documents") or [[]]
    return docs[0] if docs else []

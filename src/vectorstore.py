from __future__ import annotations

from functools import lru_cache

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embed_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
    )


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
    )


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


def get_sparse_embeddings():
    from langchain_qdrant import FastEmbedSparse

    return FastEmbedSparse(model_name="Qdrant/bm25")


def _retrieval_kwargs() -> dict:
    if settings.retrieval_mode == "hybrid":
        return {
            "retrieval_mode": RetrievalMode.HYBRID,
            "sparse_embedding": get_sparse_embeddings(),
            "vector_name": "dense",
            "sparse_vector_name": "sparse",
        }
    return {"retrieval_mode": RetrievalMode.DENSE, "vector_name": "dense"}


def _scroll_points(source: str | None = None):
    scroll_filter = None
    if source:
        scroll_filter = Filter(
            must=[FieldCondition(key="metadata.source", match=MatchValue(value=source))]
        )
    points, _ = get_client().scroll(
        collection_name=settings.collection,
        scroll_filter=scroll_filter,
        with_payload=True,
        limit=1000,
    )
    return points


def get_date_extremes(source: str) -> tuple[dict | None, dict | None]:
    dated = [
        {
            "date": md["date"],
            "page": md.get("page"),
            "chunk_id": md.get("chunk_id"),
        }
        for p in _scroll_points(source)
        if (md := p.payload.get("metadata", {})).get("date")
    ]
    if not dated:
        return None, None
    dated.sort(key=lambda x: x["date"])
    return dated[0], dated[-1]


def get_items_by_number(number: int, source: str | None = None) -> list[dict]:
    items = [
        {
            "text": p.payload.get("page_content", ""),
            "source": md.get("source"),
            "page": md.get("page"),
            "chunk_id": md.get("chunk_id"),
            "chunk_index": md.get("chunk_index", 0),
            "title": md.get("item_title"),
        }
        for p in _scroll_points(source)
        if (md := p.payload.get("metadata", {})).get("item_number") == number
    ]
    items.sort(key=lambda x: (x["page"] or 0, x["chunk_index"] or 0))
    return items


def collection_exists() -> bool:
    return get_client().collection_exists(settings.collection)


def get_vectorstore() -> QdrantVectorStore:
    if not collection_exists():
        raise RuntimeError(
            f"'{settings.collection}' koleksiyonu yok. Once `python src/ingest.py` calistir."
        )
    return QdrantVectorStore(
        client=get_client(),
        collection_name=settings.collection,
        embedding=get_embeddings(),
        **_retrieval_kwargs(),
    )


def build_vectorstore_from_documents(documents, ids, force_recreate: bool = False):
    return QdrantVectorStore.from_documents(
        documents=documents,
        ids=ids,
        embedding=get_embeddings(),
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        collection_name=settings.collection,
        force_recreate=force_recreate,
        **_retrieval_kwargs(),
    )

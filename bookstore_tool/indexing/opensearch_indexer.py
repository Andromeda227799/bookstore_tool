import os
import uuid
from typing import List, Dict

from bookstore_tool.logger.logger import custom_logger
from bookstore_tool.embeddings.gemini_embeddings import (
    GeminiEmbeddings,
    GeminiModelNames,
    GeminiEmbeddingTypes,
)

from bookstore_tool.config import DATA_DIR, INDEX_NAME
from bookstore_tool.chunkers.csv_chunker import chunk_csv
from bookstore_tool.chunkers.xlsx_chunker import chunk_xlsx
from bookstore_tool.models import BookChunk
from bookstore_tool.opensearch_client import get_os_client

logger = custom_logger(__name__)

BULK_BATCH_SIZE = 500


def _get_embedding_client() -> GeminiEmbeddings:
    return GeminiEmbeddings(GeminiModelNames.GEMINI_EMBEDDING001)


def _embed_text(text: str) -> List[float]:
    client = _get_embedding_client()
    last_exc = None
    for attempt in range(3):
        try:
            resp = client.create_embeddings(text, GeminiEmbeddingTypes.RETRIEVAL_DOCUMENT)
            if resp and hasattr(resp, "embeddings") and resp.embeddings:
                values = resp.embeddings[0].values
                return list(values) if values is not None else []
            return []
        except Exception as e:
            last_exc = e
    logger.error(f"Embedding generation failed after retries: {last_exc}")
    return []


def _to_bookchunk(chunk: Dict) -> BookChunk:
    file_location = chunk.get("file_location") or "unknown"
    doc_id_namespace = uuid.uuid5(uuid.NAMESPACE_DNS, file_location)
    doc_id = int(doc_id_namespace.int % (10**9))

    chunk_num = int(chunk.get("chunk_num", 1))
    chunk_id = f"{doc_id}-chunk-{chunk_num:03d}"

    text = (chunk.get("text", "") or "").replace("\n", " ").strip()
    vector = _embed_text(text) if text else []

    source = chunk.get("source", "other")
    title = os.path.basename(file_location)

    return BookChunk(
        id=f"{doc_id}-{chunk_id}",
        doc_id=doc_id,
        chunk_id=chunk_id,
        title=title,
        source=source,
        text=text,
        file_location=file_location,
        chunk_num=chunk_num,
        metadata=chunk.get("metadata"),
        content=text,
        url=file_location,
        vector=vector,
    )


def reset_indices():
    client = get_os_client()
    try:
        if client.index_exists(INDEX_NAME):
            logger.info(f"Deleting index: {INDEX_NAME}")
            client.delete_index(INDEX_NAME)
    except Exception as e:
        logger.warning(f"Failed deleting {INDEX_NAME}: {e}")

    mapping = {
        "settings": {
            "index": {
                "knn": True,
                "knn.algo_param.ef_search": 512,
            }
        },
        "mappings": {
            "properties": {
                "id": {"type": "keyword"},
                "doc_id": {"type": "long"},
                "chunk_id": {"type": "keyword"},
                "title": {"type": "text"},
                "source": {"type": "keyword"},
                "content": {"type": "text"},
                "file_location": {"type": "keyword"},
                "chunk_num": {"type": "integer"},
                "metadata": {"type": "object", "enabled": True},
                "vector": {
                    "type": "knn_vector",
                    "dimension": 1536,
                    "space_type": "cosinesimil",
                    "mode": "on_disk",
                    "compression_level": "8x",
                    "method": {"name": "hnsw", "engine": "faiss", "parameters": {"ef_construction": 512, "m": 32}},
                },
                "indexed_at": {"type": "date"},
            }
        },
    }
    logger.info(f"Creating index: {INDEX_NAME}")
    client.create_index(INDEX_NAME, mapping)


def _bulk_index(index_name: str, documents: List[dict]):
    if not documents:
        return
    client = get_os_client()
    for i in range(0, len(documents), BULK_BATCH_SIZE):
        batch = documents[i : i + BULK_BATCH_SIZE]
        resp = client.bulk_index(index_name=index_name, documents=batch)
        if isinstance(resp, dict) and resp.get("errors"):
            raise RuntimeError(f"Bulk index errors for {index_name}: {resp}")


def index_dataset_file(file_path: str) -> List[BookChunk]:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".csv":
        chunks = chunk_csv(file_path)
    elif ext in (".xlsx", ".xls"):
        chunks = chunk_xlsx(file_path)
    else:
        logger.warning(f"Skipping unsupported file type: {file_path}")
        return []

    book_chunks = [_to_bookchunk(c) for c in chunks]

    docs = []
    for bc in book_chunks:
        docs.append(
            {
                "id": bc.id,
                "doc_id": bc.doc_id,
                "chunk_id": bc.chunk_id,
                "title": bc.title,
                "source": bc.source,
                "content": bc.text,
                "file_location": bc.file_location,
                "chunk_num": bc.chunk_num,
                "metadata": bc.metadata or {},
                "vector": bc.vector,
                "indexed_at": bc.indexed_at,
            }
        )

    _bulk_index(INDEX_NAME, docs)
    logger.info(f"Indexed {len(docs)} chunk docs into {INDEX_NAME} for {file_path}")
    return book_chunks


def index_all_in_data_dir(data_dir: str = DATA_DIR) -> List[BookChunk]:
    all_chunks: List[BookChunk] = []
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith((".csv", ".xlsx", ".xls")):
                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path)
                logger.info(f"Indexing dataset file: {rel_path}")
                chunks = index_dataset_file(rel_path)
                all_chunks.extend(chunks)
    logger.info(f"Indexed total chunks: {len(all_chunks)} from data_dir: {data_dir}")
    return all_chunks 
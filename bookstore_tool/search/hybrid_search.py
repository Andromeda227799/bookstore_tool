from typing import List, Dict, Any

from bookstore_tool.logger.logger import custom_logger
from bookstore_tool.embeddings.gemini_embeddings import (
    GeminiEmbeddings,
    GeminiModelNames,
    GeminiEmbeddingTypes,
)

from bookstore_tool.config import (
    HYBRID_K_BM25,
    HYBRID_K_VECTOR,
    INDEX_NAME,
)
from bookstore_tool.opensearch_client import get_os_client

logger = custom_logger(__name__)


class HybridSearchService:
    def __init__(self):
        self.client = get_os_client()
        self.embed_client = GeminiEmbeddings(GeminiModelNames.GEMINI_EMBEDDING001)
        self.index = INDEX_NAME

    def _embed_query(self, query: str) -> List[float]:
        try:
            resp = self.embed_client.create_embeddings(query, GeminiEmbeddingTypes.RETRIEVAL_QUERY)
            if resp and hasattr(resp, "embeddings") and resp.embeddings:
                values = resp.embeddings[0].values
                return list(values) if values is not None else []
            return []
        except Exception as e:
            logger.error(f"Query embedding failed: {e}")
            return []

    def vector_search(self, query: str, k: int = HYBRID_K_VECTOR) -> List[Dict[str, Any]]:
        query_vector = self._embed_query(query)
        if not query_vector:
            return []
        body = {
            "size": k,
            "query": {
                "knn": {
                    "vector": {
                        "vector": query_vector,
                        "k": k,
                    }
                }
            }
        }
        res = self.client.search(index=self.index, body=body)
        return res.get("hits", {}).get("hits", [])

    def keyword_search(self, query: str, k: int = HYBRID_K_BM25) -> List[Dict[str, Any]]:
        body = {
            "size": k,
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["title^2", "content"],
                    "type": "best_fields",
                }
            }
        }
        res = self.client.search(index=self.index, body=body)
        return res.get("hits", {}).get("hits", [])

    def hybrid(self, query: str) -> List[Dict[str, Any]]:
        vec_hits = self.vector_search(query)
        kw_hits = self.keyword_search(query)
        merged_by_id: Dict[str, Dict[str, Any]] = {}
        for hit in vec_hits + kw_hits:
            _id = hit.get("_id")
            if not _id:
                continue
            score = hit.get("_score", 0.0)
            source = hit.get("_source", {})
            candidate = {
                "id": _id,
                "score": score,
                "source": source,
                "content": source.get("content", ""),
                "url": source.get("file_location") or source.get("url"),
                "title": source.get("title"),
                "file_location": source.get("file_location"),
                "chunk_num": source.get("chunk_num"),
                "metadata": source.get("metadata"),
            }
            existing = merged_by_id.get(_id)
            if existing is None or score > existing.get("score", 0.0):
                merged_by_id[_id] = candidate
        return list(merged_by_id.values()) 
from typing import List

from bookstore_tool.logger.logger import custom_logger

from bookstore_tool.config import COHERE_API_KEY

logger = custom_logger(__name__)


class CohereReranker:
    def __init__(self):
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not COHERE_API_KEY:
            logger.warning("COHERE_API_KEY not set; reranking will be skipped")
            self._client = None
            return None
        try:
            import cohere  # type: ignore

            self._client = cohere.Client(COHERE_API_KEY, timeout=5)
        except Exception as e:
            logger.error(f"Failed to init Cohere client: {e}")
            self._client = None
        return self._client

    def rerank(self, query: str, documents: List[str], top_n: int) -> List[int]:
        client = self._get_client()
        if not client or not documents:
            return list(range(min(top_n, len(documents))))
        try:
            resp = client.rerank(
                query=query,
                documents=documents,
                top_n=min(top_n, len(documents)),
                model="rerank-v3.5",
                return_documents=False,
            )
            order = [r.index for r in resp.results]
            return order
        except Exception as e:
            logger.error(f"Cohere rerank failed: {e}")
            return list(range(min(top_n, len(documents)))) 
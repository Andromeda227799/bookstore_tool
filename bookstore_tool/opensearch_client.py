import json
import requests
from typing import Any, Dict, List, Optional
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from bookstore_tool.config import (
    OPENSEARCH_URL,
    OPENSEARCH_HOST,
    OPENSEARCH_PORT,
    OPENSEARCH_USER,
    OPENSEARCH_PASS,
)


class SimpleOpenSearch:
    def __init__(self, base_url: Optional[str] = None, timeout: float = 10.0):
        if base_url:
            self.base_url = base_url.rstrip("/")
        else:
            host = OPENSEARCH_HOST.rstrip("/")
            self.base_url = f"{host}:{OPENSEARCH_PORT}"
        self.auth = (OPENSEARCH_USER, OPENSEARCH_PASS) if OPENSEARCH_USER and OPENSEARCH_PASS else None
        self.timeout = timeout

        self.session = requests.Session()
        retry = Retry(
            total=5,
            connect=5,
            read=5,
            backoff_factor=0.5,
            status_forcelist=[429, 502, 503, 504],
            allowed_methods=["HEAD", "GET", "POST", "PUT", "DELETE"],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=20)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        self.default_headers = {"Connection": "keep-alive"}

    # Index management
    def index_exists(self, index: str) -> bool:
        url = f"{self.base_url}/{index}"
        resp = self.session.head(url, auth=self.auth, timeout=self.timeout)
        return resp.status_code == 200

    def delete_index(self, index: str) -> Dict[str, Any]:
        url = f"{self.base_url}/{index}"
        resp = self.session.delete(url, auth=self.auth, timeout=self.timeout, headers=self.default_headers)
        try:
            return resp.json()
        except Exception:
            return {"status_code": resp.status_code, "text": resp.text}

    def create_index(self, index: str, mapping: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}/{index}"
        headers = {"Content-Type": "application/json", **self.default_headers}
        resp = self.session.put(url, data=json.dumps(mapping), headers=headers, auth=self.auth, timeout=self.timeout)
        try:
            return resp.json()
        except Exception:
            return {"status_code": resp.status_code, "text": resp.text}

    # Bulk index
    def bulk_index(self, index_name: str, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        url = f"{self.base_url}/_bulk"
        headers = {"Content-Type": "application/x-ndjson", **self.default_headers}
        lines = []
        for doc in documents:
            _id = doc.get("id")
            lines.append(json.dumps({"index": {"_index": index_name, **({"_id": _id} if _id else {})}}))
            lines.append(json.dumps(doc))
        payload = "\n".join(lines) + "\n"
        resp = self.session.post(url, data=payload, headers=headers, auth=self.auth, timeout=self.timeout)
        try:
            return resp.json()
        except Exception:
            return {"status_code": resp.status_code, "text": resp.text}

    # Search
    def search(self, index: str, body: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}/{index}/_search"
        headers = {"Content-Type": "application/json", **self.default_headers}
        resp = self.session.post(url, data=json.dumps(body), headers=headers, auth=self.auth, timeout=self.timeout)
        try:
            return resp.json()
        except Exception:
            return {"status_code": resp.status_code, "text": resp.text}


_client: Optional[SimpleOpenSearch] = None


def get_os_client() -> SimpleOpenSearch:
    global _client
    if _client is None:
        base_url = OPENSEARCH_URL.rstrip("/") if OPENSEARCH_URL else None
        _client = SimpleOpenSearch(base_url=base_url)
    return _client 
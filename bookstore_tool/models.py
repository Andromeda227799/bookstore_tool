import uuid
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class BookChunk(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    doc_id: int
    chunk_id: str
    title: str
    source: str
    # New required fields
    text: str
    file_location: str
    chunk_num: int
    metadata: Optional[Dict[str, Any]] = None

    # Existing fields kept for search/index compatibility
    content: str
    url: Optional[str] = None
    vector: List[float] = Field(default_factory=list)
    indexed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def create_keyword_doc_from_chunks(chunks: List[BookChunk]) -> Optional[dict]:
    if not chunks:
        return None
    first = chunks[0]
    sorted_chunks = sorted(chunks, key=lambda x: x.chunk_id)
    combined_content = " ".join([f"____{c.chunk_id}__ {c.text} ____" for c in sorted_chunks if c.text])
    return {
        "id": first.id,
        "doc_id": first.doc_id,
        "title": first.title,
        "source": first.source,
        "content": combined_content,
        "section_title": None,
        "url": first.file_location,
        "file_location": first.file_location,
        "indexed_at": first.indexed_at,
    } 
from enum import Enum

from google import genai
from google.genai import types
from google.genai.types import EmbedContentResponse

from bookstore_tool.config import GEMINI_API_KEY

OUTPUT_DIMENSIONALITY = 1536


class GeminiModelNames(Enum):
    GEMINI_EMBEDDING001 = "gemini-embedding-001"
    GEMINI_TEXT_EMBEDDING001 = "text-embedding-001"


class GeminiEmbeddingTypes(Enum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"
    SEMANTIC_SIMILARITY = "SEMANTIC_SIMILARITY"


class GeminiEmbeddings:
    def __init__(self, model_name: GeminiModelNames):
        self.model_name = model_name
        self.client = genai.Client(
            api_key=GEMINI_API_KEY,
        )

    def create_embeddings(
        self, text: str, embedding_type: GeminiEmbeddingTypes
    ) -> EmbedContentResponse:
        return self.client.models.embed_content(
            model=self.model_name.value,
            contents=text,
            config=types.EmbedContentConfig(
                output_dimensionality=OUTPUT_DIMENSIONALITY,
                task_type=embedding_type.value,
            ),
        )

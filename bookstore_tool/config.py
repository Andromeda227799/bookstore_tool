import os

# API keys (fill these later or set as environment variables)
OPENAI_API_KEY = os.getenv("BOOKSTORE_OPENAI_API_KEY", "")
COHERE_API_KEY = os.getenv("BOOKSTORE_COHERE_API_KEY", "")

# OpenSearch connection (POC)
OPENSEARCH_URL = os.getenv("BOOKSTORE_OPENSEARCH_URL", "")
OPENSEARCH_HOST = os.getenv("BOOKSTORE_OPENSEARCH_HOST", "http://localhost")
OPENSEARCH_PORT = int(os.getenv("BOOKSTORE_OPENSEARCH_PORT", "9200"))
OPENSEARCH_USER = os.getenv("BOOKSTORE_OPENSEARCH_USER", "")
OPENSEARCH_PASS = os.getenv("BOOKSTORE_OPENSEARCH_PASS", "")

# Single OpenSearch index for both keyword and vector
INDEX_NAME = os.getenv("BOOKSTORE_INDEX", "bookstore-v1")

# Data directory (relative paths stored in index)
DATA_DIR = os.getenv("BOOKSTORE_DATA_DIR", "bookstore_tool/data")

# Hybrid search parameters
HYBRID_K_BM25 = int(os.getenv("BOOKSTORE_HYBRID_K_BM25", "20"))
HYBRID_K_VECTOR = int(os.getenv("BOOKSTORE_HYBRID_K_VECTOR", "20"))
TOP_N_RERANK = int(os.getenv("BOOKSTORE_TOP_N_RERANK", "10"))
TOP_K_FINAL = int(os.getenv("BOOKSTORE_TOP_K_FINAL", "5"))

# Model configuration
# Vector embeddings use Gemini via existing repository code (1536-dim)
# LLM summarization uses OpenAI GPT-4o
OPENAI_MODEL = os.getenv("BOOKSTORE_OPENAI_MODEL", "gpt-4o")
GEMINI_API_KEY = os.getenv("BOOKSTORE_GEMINI_API_KEY", "")
# Chunking parameters (mirroring existing CSV/XLS logic)
MAX_LINES_PER_CHUNK = int(os.getenv("BOOKSTORE_MAX_LINES_PER_CHUNK", "100"))
MAX_TOKEN_SIZE = int(os.getenv("BOOKSTORE_MAX_TOKEN_SIZE", "5000"))

# MAX_TOKEN_SIZE will be taken from data_ingestion.config.settings 
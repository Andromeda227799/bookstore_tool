# Bookstore Tool (POC)

- Place your datasets in `bookstore_tool/data/` (CSV or XLSX).
- Set env vars as needed:
  - `BOOKSTORE_OPENAI_API_KEY` (for PandasAI + GPT-4o summarization)
  - `BOOKSTORE_COHERE_API_KEY` (for reranking)
  - Optional: `BOOKSTORE_DATA_DIR`, `BOOKSTORE_KEYWORD_INDEX`, `BOOKSTORE_VECTOR_INDEX`.

## Install extras
- pip install 'pandasai>=3.0.0b2' cohere openai

## Indexing (clear + index only)
```bash
python -m bookstore_tool.qa.index_cli --data-dir bookstore_tool/data
```

## Query (pipeline only)
```bash
python -m bookstore_tool.qa.app --query "Find the most relevant book about data science"
``` 
import argparse

from bookstore_tool.logger.logger import custom_logger

from bookstore_tool.search.hybrid_search import HybridSearchService
from bookstore_tool.rerank.cohere_reranker import CohereReranker  # Optional: Cohere reranking
from bookstore_tool.pandasai_runner import process_with_pandasai
from bookstore_tool.llm.openai_client import OpenAIClient
from bookstore_tool.config import TOP_N_RERANK, TOP_K_FINAL

logger = custom_logger(__name__)


def run_pipeline(query: str):
    search = HybridSearchService()
    hits = search.hybrid(query)

    if not hits:
        return "No results found."

    # Optional: Use Cohere reranker here if needed
    documents = [h.get("content", "") for h in hits]
    reranker = CohereReranker()
    order = reranker.rerank(query, documents, top_n=min(TOP_N_RERANK, len(documents)))
    ordered_hits = [hits[i] for i in order][:TOP_K_FINAL]

    # For now, pick top K by OpenSearch score directly
    ordered_hits = sorted(hits, key=lambda h: h.get("score", 0.0), reverse=True)[:TOP_K_FINAL]

    pandasai_outputs = []
    files_to_hits = {}
    for h in ordered_hits:
        file_location = h.get("file_location") or h.get("url")
        if not file_location:
            continue
        files_to_hits.setdefault(file_location, []).append(h)

    for file_location, _ in files_to_hits.items():
        try:
            pandasai_outputs.append(process_with_pandasai(file_location, query))
        except Exception as e:
            logger.error(f"PandasAI processing failed for {file_location}: {e}")

    if not pandasai_outputs:
        return "No dataset results from PandasAI."

    llm = OpenAIClient()
    final = llm.summarize(query, pandasai_outputs)
    return final


def main():
    parser = argparse.ArgumentParser(description="Bookstore tool query pipeline")
    parser.add_argument("--query", required=True, help="User query")
    args = parser.parse_args()

    answer = run_pipeline(args.query)
    print(answer)


if __name__ == "__main__":
    main() 
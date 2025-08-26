from typing import List

from bookstore_tool.logger.logger import custom_logger

from bookstore_tool.config import OPENAI_API_KEY, OPENAI_MODEL

logger = custom_logger(__name__)


class OpenAIClient:
    def __init__(self, api_key: str = OPENAI_API_KEY, model: str = OPENAI_MODEL):
        self.api_key = api_key
        self.model = model
        try:
            from openai import OpenAI  # type: ignore

            self._client = OpenAI(api_key=api_key)
        except Exception as e:
            logger.error(f"Failed to init OpenAI client: {e}")
            self._client = None

    def summarize(self, query: str, pandasai_outputs: List[str]) -> str:
        if not self._client:
            logger.warning("OpenAI client not initialized; returning concatenated outputs")
            joined = "\n\n".join(pandasai_outputs)
            return f"Query: {query}\n\nResults:\n{joined}"
        try:
            content = (
                "You are a helpful data analyst. Given the user query and results from multiple bookstore datasets, "
                "produce a concise, well-structured answer. Include any relevant numeric comparisons and list top items if needed.\n\n"
                f"User Query: {query}\n\n"
                "Dataset Results (verbatim, may be tables):\n"
                + "\n\n".join(pandasai_outputs)
            )
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a precise, concise assistant."},
                    {"role": "user", "content": content},
                ],
                temperature=0.1,
            )
            return resp.choices[0].message.content if resp and resp.choices else ""
        except Exception as e:
            logger.error(f"OpenAI summarize failed: {e}")
            joined = "\n\n".join(pandasai_outputs)
            return f"Query: {query}\n\nResults:\n{joined}" 
from io import BytesIO
from typing import Dict, List
import uuid

from bookstore_tool.logger.logger import custom_logger

from bookstore_tool.config import OPENAI_API_KEY

logger = custom_logger(__name__)


def format_pandasai_query(query: str) -> str:
    instruction = (
        "Follow these steps to process the SQL query accurately:\n"
        "1. Before writing WHERE clauses, examine the actual data in the relevant columns to understand existing values\n"
        "2. Handle text matching carefully:\n"
        "   - Use appropriate quotes for string values (e.g., WHERE column = 'value')\n"
        "   - Do not get confused between singular and plural forms (e.g., 'Macbook'/'Macbooks', 'Server'/'Servers')\n"
        "   - Match the exact format found in the data\n"
        "   - Check for case sensitivity\n"
        "3. For numerical comparisons, ensure proper operator usage (=, >, <, etc.)\n"
        "4. Use appropriate SQL aggregation functions when needed (COUNT, SUM, AVG, etc.)\n\n"
        "User Query: " + query
    )
    return instruction


def format_pandasai_response(response) -> str:
    try:
        if not hasattr(response, "type"):
            return str(response)

        response_type = response.type
        if response_type == "error":
            raise Exception(response.error if hasattr(response, "error") else str(response))

        if response_type == "string":
            return str(response)
        elif response_type == "number":
            try:
                num = float(response.value)
                if num.is_integer():
                    return f"{int(num):,}"
                return f"{num:,.2f}"
            except Exception:
                return str(response.value)
        elif response_type == "dataframe":
            from tabulate import tabulate

            df = response.value
            for col in df.select_dtypes(include=["float64", "int64"]).columns:
                df[col] = df[col].apply(
                    lambda x: f"{x:,.2f}" if isinstance(x, float) else f"{x:,}"
                )
            table = tabulate(
                df,
                headers=df.columns,
                tablefmt="simple",
                showindex=False,
                disable_numparse=True,
                colalign=["left"] * len(df.columns),
            )
            return f"\n{table}\n"
        else:
            return str(response)
    except Exception as e:
        logger.error(f"Error formatting response: {str(e)}")
        return str(response)


def process_with_pandasai(file_path: str, query: str, column_descriptions: Dict = None, headers: List[str] = None) -> str:
    try:
        import pandasai as pai  # type: ignore
        import pandas as pd  # type: ignore
        from pandasai_openai import OpenAI  # type: ignore

        if not OPENAI_API_KEY:
            logger.warning("OPENAI_API_KEY not set for PandasAI; queries may fail")

        llm = OpenAI(api_token=OPENAI_API_KEY)
        pai.config.set(
            {
                "llm": llm,
                "enable_cache": False,
                "save_logs": False,
                "verbose": True,
                "temperature": 0,
            }
        )

        ext = file_path.split(".")[-1].lower()
        with open(file_path, "rb") as f:
            content = f.read()
        bio = BytesIO(content)

        if ext in ("xlsx", "xls"):
            df = pd.read_excel(bio).apply(
                lambda x: x.str.strip() if pd.api.types.is_string_dtype(x) else x
            )
        else:
            df = pd.read_csv(bio, skipinitialspace=True).apply(
                lambda x: x.str.strip() if pd.api.types.is_string_dtype(x) else x
            )

        df_unlayered = pai.DataFrame(df)
        columns = (
            [{"name": h} for h in headers] if headers and isinstance(headers, list) else []
        )
        dataset_path = f"bookstore/pandasai-{str(uuid.uuid4())}"
        df_layer = pai.create(path=dataset_path, df=df_unlayered, columns=columns)
        formatted_query = format_pandasai_query(query)
        response = df_layer.chat(formatted_query)
        return format_pandasai_response(response)
    except ImportError:
        raise ImportError("PandasAI not installed. Please install with: pip install 'pandasai>=3.0.0b2'")
    except Exception as e:
        raise Exception(f"Error: {str(e)}") 
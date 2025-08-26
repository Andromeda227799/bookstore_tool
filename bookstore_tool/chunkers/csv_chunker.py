import os
from typing import List, Dict
import pandas as pd
import tiktoken

from bookstore_tool.logger.logger import custom_logger

from bookstore_tool.config import MAX_LINES_PER_CHUNK, MAX_TOKEN_SIZE

logger = custom_logger(__name__)


def fill_empty_cols(df: pd.DataFrame) -> pd.DataFrame:
    for column in df.columns:
        df[column] = df[column].fillna("").astype(str)
    df.dropna(how="all", inplace=True)
    return df

def num_tokens_from_string(
    string: str, encoding_name: str = "text-embedding-ada-002"
) -> int:
    """Returns the number of tokens in a text string."""
    encoding = tiktoken.encoding_for_model(encoding_name)
    num_tokens = len(encoding.encode(string))
    return num_tokens


def replace_unnamed_columns_csv(df: pd.DataFrame) -> pd.DataFrame:
    new_columns = [
        f"col_{i}" if str(col).startswith("Unnamed:") else str(col)
        for i, col in enumerate(df.columns)
    ]
    return df.rename(columns=dict(zip(df.columns, new_columns)), inplace=False)


def chunk_csv(file_path: str) -> List[Dict]:

    rel_path = os.path.relpath(file_path)
    logger.info(f"Processing CSV file for chunking: {rel_path}")

    chunk_dicts: List[Dict] = []
    max_lines = MAX_LINES_PER_CHUNK
    max_token_size = MAX_TOKEN_SIZE

    df = pd.read_csv(file_path)
    df = fill_empty_cols(df)
    df = replace_unnamed_columns_csv(df)

    header_row = [str(col) for col in df.columns.tolist()]
    chunk_num = 1
    header = f"# CSV: \n\n"
    header_row_md = "| " + " | ".join(header_row) + " |\n"
    header_divider = "| " + " | ".join(["---"] * len(header_row)) + " |\n"
    base_header = header + header_row_md + header_divider

    header_info = {"csv_headers": header_row, "column_count": len(header_row)}

    body_lines = []
    for _, row in df.iterrows():
        row_line = "| " + " | ".join(str(cell) for cell in row) + " |\n"
        body_lines.append(row_line)

    current_line_count = 0
    chunk_content = base_header

    for line in body_lines:
        potential_content = chunk_content + line
        token_count = num_tokens_from_string(potential_content)

        if current_line_count >= max_lines or token_count > max_token_size:
            chunk_dicts.append(
                {
                    "text": chunk_content,
                    "source": "csv",
                    "file_location": rel_path,
                    "document_layout_type": "other",
                    "chunk_num": chunk_num,
                    "metadata": header_info,
                }
            )
            chunk_num += 1
            current_line_count = 0
            chunk_content = base_header

        chunk_content += line
        current_line_count += 1

    if chunk_content.strip() and chunk_content != base_header:
        chunk_dicts.append(
            {
                "text": chunk_content,
                "source": "csv",
                "file_location": rel_path,
                "chunk_num": chunk_num,
                "metadata": header_info,
            }
        )

    logger.info(f"CSV chunking complete: {len(chunk_dicts)} chunks from {rel_path}")
    return chunk_dicts 
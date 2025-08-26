import argparse

from bookstore_tool.logger.logger import custom_logger

from bookstore_tool.indexing.opensearch_indexer import reset_indices, index_all_in_data_dir

logger = custom_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Bookstore tool indexing CLI")
    parser.add_argument("--data-dir", default=None, help="Optional data directory; defaults to config")
    args = parser.parse_args()

    reset_indices()
    chunks = index_all_in_data_dir(args.data_dir) if args.data_dir else index_all_in_data_dir()
    logger.info(f"Indexing completed. Chunks: {len(chunks)}")


if __name__ == "__main__":
    main() 
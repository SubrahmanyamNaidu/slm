from __future__ import annotations

import argparse
from config.src.pipeline.ingest import run_ingestion


def main():
	parser = argparse.ArgumentParser(description="Ingest statutes CSV into Qdrant with embeddings.")
	parser.add_argument("--csv", required=True, help="Path to statutes CSV")
	args = parser.parse_args()
	run_ingestion(args.csv)


if __name__ == "__main__":
	main()


from __future__ import annotations

from config.src.pipeline.ingest import run_ingestion

# Set your CSV path here and run this script directly
CSV_PATH = "statutes combined(in).csv"

if __name__ == "__main__":
	run_ingestion(CSV_PATH)


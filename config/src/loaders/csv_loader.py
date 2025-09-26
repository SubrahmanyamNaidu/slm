from __future__ import annotations

import pandas as pd
from typing import Dict, Iterable, Iterator

REQUIRED_COLUMNS = ["section_number", "title", "url", "text"]


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
	# Map first 4 columns to required fields to handle messy headers
	if len(df.columns) >= 4:
		df = df.rename(columns={
			df.columns[0]: "section_number",
			df.columns[1]: "title",
			df.columns[2]: "url",
			df.columns[3]: "text",
		})
	# Drop columns auto-created by pandas for extra commas
	cols_to_drop = [c for c in df.columns if str(c).startswith("Unnamed:")]
	df = df.drop(columns=cols_to_drop, errors="ignore")
	# Drop columns that are entirely empty strings after read
	empty_cols = [c for c in df.columns if df[c].astype(str).str.len().sum() == 0 and c not in REQUIRED_COLUMNS]
	df = df.drop(columns=empty_cols, errors="ignore")
	missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
	if missing:
		raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")
	return df


def stream_rows(csv_path: str, chunksize: int = 2000) -> Iterator[pd.DataFrame]:
	reader = pd.read_csv(
		csv_path,
		dtype=str,
		chunksize=chunksize,
		keep_default_na=False,
		na_values=[],
		engine="python",
	)
	for chunk in reader:
		chunk = validate_schema(chunk)
		yield chunk
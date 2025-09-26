from __future__ import annotations

from typing import List, Dict, Any, Iterator
import os
import math
import pandas as pd

from config.settings import settings
from config.src.loaders.csv_loader import stream_rows
from config.src.nlp.clean import clean_text
from config.src.nlp.chunk import chunk_by_chars
from config.src.embedders.sentence_transformers import SentenceTransformersEmbedder
from config.src.vectorstores.qdrant_store import QdrantStore


def _build_embedder() -> SentenceTransformersEmbedder:
	return SentenceTransformersEmbedder(
		model_name=settings.embedder_model,
		device=settings.embed_device,
		batch_size=settings.embed_batch_size,
	)


def _yield_payloads(df: pd.DataFrame, max_chars: int, overlap: int) -> Iterator[Dict[str, Any]]:
	for _, row in df.iterrows():
		section = str(row.get("section_number", "")).strip()
		title = str(row.get("title", "")).strip()
		url = str(row.get("url", "")).strip()
		text = clean_text(str(row.get("text", "")))
		chunks = chunk_by_chars(text, max_chars=max_chars, overlap=overlap)
		for idx, chunk in enumerate(chunks):
			yield {
				"section_number": section,
				"title": title,
				"url": url,
				"text": chunk,
				"chunk_index": idx,
			}


def run_ingestion(csv_path: str, collection: str | None = None, max_chars: int = 1200, overlap: int = 120, batch_points: int = 256) -> None:
	if not os.path.exists(csv_path):
		raise FileNotFoundError(csv_path)
	collection_name = collection or settings.qdrant_collection
	embedder = _build_embedder()
	store = QdrantStore(
		host=settings.qdrant_host,
		port=settings.qdrant_port,
		collection=collection_name,
		vector_size=embedder.dim(),
	)
	store.ensure_collection()

	buffer_payloads: List[Dict[str, Any]] = []
	buffer_texts: List[str] = []

	for df in stream_rows(csv_path, chunksize=1000):
		for payload in _yield_payloads(df, max_chars=max_chars, overlap=overlap):
			buffer_payloads.append(payload)
			buffer_texts.append(payload["text"])
			if len(buffer_payloads) >= batch_points:
				embs = embedder.embed(buffer_texts)
				store.upsert_batch(embs, buffer_payloads)
				buffer_payloads.clear()
				buffer_texts.clear()

	# Flush remaining
	if buffer_payloads:
		embs = embedder.embed(buffer_texts)
		store.upsert_batch(embs, buffer_payloads)
		buffer_payloads.clear()
		buffer_texts.clear()




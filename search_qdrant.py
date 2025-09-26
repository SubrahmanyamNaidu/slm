from __future__ import annotations

from qdrant_client import QdrantClient

from config.settings import settings
from config.src.embedders.sentence_transformers import SentenceTransformersEmbedder
from typing import List, Dict, Any
from config.src.pipeline.pipeline import RagPipeline


def build_embedder():
	return SentenceTransformersEmbedder(
		model_name=settings.embedder_model,
		device=settings.embed_device,
		batch_size=settings.embed_batch_size,
	)


def search(query: str, top_k: int = 5):
	embedder = build_embedder()
	# Accept protocol in host via `url` if provided
	host = settings.qdrant_host
	if isinstance(host, str) and (host.startswith("http://") or host.startswith("https://")):
		client = QdrantClient(url=host)
	else:
		client = QdrantClient(host=host, port=settings.qdrant_port)
	vec = embedder.embed([query])[0]
	response = client.query_points(
		collection_name=settings.qdrant_collection,
		query=vec,
		limit=top_k,
		with_payload=True,
		with_vectors=False,
	)
	return response.points


def format_hit(hit) -> str:
	payload = hit.payload or {}
	title = payload.get("title", "")
	section = payload.get("section_number", "")
	url = payload.get("url", "")
	chunk_index = payload.get("chunk_index", 0)
	text = payload.get("text", "")
	return f"score={hit.score:.4f} | {section} | {title} | chunk={chunk_index}\n{url}\n{text}\n"


def build_related_info(hits: List[Any]) -> str:
	lines: List[str] = []
	for hit in hits:
		payload = hit.payload or {}
		title = payload.get("title", "")
		section = payload.get("section_number", "")
		url = payload.get("url", "")
		chunk_index = payload.get("chunk_index", 0)
		text = payload.get("text", "")
		lines.append(f"{section} | {title} | chunk={chunk_index}")
		if url:
			lines.append(url)
		lines.append(text)
		lines.append("")
	return "\n".join(lines).strip()


def main():
	print(f"Searching collection '{settings.qdrant_collection}' on {settings.qdrant_host}:{settings.qdrant_port}")
	query = "What procedures exist for recalling defective vehicles in Vermont, and how are fees assessed to manufacturers?"

	pipeline = RagPipeline(model_name="unsloth/gemma-3-1b-it-GGUF")
	hits, answer = pipeline.run(query, top_k=5, max_new_tokens=512)
	if not hits:
		print("No results")
		return

	print("\nTop-5 retrieved:")
	for i, hit in enumerate(hits, 1):
		print(f"\n[{i}]")
		print(format_hit(hit))

	print("\nAnswer:\n")
	print(answer)





if __name__ == "__main__":
	main()

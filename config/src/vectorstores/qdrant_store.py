from __future__ import annotations

from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct
import hashlib

class QdrantStore:
	def __init__(self, host: str, port: int, collection: str, vector_size: int):
		# Allow host to be either bare host or full URL
		if isinstance(host, str) and (host.startswith("http://") or host.startswith("https://")):
			self.client = QdrantClient(url=host)
		else:
			self.client = QdrantClient(host=host, port=port)
		self.collection = collection
		self.vector_size = vector_size

	def ensure_collection(self) -> None:
		existing = [c.name for c in self.client.get_collections().collections]
		if self.collection not in existing:
			self.client.recreate_collection(
				collection_name=self.collection,
				vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
			)

	@staticmethod
	def _make_id(title: str, chunk_index: int) -> int:
		h = hashlib.sha1(f"{title}|{chunk_index}".encode("utf-8")).hexdigest()
		return int(h[:15], 16)

	def upsert_batch(self, embeddings: List[List[float]], payloads: List[Dict[str, Any]]) -> None:
		points = []
		for i, (vec, payload) in enumerate(zip(embeddings, payloads)):
			title = payload.get("title", "")
			cidx = int(payload.get("chunk_index", i))
			pid = self._make_id(title, cidx)
			points.append(PointStruct(id=pid, vector=vec, payload=payload))
		self.client.upsert(collection_name=self.collection, points=points)

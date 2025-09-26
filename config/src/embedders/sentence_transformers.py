from __future__ import annotations

from typing import List
from sentence_transformers import SentenceTransformer
import torch

from .base import Embedder


def _resolve_device(device: str) -> str:
	if device and device.lower() != "auto":
		return device
	# Auto-detect best available device
	if torch.cuda.is_available():
		return "cuda"
	# Apple Silicon
	if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
		return "mps"
	return "cpu"


class SentenceTransformersEmbedder(Embedder):
	def __init__(self, model_name: str, device: str = "auto", batch_size: int = 64):
		resolved = _resolve_device(device)
		self.model = SentenceTransformer(model_name, device=resolved)
		self.batch_size = batch_size

	def dim(self) -> int:
		return self.model.get_sentence_embedding_dimension()

	def embed(self, texts: List[str]) -> List[List[float]]:
		embs = self.model.encode(
			texts,
			batch_size=self.batch_size,
			convert_to_numpy=True,
			normalize_embeddings=True,
			show_progress_bar=False,
		)
		return embs.astype("float32").tolist()

from __future__ import annotations

from typing import List, Dict, Any
import torch
from qdrant_client import QdrantClient
from transformers import AutoModelForCausalLM, AutoTokenizer

from config.settings import settings
from config.src.embedders.sentence_transformers import SentenceTransformersEmbedder


def _build_embedder():
	return SentenceTransformersEmbedder(
		model_name=settings.embedder_model,
		device=settings.embed_device,
		batch_size=settings.embed_batch_size,
	)


class RagPipeline:
	def __init__(self, model_name: str = "unsloth/gemma-3-270m-it") -> None:
		self.model_name = model_name
		self._tokenizer = None
		self._model = None

	def _ensure_model(self):
		if self._tokenizer is None or self._model is None:
			self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
			self._model = AutoModelForCausalLM.from_pretrained(
				self.model_name,
				trust_remote_code=True,
				device_map="auto",
				dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
			)

	def search(self, query: str, top_k: int = 5, collection: str | None = None):
		embedder = _build_embedder()
		# Accept protocol in host via `url` if provided
		host = settings.qdrant_host
		if isinstance(host, str) and (host.startswith("http://") or host.startswith("https://")):
			client = QdrantClient(url=host)
		else:
			client = QdrantClient(host=host, port=settings.qdrant_port)
		vec = embedder.embed([query])[0]
		response = client.query_points(
			collection_name=collection or settings.qdrant_collection,
			query=vec,
			limit=top_k,
			with_payload=True,
			with_vectors=False,
		)
		return response.points

	@staticmethod
	def format_hit(hit) -> str:
		payload = hit.payload or {}
		title = payload.get("title", "")
		section = payload.get("section_number", "")
		url = payload.get("url", "")
		chunk_index = payload.get("chunk_index", 0)
		text = payload.get("text", "")
		return f"score={hit.score:.4f} | {section} | {title} | chunk={chunk_index}\n{url}\n{text}\n"

	@staticmethod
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

	@classmethod
	def build_messages(cls, question: str, hits: List[Any]) -> List[Dict[str, str]]:
		related_info = cls.build_related_info(hits)
		system_prompt = (
			"""
			Role :
			    You are a helpful legal research assistant specializing in Vermont Business Statutes.
			Instructions:

			    Always answer the user’s questions only using the related information provided by the user.

			    Do not invent laws, rules, or interpretations beyond what is shared.

			    Provide clear, structured, and concise explanations tailored to the user’s query.

			    If the related info does not fully answer the question, explicitly state the limitation.
			"""
			.strip()
		)
		user_prompt = (
			f"""
			Question: {question}
			Related info:
			{related_info}
			""".strip()
		)
		return [
			{"role": "system", "content": system_prompt},
			{"role": "user", "content": user_prompt},
		]

	def generate(self, question: str, hits: List[Any], max_new_tokens: int = 512) -> str:
		self._ensure_model()
		messages = self.build_messages(question, hits)
		prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
		inputs = self._tokenizer(prompt, return_tensors="pt")
		if torch.cuda.is_available():
			inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
		outputs = self._model.generate(
			**inputs,
			max_new_tokens=max_new_tokens,
			do_sample=True,
			temperature=0.2,
			top_p=0.9,
		)
		generated_ids = outputs[0]
		input_len = inputs["input_ids"].shape[1]
		answer = self._tokenizer.decode(generated_ids[input_len:], skip_special_tokens=True)
		return answer.strip()

	def run(self, question: str, top_k: int = 5, max_new_tokens: int = 512, collection: str | None = None):
		hits = self.search(question, top_k=top_k, collection=collection)
		answer = self.generate(question, hits, max_new_tokens=max_new_tokens) if hits else ""
		return hits, answer



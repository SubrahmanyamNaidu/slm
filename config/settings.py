import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

def _get_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default

def _get_env_str(name: str, default: str) -> str:
    return os.getenv(name, default)

@dataclass
class Settings:
    qdrant_host: str = _get_env_str("QDRANT_HOST", "localhost")
    qdrant_port: int = _get_env_int("QDRANT_PORT", 6333)
    qdrant_collection: str = _get_env_str("QDRANT_COLLECTION", "statutes")

    embedder_backend: str = _get_env_str("EMBEDDER_BACKEND", "sentence_transformers")
    embedder_model: str = _get_env_str("EMBEDDER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    embed_batch_size: int = _get_env_int("EMBED_BATCH_SIZE", 64)
    embed_device: str = _get_env_str("EMBED_DEVICE", "auto")

    chunk_size_chars: int = _get_env_int("CHUNK_SIZE_CHARS", 3000)
    chunk_overlap_chars: int = _get_env_int("CHUNK_OVERLAP_CHARS", 300)

    batch_size_upsert: int = _get_env_int("BATCH_SIZE_UPSERT", 256)
    checkpoint_path: str = _get_env_str("CHECKPOINT_PATH", ".ingest_checkpoint.json")
    log_every: int = _get_env_int("LOG_EVERY", 500)

settings = Settings()
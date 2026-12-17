"""Runtime configuration, read from environment variables or a git-ignored .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Mistral
    mistral_api_key: SecretStr = SecretStr("")
    chat_model: str = "mistral-small-latest"
    embed_model: str = "mistral-embed"
    embed_batch_size: int = 32
    embed_concurrency: int = 4  # embedding batches in flight at once
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 4
    llm_seed: int = 7  # fixed sampling seed: fewer run-to-run differences (not a guarantee)

    # Storage
    data_dir: Path = Path("data")

    # Upload limits
    max_file_mb: int = 30
    max_files_per_request: int = 10
    max_pages: int = 400
    parse_timeout_s: float = 120.0
    ingest_concurrency: int = 3  # files of one upload processed in parallel

    # Chunking (token counts are estimated as characters / 4)
    chunk_target_tokens: int = 300
    chunk_max_tokens: int = 500
    table_max_rows: int = 40

    # Retrieval
    candidates_per_retriever: int = 30
    rrf_k: int = 60
    fused_top_n: int = 15
    retriever_floor: int = 3  # each retriever's top 3 always reach re-ranking
    dedup_cosine: float = 0.95
    final_top_k: int = 5
    summary_top_k: int = 8
    rerank_enabled: bool = True

    # Evidence gates (threshold calibrated on the calib split of eval/questions.jsonl)
    similarity_threshold: float = 0.78
    min_rerank_score: int = 2

    # Post-generation verification
    llm_verify_enabled: bool = True

    # Query limits
    max_question_chars: int = 2000
    max_history_turns: int = 6

    # API hardening
    allow_debug: bool = True
    allowed_origins: list[str] = ["http://localhost:8501"]
    rate_limit_per_minute: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()

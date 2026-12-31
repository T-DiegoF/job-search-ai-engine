"""Application settings loaded from environment variables."""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from job_engine.paths import resolve_repo_path


def _split_csv(value: str | list[str]) -> list[str]:
    if isinstance(value, list):
        return [item.strip() for item in value if item.strip()]
    return [item.strip() for item in value.split(",") if item.strip()]


class Settings(BaseSettings):
    """Runtime configuration for ingestion, filters, API, and storage."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    database_url: str | None = Field(default=None, alias="DATABASE_URL")
    http_timeout_seconds: float = Field(default=20.0, alias="HTTP_TIMEOUT_SECONDS")
    http_user_agent: str = Field(
        default=("job-search-ai-engine/0.1 (+https://github.com/T-DiegoF/job-search-ai-engine)"),
        alias="HTTP_USER_AGENT",
    )
    greenhouse_board_tokens: list[str] = Field(
        default_factory=lambda: ["gitlab"],
        alias="GREENHOUSE_BOARD_TOKENS",
    )
    lever_companies: list[str] = Field(
        default_factory=lambda: ["leverdemo"],
        alias="LEVER_COMPANIES",
    )
    ashby_boards: list[str] = Field(
        default_factory=lambda: ["linear"],
        alias="ASHBY_BOARDS",
    )
    getonbrd_query: str = Field(default="python", alias="GETONBRD_QUERY")
    getonbrd_remote: bool = Field(default=True, alias="GETONBRD_REMOTE")
    getonbrd_max_pages: int = Field(default=2, alias="GETONBRD_MAX_PAGES")
    email_alerts_dir: Path = Field(
        default=Path("./tests/fixtures/emails"),
        alias="EMAIL_ALERTS_DIR",
    )
    fixtures_dir: Path = Field(default=Path("./tests/fixtures"), alias="FIXTURES_DIR")
    max_company_size: int | None = Field(default=200, alias="MAX_COMPANY_SIZE")
    max_posting_age_days: int | None = Field(default=45, alias="MAX_POSTING_AGE_DAYS")
    require_remote: bool = Field(default=True, alias="REQUIRE_REMOTE")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    llm_provider: str = Field(default="mock", alias="LLM_PROVIDER")
    llm_default_model: str = Field(default="mock-economy", alias="LLM_DEFAULT_MODEL")
    llm_timeout_seconds: float = Field(default=30.0, alias="LLM_TIMEOUT_SECONDS")
    llm_max_attempts: int = Field(default=3, alias="LLM_MAX_ATTEMPTS")
    llm_mock_latency_ms: float = Field(default=0.0, alias="LLM_MOCK_LATENCY_MS")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    extraction_prompt_version: str = Field(
        default="job_extraction/v1",
        alias="EXTRACTION_PROMPT_VERSION",
    )
    extraction_max_repair_retries: int = Field(default=2, alias="EXTRACTION_MAX_REPAIR_RETRIES")
    evals_dataset_path: str | None = Field(default=None, alias="EVALS_DATASET_PATH")
    embedding_provider: str = Field(default="deterministic", alias="EMBEDDING_PROVIDER")
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    embedding_dimensions: int = Field(default=1536, alias="EMBEDDING_DIMENSIONS")
    retrieval_dataset_path: str | None = Field(default=None, alias="RETRIEVAL_DATASET_PATH")
    experience_kb_path: str | None = Field(default=None, alias="EXPERIENCE_KB_PATH")
    context_budget_tokens: int = Field(default=2400, alias="CONTEXT_BUDGET_TOKENS")
    research_source_mode: str = Field(default="fixture", alias="RESEARCH_SOURCE_MODE")
    research_fixtures_path: str | None = Field(default=None, alias="RESEARCH_FIXTURES_PATH")
    research_max_steps: int = Field(default=12, alias="RESEARCH_MAX_STEPS")
    research_max_cost_usd: Decimal = Field(default=Decimal("0.50"), alias="RESEARCH_MAX_COST_USD")
    mcp_auth_token: str | None = Field(default=None, alias="MCP_AUTH_TOKEN")
    mcp_auth_scopes: str = Field(default="read,draft", alias="MCP_AUTH_SCOPES")
    daily_state_dir: Path = Field(default=Path(".job_engine/daily"), alias="DAILY_STATE_DIR")
    multimodal_fixtures_dir: Path = Field(
        default=Path("data/fixtures/multimodal"),
        alias="MULTIMODAL_FIXTURES_DIR",
    )
    vision_detail: str = Field(default="low", alias="VISION_DETAIL")
    daily_budget_usd: Decimal = Field(default=Decimal("5.00"), alias="DAILY_BUDGET_USD")
    otel_exporter_otlp_endpoint: str | None = Field(
        default=None,
        alias="OTEL_EXPORTER_OTLP_ENDPOINT",
    )
    local_llm_base_url: str | None = Field(default=None, alias="LOCAL_LLM_BASE_URL")
    local_llm_model: str = Field(default="llama-3.2-3b", alias="LOCAL_LLM_MODEL")
    local_llm_quantization: str = Field(default="Q4_K_M", alias="LOCAL_LLM_QUANTIZATION")
    local_llm_api_key: str | None = Field(default=None, alias="LOCAL_LLM_API_KEY")
    local_llm_amortized_usd_per_1k: Decimal = Field(
        default=Decimal("0"),
        alias="LOCAL_LLM_AMORTIZED_USD_PER_1K",
    )

    @field_validator(
        "openai_api_key",
        "anthropic_api_key",
        "mcp_auth_token",
        "local_llm_api_key",
        "local_llm_base_url",
        mode="before",
    )
    @classmethod
    def empty_optional_secret(cls, value: object) -> object:
        if value == "":
            return None
        return value

    @field_validator(
        "greenhouse_board_tokens",
        "lever_companies",
        "ashby_boards",
        mode="before",
    )
    @classmethod
    def parse_csv_lists(cls, value: str | list[str]) -> list[str]:
        return _split_csv(value)

    @field_validator("max_company_size", "max_posting_age_days", mode="before")
    @classmethod
    def empty_optional_int(cls, value: object) -> object:
        if value == "" or value is None:
            return None
        return value

    @field_validator(
        "email_alerts_dir",
        "fixtures_dir",
        "daily_state_dir",
        "multimodal_fixtures_dir",
        mode="after",
    )
    @classmethod
    def resolve_relative_runtime_dirs(cls, value: Path) -> Path:
        if value.is_absolute():
            return value
        return resolve_repo_path(value)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached process settings."""
    return Settings()

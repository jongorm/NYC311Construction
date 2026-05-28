"""Application configuration via pydantic-settings."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration is loaded from environment variables or a .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API keys
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    socrata_app_token: str = ""

    # Model selection
    agent_model: str = "claude-sonnet-4-5"
    gate_model: str = "claude-haiku-4-5"
    embedding_model: str = "text-embedding-3-small"

    # Storage
    chroma_dir: str = "./.chroma"

    # Behavior
    max_turns: int = 10
    log_level: str = "INFO"

    # Socrata dataset IDs (verified against live NYC Open Data)
    dataset_permits_legacy: str = "ipu4-2q9a"
    dataset_permits_dobnow: str = "rbx6-tga4"
    dataset_job_filings: str = "ic3t-wcy2"
    dataset_complaints: str = "eabe-havv"
    dataset_violations: str = "ibzj-phrd"
    dataset_ecb_violations: str = "8vf4-ne9x"
    dataset_ahv: str = "g76y-dcqj"

    # Socrata base URL
    socrata_base_url: str = "https://data.cityofnewyork.us/resource"

    # NYC GeoSearch
    geosearch_url: str = "https://geosearch.planninglabs.nyc/v2/search"

    # Concurrency
    socrata_max_concurrent: int = 5


def get_settings() -> Settings:
    """Return a cached settings instance."""
    return Settings()

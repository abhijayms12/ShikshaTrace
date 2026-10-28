"""Backend configuration using Pydantic Settings."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    USE_REAL_EVALUATOR: bool = False
    USE_REAL_GLASSKT: bool = False
    USE_REAL_PATHFORGE: bool = False
    DEMO_MODE: bool = False
    REDIS_URL: str | None = None
    DATA_DIR: str = "data"
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Provide lowercase properties for seamless backward compatibility
    @property
    def use_real_evaluator(self) -> bool:
        return self.USE_REAL_EVALUATOR

    @property
    def use_real_glasskt(self) -> bool:
        return self.USE_REAL_GLASSKT

    @property
    def use_real_pathforge(self) -> bool:
        return self.USE_REAL_PATHFORGE

    @property
    def demo_mode(self) -> bool:
        return self.DEMO_MODE

    @property
    def redis_url(self) -> str | None:
        return self.REDIS_URL

    @property
    def data_dir(self) -> str:
        return self.DATA_DIR

    @property
    def host(self) -> str:
        return self.HOST

    @property
    def port(self) -> int:
        return self.PORT


def get_settings() -> Settings:
    """Read fresh settings instance each call (supporting dynamic monkeypatching in tests)."""
    return Settings()

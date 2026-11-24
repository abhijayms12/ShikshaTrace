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
    SUPABASE_URL: str = ""
    SUPABASE_KEY: str = ""
    DATA_DIR: str = "data"
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # OAuth 2.0 (Google) & JWT session settings
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""
    GOOGLE_REDIRECT_URI: str = ""
    FRONTEND_URL: str = "http://localhost:5173"
    JWT_SECRET: str = "shikshatrace-dev-jwt-secret-change-in-prod"
    JWT_EXPIRE_SECONDS: int = 86400
    OAUTH_REQUIRED: bool = False
    MCP_PUBLIC_URL: str = ""
    MCP_OAUTH_ENABLED: bool = False

    # Vision / Photo OCR settings (Groq Vision or free-tier Gemini Vision)
    VISION_MODEL: str = ""
    GEMINI_API_KEY: str = ""
    GEMINI_VISION_MODEL: str = "gemini-3.5-flash"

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
    def supabase_url(self) -> str:
        return self.SUPABASE_URL.strip().rstrip("/")

    @property
    def supabase_key(self) -> str:
        return self.SUPABASE_KEY.strip()

    @property
    def data_dir(self) -> str:
        return self.DATA_DIR

    @property
    def host(self) -> str:
        return self.HOST

    @property
    def port(self) -> int:
        return self.PORT

    @property
    def google_client_id(self) -> str:
        return self.GOOGLE_CLIENT_ID.strip()

    @property
    def google_client_secret(self) -> str:
        return self.GOOGLE_CLIENT_SECRET.strip()

    @property
    def google_redirect_uri(self) -> str:
        return self.GOOGLE_REDIRECT_URI.strip()

    @property
    def frontend_url(self) -> str:
        return self.FRONTEND_URL.strip() or "http://localhost:5173"

    @property
    def jwt_secret(self) -> str:
        return self.JWT_SECRET

    @property
    def jwt_expire_seconds(self) -> int:
        return self.JWT_EXPIRE_SECONDS

    @property
    def oauth_required(self) -> bool:
        return self.OAUTH_REQUIRED

    @property
    def oauth_configured(self) -> bool:
        return bool(self.google_client_id and self.google_client_secret)

    @property
    def mcp_public_url(self) -> str:
        return self.MCP_PUBLIC_URL.strip().rstrip("/")

    @property
    def mcp_oauth_enabled(self) -> bool:
        return bool(self.MCP_OAUTH_ENABLED and self.oauth_configured and self.mcp_public_url)

    @property
    def vision_model(self) -> str:
        return self.VISION_MODEL.strip()

    @property
    def gemini_api_key(self) -> str:
        return self.GEMINI_API_KEY.strip()

    @property
    def gemini_vision_model(self) -> str:
        return self.GEMINI_VISION_MODEL.strip() or "gemini-3.5-flash"


def get_settings() -> Settings:
    """Read fresh settings instance each call (supporting dynamic monkeypatching in tests)."""
    return Settings()

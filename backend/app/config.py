"""Settings read from environment variables (see .env.example)."""
import os
from dataclasses import dataclass


def _flag(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    use_real_evaluator: bool = False
    use_real_glasskt: bool = False
    use_real_pathforge: bool = False
    demo_mode: bool = False
    redis_url: str = ""


def get_settings() -> Settings:
    """Read fresh each call so tests can change the environment."""
    return Settings(
        use_real_evaluator=_flag("USE_REAL_EVALUATOR"),
        use_real_glasskt=_flag("USE_REAL_GLASSKT"),
        use_real_pathforge=_flag("USE_REAL_PATHFORGE"),
        demo_mode=_flag("DEMO_MODE"),
        redis_url=os.environ.get("REDIS_URL", "").strip(),
    )

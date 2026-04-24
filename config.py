"""
FinSight Configuration Module
=============================
Central configuration for the entire FinSight system.
Loads environment variables from .env and defines all constants.

Usage:
    from config import settings
    key = settings.GROQ_API_KEY
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(dotenv_path=Path(__file__).parent / ".env")


class Settings:
    """Application-wide settings loaded from environment and defaults."""

    # --- API Keys ---
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    SEC_USER_AGENT: str = os.getenv("SEC_USER_AGENT", "FinSight user@example.com")

    # --- Watchlist ---
    WATCH_LIST: list[str] = ["AAPL", "GOOGL", "MSFT", "NVDA", "AMZN"]

    # --- Data Settings ---
    STOCK_HISTORY_DAYS: int = 90
    MAX_NEWS_ARTICLES: int = 15

    # --- Paths ---
    PROJECT_ROOT: Path = Path(__file__).parent
    CHROMA_DB_PATH: str = str(Path(__file__).parent / "chroma_db")
    OUTPUT_DIR: Path = Path(__file__).parent / "outputs"
    LOG_DIR: Path = Path(__file__).parent / "logs"

    # --- Models ---
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    FINBERT_MODEL: str = "ProsusAI/finbert"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # --- Scheduling ---
    SCHEDULE_HOUR: int = 8  # Run daily at 8:00 AM

    # --- API ---
    API_VERSION: str = "1.0.0"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    def __init__(self) -> None:
        """Ensure required directories exist on initialization."""
        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.LOG_DIR.mkdir(parents=True, exist_ok=True)

    def validate(self) -> list[str]:
        """Validate critical settings and return list of warnings."""
        warnings: list[str] = []
        if not self.GROQ_API_KEY or self.GROQ_API_KEY == "your_groq_api_key_here":
            warnings.append("⚠️  GROQ_API_KEY not set — Agent 4 (report generation) will fail")
        if "yourname" in self.SEC_USER_AGENT:
            warnings.append("⚠️  SEC_USER_AGENT not personalized — SEC EDGAR requests may be blocked")
        return warnings


# Singleton instance — import this everywhere
settings = Settings()

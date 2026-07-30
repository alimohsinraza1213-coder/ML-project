"""
config.py - Application Configuration

Centralizes all configuration settings loaded from environment variables.
Uses pydantic-settings for type-safe config management.
"""

import os
from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- App Info ---
    app_name: str = Field(default="AI Assistant", env="APP_NAME")
    app_version: str = Field(default="1.0.0", env="APP_VERSION")
    debug: bool = Field(default=False, env="DEBUG")

    # --- OpenAI ---
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", env="OPENAI_MODEL")
    openai_temperature: float = Field(default=0.7, env="OPENAI_TEMPERATURE")
    openai_max_tokens: int = Field(default=2048, env="OPENAI_MAX_TOKENS")

    # --- Tavily Search ---
    tavily_api_key: str = Field(default="", env="TAVILY_API_KEY")

    # --- FastAPI ---
    backend_host: str = Field(default="127.0.0.1", env="BACKEND_HOST")
    backend_port: int = Field(default=8000, env="BACKEND_PORT")
    secret_key: str = Field(
        default="change-this-secret-key-in-production", env="SECRET_KEY"
    )

    # --- ChromaDB ---
    chroma_persist_dir: str = Field(default="./chroma_db", env="CHROMA_PERSIST_DIR")
    chroma_collection_name: str = Field(
        default="ai_assistant_memory", env="CHROMA_COLLECTION_NAME"
    )

    # --- Database ---
    database_url: str = Field(
        default="sqlite:///./ai_assistant.db", env="DATABASE_URL"
    )

    # --- Logging ---
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    log_file: str = Field(default="./logs/ai_assistant.log", env="LOG_FILE")

    # --- Frontend ---
    frontend_host: str = Field(default="localhost", env="FRONTEND_HOST")
    frontend_port: int = Field(default=8501, env="FRONTEND_PORT")

    # --- Weather API ---
    weather_api_key: str = Field(default="", env="WEATHER_API_KEY")

    # --- Search Settings ---
    max_search_results: int = Field(default=5, env="MAX_SEARCH_RESULTS")
    max_memory_results: int = Field(default=10, env="MAX_MEMORY_RESULTS")
    max_conversation_history: int = Field(default=20, env="MAX_CONVERSATION_HISTORY")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"

    @property
    def backend_url(self) -> str:
        return f"http://{self.backend_host}:{self.backend_port}"

    @property
    def has_openai_key(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key != "your_openai_api_key_here")

    @property
    def has_tavily_key(self) -> bool:
        return bool(self.tavily_api_key and self.tavily_api_key != "your_tavily_api_key_here")

    @property
    def has_weather_key(self) -> bool:
        return bool(self.weather_api_key and self.weather_api_key != "your_openweathermap_api_key_here")


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


# Convenience export
settings = get_settings()

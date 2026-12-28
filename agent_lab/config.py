from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelSettings(BaseSettings):
    """Configuration for connecting to language model providers."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_LAB_MODEL_",
        extra="ignore",
    )

    provider: Literal["openai", "anthropic", "ollama", "custom"] = "openai"
    model_name: str = "gpt-4.1"
    api_key: SecretStr | None = None
    base_url: str | None = None
    timeout_seconds: float = Field(default=120.0, gt=0, le=600)
    max_retries: int = Field(default=3, ge=0, le=10)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=8192, ge=1, le=200000)

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Model name cannot be empty.")
        return value

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None

        value = value.strip().rstrip("/")
        if not value.startswith(("https://", "http://")):
            raise ValueError("Model base URL must use HTTP or HTTPS.")
        return value


class RuntimeSettings(BaseSettings):
    """Controls agent execution and resource consumption."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_LAB_RUNTIME_",
        extra="ignore",
    )

    max_concurrent_agents: int = Field(default=4, ge=1, le=64)
    max_active_tasks: int = Field(default=16, ge=1, le=256)
    task_timeout_seconds: int = Field(default=1800, ge=30, le=86400)
    max_task_retries: int = Field(default=2, ge=0, le=10)
    checkpoint_interval_seconds: int = Field(default=60, ge=5, le=3600)
    heartbeat_interval_seconds: int = Field(default=10, ge=1, le=300)
    shutdown_grace_period_seconds: int = Field(default=30, ge=1, le=300)


class SafetySettings(BaseSettings):
    """Defines mandatory boundaries for autonomous execution."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_LAB_SAFETY_",
        extra="ignore",
    )

    sandbox_execution: bool = True
    require_approval_for_external_actions: bool = True
    require_approval_for_file_deletion: bool = True
    allow_unrestricted_network: bool = False
    allow_self_modification: bool = False
    allow_shell_execution: bool = False
    max_tool_calls_per_task: int = Field(default=100, ge=1, le=10000)
    max_execution_time_seconds: int = Field(default=900, ge=10, le=86400)
    max_memory_mb_per_task: int = Field(default=1024, ge=128, le=32768)

    @model_validator(mode="after")
    def enforce_safe_defaults(self) -> "SafetySettings":
        if self.allow_unrestricted_network and self.require_approval_for_external_actions:
            raise ValueError(
                "Unrestricted network access cannot be enabled alongside "
                "the external-action approval policy."
            )
        return self


class StorageSettings(BaseSettings):
    """Persistent storage configuration."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_LAB_STORAGE_",
        extra="ignore",
    )

    database_path: Path = Path("data/agent_lab.db")
    checkpoint_directory: Path = Path("data/checkpoints")
    artifact_directory: Path = Path("data/artifacts")
    log_directory: Path = Path("logs")

    @field_validator(
        "database_path",
        "checkpoint_directory",
        "artifact_directory",
        "log_directory",
    )
    @classmethod
    def validate_paths(cls, value: Path) -> Path:
        if ".." in value.parts:
            raise ValueError("Storage paths cannot contain parent-directory traversal.")
        return value


class ResearchSettings(BaseSettings):
    """Controls research and retrieval behaviour."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_LAB_RESEARCH_",
        extra="ignore",
    )

    enabled: bool = True
    max_sources_per_research_task: int = Field(default=20, ge=1, le=200)
    request_timeout_seconds: float = Field(default=30.0, gt=0, le=180)
    verify_source_metadata: bool = True
    preserve_source_references: bool = True


class AgentLabSettings(BaseSettings):
    """Root configuration for the independent agent laboratory."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_LAB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    environment: Literal["development", "testing", "production"] = "development"
    project_name: str = "Independent Agent Laboratory"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    model: ModelSettings = Field(default_factory=ModelSettings)
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    safety: SafetySettings = Field(default_factory=SafetySettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    research: ResearchSettings = Field(default_factory=ResearchSettings)

    @model_validator(mode="after")
    def validate_environment(self) -> "AgentLabSettings":
        if self.environment == "production" and self.log_level == "DEBUG":
            raise ValueError("DEBUG logging is not permitted in production.")
        return self

    def prepare_directories(self) -> None:
        """Create required local storage directories."""
        self.storage.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage.checkpoint_directory.mkdir(parents=True, exist_ok=True)
        self.storage.artifact_directory.mkdir(parents=True, exist_ok=True)
        self.storage.log_directory.mkdir(parents=True, exist_ok=True)

    def public_configuration(self) -> dict:
        """Return configuration without exposing credentials."""
        return {
            "environment": self.environment,
            "project_name": self.project_name,
            "log_level": self.log_level,
            "model": {
                "provider": self.model.provider,
                "model_name": self.model.model_name,
                "base_url": self.model.base_url,
                "timeout_seconds": self.model.timeout_seconds,
                "max_retries": self.model.max_retries,
                "temperature": self.model.temperature,
                "max_output_tokens": self.model.max_output_tokens,
            },
            "runtime": self.runtime.model_dump(),
            "safety": self.safety.model_dump(),
            "storage": {
                "database_path": str(self.storage.database_path),
                "checkpoint_directory": str(self.storage.checkpoint_directory),
                "artifact_directory": str(self.storage.artifact_directory),
                "log_directory": str(self.storage.log_directory),
            },
            "research": self.research.model_dump(),
        }


def load_settings() -> AgentLabSettings:
    """Load and validate the complete application configuration."""
    return AgentLabSettings()


settings = load_settings()
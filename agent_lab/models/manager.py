
"""Independent Agent Laboratory — Model Manager.

Creates and manages model providers and the central ModelGateway.

API credentials are read from environment variables. They are
never stored in source code or written to logs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from agent_lab.models.gateway import ModelGateway
from agent_lab.models.openai_provider import OpenAIProvider


@dataclass(frozen=True, slots=True)
class ModelManagerConfig:
    """Configuration for model-provider construction."""

    default_model: str = "gpt-4.1"
    provider_name: str = "openai"
    api_key_environment_variable: str = "OPENAI_API_KEY"
    base_url: str | None = None
    timeout: float = 120.0
    max_retries: int = 3
    max_concurrent_requests: int = 8

    def __post_init__(self) -> None:
        if not self.default_model.strip():
            raise ValueError("default_model cannot be empty.")

        if not self.provider_name.strip():
            raise ValueError("provider_name cannot be empty.")

        if not self.api_key_environment_variable.strip():
            raise ValueError(
                "API key environment variable cannot be empty."
            )

        if self.timeout <= 0:
            raise ValueError("timeout must be positive.")

        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative.")

        if self.max_concurrent_requests < 1:
            raise ValueError(
                "max_concurrent_requests must be positive."
            )


class ModelManager:
    """Owns provider construction and gateway lifecycle."""

    def __init__(
        self,
        gateway: ModelGateway,
        provider: OpenAIProvider,
        config: ModelManagerConfig,
    ) -> None:
        self.gateway = gateway
        self.provider = provider
        self.config = config
        self._closed = False

    @classmethod
    def from_environment(
        cls,
        config: ModelManagerConfig | None = None,
    ) -> ModelManager:
        """Build a working OpenAI-backed gateway from environment."""

        selected_config = config or ModelManagerConfig()

        api_key = os.getenv(
            selected_config.api_key_environment_variable
        )

        if not api_key or not api_key.strip():
            raise RuntimeError(
                "Missing model API credentials. Set the "
                f"{selected_config.api_key_environment_variable} "
                "environment variable before starting the system."
            )

        provider = OpenAIProvider(
            api_key=api_key,
            default_model=selected_config.default_model,
            base_url=selected_config.base_url,
            timeout=selected_config.timeout,
            max_retries=selected_config.max_retries,
        )

        gateway = ModelGateway(
            default_provider=selected_config.provider_name,
            max_concurrent_requests=(
                selected_config.max_concurrent_requests
            ),
        )

        gateway.register_provider(
            selected_config.provider_name,
            provider,
        )

        return cls(
            gateway=gateway,
            provider=provider,
            config=selected_config,
        )

    async def close(self) -> None:
        """Close provider resources safely and only once."""

        if self._closed:
            return

        self._closed = True
        await self.gateway.close()

    async def __aenter__(self) -> ModelManager:
        if self._closed:
            raise RuntimeError(
                "Cannot enter a closed ModelManager."
            )

        return self

    async def __aexit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        await self.close()


__all__ = [
    "ModelManagerConfig",
    "ModelManager",
]

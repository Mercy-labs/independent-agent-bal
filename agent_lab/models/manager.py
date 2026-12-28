
"""Independent Agent Laboratory — Model Manager.

Constructs and manages the model provider and central ModelGateway.

Credentials are loaded from environment variables and are never
written into source code or application logs.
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
    api_key_environment_variable: str = "OPENAI_API_KEY"
    base_url: str | None = None
    timeout_seconds: float = 120.0
    provider_retries: int = 3
    gateway_retries: int = 3
    max_concurrent_requests_per_provider: int = 8
    retry_base_delay: float = 1.0
    retry_max_delay: float = 20.0

    def __post_init__(self) -> None:
        if not self.default_model.strip():
            raise ValueError("default_model cannot be empty.")

        if not self.api_key_environment_variable.strip():
            raise ValueError(
                "API key environment variable cannot be empty."
            )

        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

        if self.provider_retries < 0:
            raise ValueError(
                "provider_retries cannot be negative."
            )

        if self.gateway_retries < 0:
            raise ValueError(
                "gateway_retries cannot be negative."
            )

        if self.max_concurrent_requests_per_provider < 1:
            raise ValueError(
                "Concurrency must be at least one."
            )

        if self.retry_base_delay <= 0:
            raise ValueError(
                "retry_base_delay must be positive."
            )

        if self.retry_max_delay < self.retry_base_delay:
            raise ValueError(
                "retry_max_delay cannot be below retry_base_delay."
            )


class ModelManager:
    """Owns the provider and gateway lifecycle."""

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
        """Construct a provider and gateway using environment credentials."""

        selected_config = config or ModelManagerConfig()

        api_key = os.getenv(
            selected_config.api_key_environment_variable
        )

        if not api_key or not api_key.strip():
            raise RuntimeError(
                "Model API credentials are missing. Set the "
                f"{selected_config.api_key_environment_variable} "
                "environment variable before starting the system."
            )

        provider = OpenAIProvider(
            api_key=api_key,
            default_model=selected_config.default_model,
            base_url=selected_config.base_url,
            timeout_seconds=selected_config.timeout_seconds,
            max_retries=selected_config.provider_retries,
        )

        gateway = ModelGateway(
            default_provider=provider.provider_name,
            max_concurrent_requests_per_provider=(
                selected_config.max_concurrent_requests_per_provider
            ),
            max_retries=selected_config.gateway_retries,
            retry_base_delay=selected_config.retry_base_delay,
            retry_max_delay=selected_config.retry_max_delay,
        )

        gateway.register_provider(provider)

        return cls(
            gateway=gateway,
            provider=provider,
            config=selected_config,
        )

    @property
    def closed(self) -> bool:
        """Whether the manager has been shut down."""

        return self._closed

    async def close(self) -> None:
        """Close the gateway and its provider resources."""

        if self._closed:
            return

        await self.gateway.close()
        self._closed = True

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

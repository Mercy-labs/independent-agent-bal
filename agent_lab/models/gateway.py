
"""
Independent Agent Laboratory — Model Gateway.

Centralised model access for all agents.

Responsibilities:
- Register and manage model providers.
- Route requests to selected providers.
- Control concurrent requests.
- Retry transient provider failures.
- Track request statistics.
- Perform provider health checks.
- Stream model responses.
- Manage provider shutdown.

The gateway does not execute model-requested tools.
Tool execution belongs to the controlled tool subsystem.
"""

from __future__ import annotations

import asyncio
import logging

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from agent_lab.models.interfaces import (
    GenerationRequest,
    GenerationResponse,
    ModelProvider,
    ModelRateLimitError,
    ModelUnavailableError,
    StreamEvent,
)


logger = logging.getLogger("agent_lab.models.gateway")


@dataclass(frozen=True, slots=True)
class ProviderStatistics:
    """Snapshot of provider request statistics."""

    provider_name: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    retried_requests: int
    input_tokens: int
    output_tokens: int
    last_request_at: datetime | None


@dataclass(slots=True)
class _MutableStatistics:
    """Internal provider statistics."""

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    retried_requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    last_request_at: datetime | None = None


class ModelGatewayError(Exception):
    """Base exception for gateway operations."""


class ProviderNotRegisteredError(ModelGatewayError):
    """Raised when a requested provider is unavailable."""


class DuplicateProviderError(ModelGatewayError):
    """Raised when a provider is registered twice."""


class GatewayClosedError(ModelGatewayError):
    """Raised when operations are attempted after shutdown."""


class ModelGateway:
    """
    Central gateway for model-provider communication.

    Each provider receives an independent concurrency semaphore.
    Requests are routed through the gateway rather than allowing
    agents to manage provider clients directly.
    """

    def __init__(
        self,
        default_provider: str = "openai",
        max_concurrent_requests_per_provider: int = 8,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        retry_max_delay: float = 20.0,
    ) -> None:
        if not default_provider.strip():
            raise ValueError("Default provider cannot be empty.")

        if max_concurrent_requests_per_provider < 1:
            raise ValueError(
                "Provider concurrency must be at least one."
            )

        if max_retries < 0:
            raise ValueError("Maximum retries cannot be negative.")

        if retry_base_delay <= 0:
            raise ValueError("Retry base delay must be positive.")

        if retry_max_delay < retry_base_delay:
            raise ValueError(
                "Maximum retry delay cannot be lower than base delay."
            )

        self.default_provider = default_provider.strip().lower()
        self.max_concurrent_requests_per_provider = (
            max_concurrent_requests_per_provider
        )
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.retry_max_delay = retry_max_delay

        self._providers: dict[str, ModelProvider] = {}
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._statistics: dict[str, _MutableStatistics] = {}

        self._lock = asyncio.Lock()
        self._closed = False

    @property
    def registered_providers(self) -> tuple[str, ...]:
        return tuple(self._providers.keys())

    @property
    def closed(self) -> bool:
        return self._closed

    def register_provider(
        self,
        provider: ModelProvider,
    ) -> None:
        """
        Register a provider implementation.

        Provider names must be unique and stable.
        """

        if self._closed:
            raise GatewayClosedError(
                "Cannot register providers after gateway shutdown."
            )

        name = provider.provider_name.strip().lower()

        if not name:
            raise ValueError("Provider name cannot be empty.")

        if name in self._providers:
            raise DuplicateProviderError(
                f"Provider already registered: {name}"
            )

        self._providers[name] = provider

        self._semaphores[name] = asyncio.Semaphore(
            self.max_concurrent_requests_per_provider
        )

        self._statistics[name] = _MutableStatistics()

        logger.info("Model provider registered: %s", name)

    def unregister_provider(
        self,
        provider_name: str,
    ) -> ModelProvider:
        """Remove a provider without closing its client."""

        if self._closed:
            raise GatewayClosedError("Gateway is closed.")

        name = provider_name.strip().lower()

        provider = self._providers.pop(name, None)

        if provider is None:
            raise ProviderNotRegisteredError(name)

        self._semaphores.pop(name, None)

        logger.info("Model provider unregistered: %s", name)

        return provider

    def _get_provider(
        self,
        provider_name: str | None,
    ) -> tuple[str, ModelProvider]:
        """Resolve a provider name to its implementation."""

        if self._closed:
            raise GatewayClosedError("Gateway is closed.")

        name = (
            provider_name.strip().lower()
            if provider_name is not None
            else self.default_provider
        )

        provider = self._providers.get(name)

        if provider is None:
            raise ProviderNotRegisteredError(
                f"No provider registered under '{name}'."
            )

        return name, provider

    def _get_semaphore(
        self,
        provider_name: str,
    ) -> asyncio.Semaphore:
        semaphore = self._semaphores.get(provider_name)

        if semaphore is None:
            raise ProviderNotRegisteredError(provider_name)

        return semaphore

    async def _record_request_start(
        self,
        provider_name: str,
    ) -> None:
        async with self._lock:
            statistics = self._statistics[provider_name]
            statistics.total_requests += 1
            statistics.last_request_at = datetime.now(
                timezone.utc
            )

    async def _record_success(
        self,
        provider_name: str,
        response: GenerationResponse,
    ) -> None:
        async with self._lock:
            statistics = self._statistics[provider_name]

            statistics.successful_requests += 1
            statistics.input_tokens += response.usage.input_tokens
            statistics.output_tokens += response.usage.output_tokens

    async def _record_failure(
        self,
        provider_name: str,
    ) -> None:
        async with self._lock:
            self._statistics[provider_name].failed_requests += 1

    async def _record_retry(
        self,
        provider_name: str,
    ) -> None:
        async with self._lock:
            self._statistics[provider_name].retried_requests += 1

    async def generate(
        self,
        request: GenerationRequest,
        provider_name: str | None = None,
    ) -> GenerationResponse:
        """
        Generate a response through the selected provider.

        Transient rate-limit and availability errors are retried
        with bounded exponential backoff.

        Non-transient failures are returned immediately.
        """

        name, provider = self._get_provider(provider_name)
        semaphore = self._get_semaphore(name)

        await self._record_request_start(name)

        try:
            async with semaphore:
                for attempt in range(self.max_retries + 1):
                    try:
                        response = await provider.generate(request)

                        await self._record_success(
                            name,
                            response,
                        )

                        return response

                    except (
                        ModelRateLimitError,
                        ModelUnavailableError,
                    ):
                        if attempt >= self.max_retries:
                            raise

                        await self._record_retry(name)

                        delay = min(
                            self.retry_base_delay * (2 ** attempt),
                            self.retry_max_delay,
                        )

                        logger.warning(
                            "Retrying provider %s after attempt %s; "
                            "waiting %.2f seconds.",
                            name,
                            attempt + 1,
                            delay,
                        )

                        await asyncio.sleep(delay)

        except asyncio.CancelledError:
            raise

        except Exception:
            await self._record_failure(name)
            logger.exception(
                "Gateway request failed for provider %s.",
                name,
            )
            raise

        raise ModelGatewayError(
            "Generation ended without a response."
        )

    async def stream(
        self,
        request: GenerationRequest,
        provider_name: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """
        Stream events from a provider.

        Streaming retries are deliberately not attempted after
        generation starts, because replaying a partially delivered
        response could duplicate content.
        """

        name, provider = self._get_provider(provider_name)
        semaphore = self._get_semaphore(name)

        await self._record_request_start(name)

        try:
            async with semaphore:
                async for event in provider.stream(request):
                    yield event

        except asyncio.CancelledError:
            raise

        except Exception:
            await self._record_failure(name)

            logger.exception(
                "Streaming request failed for provider %s.",
                name,
            )

            raise

        else:
            async with self._lock:
                self._statistics[name].successful_requests += 1

    async def health_check(
        self,
        provider_name: str | None = None,
    ) -> dict[str, bool]:
        """
        Check one provider or all registered providers.

        Each provider is checked independently so one unavailable
        provider does not prevent checks of the others.
        """

        if self._closed:
            raise GatewayClosedError("Gateway is closed.")

        if provider_name is not None:
            name, provider = self._get_provider(provider_name)
            providers = {name: provider}
        else:
            providers = dict(self._providers)

        results: dict[str, bool] = {}

        async def check(
            name: str,
            provider: ModelProvider,
        ) -> None:
            try:
                results[name] = await provider.health_check()
            except Exception as exc:
                logger.warning(
                    "Health check failed for %s: %s",
                    name,
                    type(exc).__name__,
                )
                results[name] = False

        await asyncio.gather(
            *[
                check(name, provider)
                for name, provider in providers.items()
            ]
        )

        return results

    async def get_statistics(
        self,
        provider_name: str | None = None,
    ) -> tuple[ProviderStatistics, ...]:
        """Return immutable provider usage statistics."""

        if self._closed:
            raise GatewayClosedError("Gateway is closed.")

        async with self._lock:
            if provider_name is not None:
                name = provider_name.strip().lower()

                if name not in self._statistics:
                    raise ProviderNotRegisteredError(name)

                names = [name]
            else:
                names = list(self._statistics)

            return tuple(
                ProviderStatistics(
                    provider_name=name,
                    total_requests=self._statistics[
                        name
                    ].total_requests,
                    successful_requests=self._statistics[
                        name
                    ].successful_requests,
                    failed_requests=self._statistics[
                        name
                    ].failed_requests,
                    retried_requests=self._statistics[
                        name
                    ].retried_requests,
                    input_tokens=self._statistics[
                        name
                    ].input_tokens,
                    output_tokens=self._statistics[
                        name
                    ].output_tokens,
                    last_request_at=self._statistics[
                        name
                    ].last_request_at,
                )
                for name in names
            )

    async def close(self) -> None:
        """
        Close every registered provider.

        Provider clients are closed concurrently. The gateway
        cannot be reused after this operation.
        """

        if self._closed:
            return

        self._closed = True

        providers = list(self._providers.values())

        async def close_provider(provider: ModelProvider) -> None:
            close_method: Any = getattr(provider, "close", None)

            if close_method is None:
                return

            try:
                await close_method()
            except Exception:
                logger.exception(
                    "Failed to close provider %s.",
                    provider.provider_name,
                )

        await asyncio.gather(
            *[
                close_provider(provider)
                for provider in providers
            ]
        )

        self._providers.clear()
        self._semaphores.clear()

        logger.info("Model gateway closed.")

    async def __aenter__(self) -> ModelGateway:
        if self._closed:
            raise GatewayClosedError("Gateway is closed.")

        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
    ) -> None:
        await self.close()


__all__ = [
    "ProviderStatistics",
    "ModelGatewayError",
    "ProviderNotRegisteredError",
    "DuplicateProviderError",
    "GatewayClosedError",
    "ModelGateway",
]

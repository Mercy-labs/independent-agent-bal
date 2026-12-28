
"""
Independent Agent Laboratory — OpenAI Provider.

Provides real asynchronous model access through the OpenAI SDK.

Features:
- Asynchronous chat completion requests.
- Tool/function calling.
- Streaming text and tool arguments.
- Normalised token usage.
- Model capability reporting.
- Provider health checks.
- API error classification.

Install the provider dependency with:

    pip install -e ".[models]"
"""

from __future__ import annotations

import json
import logging
import uuid

from collections.abc import AsyncIterator, Mapping
from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)

from agent_lab.models.interfaces import (
    FinishReason,
    GenerationRequest,
    GenerationResponse,
    ModelAuthenticationError,
    ModelCapabilities,
    ModelContextLengthError,
    ModelError,
    ModelProvider,
    ModelRateLimitError,
    ModelResponseError,
    ModelUnavailableError,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TokenUsage,
    ToolCall,
)


logger = logging.getLogger("agent_lab.models.openai")


class OpenAIProvider(ModelProvider):
    """
    Concrete asynchronous OpenAI model provider.

    API credentials are supplied at construction time.
    This class never stores credentials in logs or response metadata.

    The provider uses the Chat Completions API and normalises its
    responses into the project's provider-independent interfaces.
    """

    def __init__(
        self,
        api_key: str,
        default_model: str = "gpt-4.1",
        base_url: str | None = None,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        organization: str | None = None,
        project: str | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("An OpenAI API key is required.")

        if not default_model or not default_model.strip():
            raise ValueError("A default model name is required.")

        if timeout_seconds <= 0:
            raise ValueError("Timeout must be positive.")

        if max_retries < 0:
            raise ValueError("Maximum retries cannot be negative.")

        self._default_model = default_model.strip()

        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=max_retries,
            organization=organization,
            project=project,
        )

        self._closed = False

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def default_model(self) -> str:
        return self._default_model

    def _ensure_open(self) -> None:
        if self._closed:
            raise ModelUnavailableError(
                "The OpenAI provider client has been closed."
            )

    @staticmethod
    def _convert_message(message: Message) -> dict[str, Any]:
        """Convert an internal message to Chat Completions format."""

        converted: dict[str, Any] = {
            "role": message.role.value,
        }

        if message.content is not None:
            converted["content"] = message.content

        if message.name is not None:
            converted["name"] = message.name

        if message.tool_call_id is not None:
            converted["tool_call_id"] = message.tool_call_id

        return converted

    @staticmethod
    def _convert_tools(request: GenerationRequest) -> list[dict[str, Any]]:
        """Convert internal tool definitions to OpenAI format."""

        converted: list[dict[str, Any]] = []

        for tool in request.tools:
            converted.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": dict(tool.parameters),
                        "strict": tool.strict,
                    },
                }
            )

        return converted

    def _build_request(
        self,
        request: GenerationRequest,
        stream: bool = False,
    ) -> dict[str, Any]:
        """Build a provider-specific API request."""

        model = request.model or self._default_model

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                self._convert_message(message)
                for message in request.messages
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
        }

        if request.top_p is not None:
            payload["top_p"] = request.top_p

        if request.stop_sequences:
            payload["stop"] = list(request.stop_sequences)

        if request.tools:
            payload["tools"] = self._convert_tools(request)
            payload["tool_choice"] = request.tool_choice
        elif request.tool_choice != "auto":
            raise ModelResponseError(
                "Tool choice cannot be specified without tools."
            )

        if request.response_format is not None:
            payload["response_format"] = dict(
                request.response_format
            )

        if stream:
            payload["stream"] = True
            payload["stream_options"] = {
                "include_usage": True,
            }

        return payload

    @staticmethod
    def _normalise_finish_reason(
        reason: str | None,
    ) -> FinishReason:
        """Translate OpenAI finish reasons."""

        mapping = {
            "stop": FinishReason.STOP,
            "length": FinishReason.LENGTH,
            "tool_calls": FinishReason.TOOL_CALLS,
            "content_filter": FinishReason.CONTENT_FILTER,
            "function_call": FinishReason.TOOL_CALLS,
        }

        if reason is None:
            return FinishReason.UNKNOWN

        return mapping.get(reason, FinishReason.UNKNOWN)

    @staticmethod
    def _normalise_usage(usage: Any) -> TokenUsage:
        """Translate provider token usage into the shared structure."""

        if usage is None:
            return TokenUsage()

        input_tokens = int(
            getattr(usage, "prompt_tokens", 0) or 0
        )

        output_tokens = int(
            getattr(usage, "completion_tokens", 0) or 0
        )

        total_tokens = int(
            getattr(usage, "total_tokens", 0) or 0
        )

        prompt_details = getattr(
            usage,
            "prompt_tokens_details",
            None,
        )

        cached_tokens = int(
            getattr(prompt_details, "cached_tokens", 0) or 0
        )

        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cached_input_tokens=cached_tokens,
        )

    @staticmethod
    def _normalise_tool_calls(
        raw_tool_calls: Any,
    ) -> tuple[ToolCall, ...]:
        """Convert provider tool calls into validated internal calls."""

        calls: list[ToolCall] = []

        for raw_call in raw_tool_calls or []:
            function = raw_call.function

            try:
                arguments = json.loads(function.arguments or "{}")
            except json.JSONDecodeError as exc:
                raise ModelResponseError(
                    f"Invalid JSON in tool call {raw_call.id}."
                ) from exc

            if not isinstance(arguments, dict):
                raise ModelResponseError(
                    "Tool arguments must decode to a JSON object."
                )

            calls.append(
                ToolCall(
                    call_id=raw_call.id,
                    name=function.name,
                    arguments=arguments,
                )
            )

        return tuple(calls)

    @staticmethod
    def _raise_normalised_error(exc: Exception) -> None:
        """Translate SDK errors into provider-independent exceptions."""

        if isinstance(exc, AuthenticationError):
            raise ModelAuthenticationError(
                "OpenAI rejected the supplied API credentials."
            ) from exc

        if isinstance(exc, RateLimitError):
            raise ModelRateLimitError(
                "OpenAI rate limit reached."
            ) from exc

        if isinstance(exc, APITimeoutError):
            raise ModelUnavailableError(
                "OpenAI request timed out."
            ) from exc

        if isinstance(exc, APIConnectionError):
            raise ModelUnavailableError(
                "Could not connect to the OpenAI API."
            ) from exc

        if isinstance(exc, BadRequestError):
            message = str(exc).lower()

            if (
                "context_length_exceeded" in message
                or "maximum context length" in message
                or "too many tokens" in message
            ):
                raise ModelContextLengthError(
                    "The request exceeded the model context limit."
                ) from exc

            raise ModelResponseError(
                "OpenAI rejected the generation request."
            ) from exc

        if isinstance(exc, APIStatusError):
            raise ModelUnavailableError(
                f"OpenAI returned HTTP status {exc.status_code}."
            ) from exc

        if isinstance(exc, APIError):
            raise ModelUnavailableError(
                "The OpenAI API reported an error."
            ) from exc

        raise ModelError(
            f"Unexpected provider failure: {type(exc).__name__}"
        ) from exc

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:
        """Generate a complete response from an OpenAI model."""

        self._ensure_open()

        payload = self._build_request(request)

        try:
            response = await self._client.chat.completions.create(
                **payload
            )

            if not response.choices:
                raise ModelResponseError(
                    "OpenAI returned no completion choices."
                )

            choice = response.choices[0]
            message = choice.message

            tool_calls = self._normalise_tool_calls(
                message.tool_calls
            )

            return GenerationResponse(
                response_id=response.id,
                model=response.model,
                provider=self.provider_name,
                content=message.content,
                tool_calls=tool_calls,
                finish_reason=self._normalise_finish_reason(
                    choice.finish_reason
                ),
                usage=self._normalise_usage(response.usage),
                raw_metadata={
                    "created": response.created,
                    "system_fingerprint": response.system_fingerprint,
                },
            )

        except ModelError:
            raise

        except Exception as exc:
            self._raise_normalised_error(exc)

        raise ModelError("Unreachable generation state.")

    async def stream(
        self,
        request: GenerationRequest,
    ) -> AsyncIterator[StreamEvent]:
        """
        Stream text and tool-call information.

        Tool arguments are emitted as incremental deltas. A completed
        ToolCall event is emitted only after its JSON arguments have
        been fully received and validated.
        """

        self._ensure_open()

        payload = self._build_request(
            request,
            stream=True,
        )

        tool_buffers: dict[int, dict[str, str]] = {}

        yield StreamEvent(
            event_type=StreamEventType.STARTED,
            metadata={
                "provider": self.provider_name,
                "model": request.model or self._default_model,
            },
        )

        try:
            stream = await self._client.chat.completions.create(
                **payload
            )

            async for chunk in stream:
                if chunk.usage is not None:
                    yield StreamEvent(
                        event_type=StreamEventType.USAGE,
                        usage=self._normalise_usage(chunk.usage),
                    )

                if not chunk.choices:
                    continue

                choice = chunk.choices[0]
                delta = choice.delta

                if delta.content:
                    yield StreamEvent(
                        event_type=StreamEventType.TEXT_DELTA,
                        text=delta.content,
                    )

                for partial_call in delta.tool_calls or []:
                    index = partial_call.index

                    if index not in tool_buffers:
                        tool_buffers[index] = {
                            "id": partial_call.id or "",
                            "name": "",
                            "arguments": "",
                        }

                        yield StreamEvent(
                            event_type=StreamEventType.TOOL_CALL_STARTED,
                            metadata={
                                "index": index,
                                "call_id": partial_call.id,
                            },
                        )

                    buffer = tool_buffers[index]

                    if partial_call.id:
                        buffer["id"] = partial_call.id

                    if partial_call.function is not None:
                        if partial_call.function.name:
                            buffer["name"] += (
                                partial_call.function.name
                            )

                        if partial_call.function.arguments:
                            argument_delta = (
                                partial_call.function.arguments
                            )

                            buffer["arguments"] += argument_delta

                            yield StreamEvent(
                                event_type=(
                                    StreamEventType.TOOL_ARGUMENT_DELTA
                                ),
                                text=argument_delta,
                                metadata={
                                    "index": index,
                                    "call_id": buffer["id"],
                                },
                            )

            for index, buffer in sorted(tool_buffers.items()):
                try:
                    arguments = json.loads(
                        buffer["arguments"] or "{}"
                    )
                except json.JSONDecodeError as exc:
                    raise ModelResponseError(
                        "Streamed tool arguments contained invalid JSON."
                    ) from exc

                if not isinstance(arguments, dict):
                    raise ModelResponseError(
                        "Streamed tool arguments must be a JSON object."
                    )

                if not buffer["id"] or not buffer["name"]:
                    raise ModelResponseError(
                        "Streamed tool call was missing its identity."
                    )

                completed_call = ToolCall(
                    call_id=buffer["id"],
                    name=buffer["name"],
                    arguments=arguments,
                )

                yield StreamEvent(
                    event_type=StreamEventType.TOOL_CALL_COMPLETED,
                    tool_call=completed_call,
                    metadata={"index": index},
                )

            yield StreamEvent(
                event_type=StreamEventType.COMPLETED,
            )

        except ModelError:
            raise

        except Exception as exc:
            self._raise_normalised_error(exc)

    async def get_capabilities(
        self,
        model: str,
    ) -> ModelCapabilities:
        """
        Return the provider features supported by this adapter.

        Context and output limits are left unknown because they vary
        between model versions and should not be guessed.
        """

        if not model or not model.strip():
            raise ValueError("Model name cannot be empty.")

        return ModelCapabilities(
            model_id=model.strip(),
            provider=self.provider_name,
            supports_streaming=True,
            supports_tool_calling=True,
            supports_vision=False,
            supports_json_mode=True,
            supports_structured_output=False,
            maximum_context_tokens=None,
            maximum_output_tokens=None,
        )

    async def health_check(self) -> bool:
        """
        Check connectivity and access to the configured model.

        This makes a real API request. A successful result confirms
        that the credentials can retrieve the model metadata.
        """

        self._ensure_open()

        try:
            await self._client.models.retrieve(
                self._default_model
            )
            return True

        except Exception as exc:
            logger.warning(
                "OpenAI health check failed: %s",
                type(exc).__name__,
            )
            return False

    async def close(self) -> None:
        """Close the underlying asynchronous HTTP client."""

        if self._closed:
            return

        await self._client.close()
        self._closed = True

    async def __aenter__(self) -> OpenAIProvider:
        self._ensure_open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
    ) -> None:
        await self.close()


__all__ = [
    "OpenAIProvider",
]

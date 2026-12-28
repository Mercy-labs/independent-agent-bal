
"""
Independent Agent Laboratory — Model Interfaces.

Defines the provider-independent contracts used by the model
gateway and all model-backed agents.

Responsibilities:
- Standardised conversation messages.
- Model generation requests and responses.
- Tool-call representation.
- Token usage accounting.
- Model capability descriptions.
- Streaming response events.
- Provider interface contracts.

Concrete provider implementations belong in separate modules.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class FinishReason(str, Enum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"
    UNKNOWN = "unknown"


class ModelError(Exception):
    """Base exception for model integration failures."""


class ModelAuthenticationError(ModelError):
    """Raised when a provider rejects authentication."""


class ModelRateLimitError(ModelError):
    """Raised when a provider imposes a request rate limit."""


class ModelUnavailableError(ModelError):
    """Raised when a model or provider is unavailable."""


class ModelContextLengthError(ModelError):
    """Raised when a request exceeds the model context limit."""


class ModelResponseError(ModelError):
    """Raised when a provider returns an invalid response."""


class ModelConfigurationError(ModelError):
    """Raised when model configuration is invalid."""


@dataclass(frozen=True, slots=True)
class Message:
    """A single conversation message."""

    role: MessageRole
    content: str | None = None
    name: str | None = None
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        if self.content is None and self.role != MessageRole.ASSISTANT:
            raise ValueError(
                "Only assistant messages may omit textual content."
            )

        if self.role == MessageRole.TOOL and not self.tool_call_id:
            raise ValueError(
                "Tool messages must include a tool_call_id."
            )

        if self.name is not None and not self.name.strip():
            raise ValueError("Message name cannot be empty.")


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """A tool's public description and JSON input schema."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    strict: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Tool name cannot be empty.")

        if not self.description.strip():
            raise ValueError("Tool description cannot be empty.")

        if self.parameters.get("type") != "object":
            raise ValueError(
                "Tool parameters must use a JSON object schema."
            )


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A model-requested invocation of an external tool."""

    call_id: str
    name: str
    arguments: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.call_id.strip():
            raise ValueError("Tool call identifier cannot be empty.")

        if not self.name.strip():
            raise ValueError("Tool name cannot be empty.")


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Token accounting information returned by a provider."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_input_tokens: int = 0

    def __post_init__(self) -> None:
        values = (
            self.input_tokens,
            self.output_tokens,
            self.total_tokens,
            self.cached_input_tokens,
        )

        if any(value < 0 for value in values):
            raise ValueError("Token counts cannot be negative.")

        if self.total_tokens < self.input_tokens + self.output_tokens:
            raise ValueError(
                "Total tokens cannot be lower than input plus output tokens."
            )

        if self.cached_input_tokens > self.input_tokens:
            raise ValueError(
                "Cached input tokens cannot exceed input tokens."
            )


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    """Describes the supported features of a model."""

    model_id: str
    provider: str

    supports_streaming: bool = False
    supports_tool_calling: bool = False
    supports_vision: bool = False
    supports_json_mode: bool = False
    supports_structured_output: bool = False

    maximum_context_tokens: int | None = None
    maximum_output_tokens: int | None = None

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("Model identifier cannot be empty.")

        if not self.provider.strip():
            raise ValueError("Provider name cannot be empty.")

        if (
            self.maximum_context_tokens is not None
            and self.maximum_context_tokens <= 0
        ):
            raise ValueError(
                "Maximum context tokens must be positive."
            )

        if (
            self.maximum_output_tokens is not None
            and self.maximum_output_tokens <= 0
        ):
            raise ValueError(
                "Maximum output tokens must be positive."
            )


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    """A complete request to generate a model response."""

    messages: tuple[Message, ...]

    model: str | None = None
    temperature: float = 0.2
    max_output_tokens: int = 8192
    top_p: float | None = None

    tools: tuple[ToolDefinition, ...] = ()
    tool_choice: str = "auto"

    response_format: Mapping[str, Any] | None = None

    stop_sequences: tuple[str, ...] = ()
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("Generation requests require messages.")

        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("Temperature must be between 0 and 2.")

        if self.max_output_tokens <= 0:
            raise ValueError("Maximum output tokens must be positive.")

        if self.top_p is not None and not 0.0 <= self.top_p <= 1.0:
            raise ValueError("top_p must be between 0 and 1.")

        if self.model is not None and not self.model.strip():
            raise ValueError("Model name cannot be empty.")

        if self.tool_choice not in (
            "auto",
            "none",
            "required",
        ):
            raise ValueError("Unsupported tool choice.")

        if self.tool_choice == "required" and not self.tools:
            raise ValueError(
                "Required tool choice needs at least one tool."
            )

        names = [tool.name for tool in self.tools]

        if len(names) != len(set(names)):
            raise ValueError("Tool names must be unique.")

        if any(not sequence for sequence in self.stop_sequences):
            raise ValueError("Stop sequences cannot be empty.")


@dataclass(frozen=True, slots=True)
class GenerationResponse:
    """Normalised model response independent of provider."""

    response_id: str
    model: str
    provider: str

    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    finish_reason: FinishReason = FinishReason.UNKNOWN
    usage: TokenUsage = field(default_factory=TokenUsage)

    raw_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.response_id.strip():
            raise ValueError("Response identifier cannot be empty.")

        if not self.model.strip():
            raise ValueError("Response model cannot be empty.")

        if not self.provider.strip():
            raise ValueError("Response provider cannot be empty.")

        if self.content is None and not self.tool_calls:
            if self.finish_reason != FinishReason.CONTENT_FILTER:
                raise ValueError(
                    "Response must contain text or tool calls."
                )


class StreamEventType(str, Enum):
    STARTED = "started"
    TEXT_DELTA = "text_delta"
    TOOL_CALL_STARTED = "tool_call_started"
    TOOL_ARGUMENT_DELTA = "tool_argument_delta"
    TOOL_CALL_COMPLETED = "tool_call_completed"
    USAGE = "usage"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """A single event emitted during streaming generation."""

    event_type: StreamEventType

    text: str | None = None
    tool_call: ToolCall | None = None
    usage: TokenUsage | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            self.event_type == StreamEventType.TEXT_DELTA
            and self.text is None
        ):
            raise ValueError("Text delta events require text.")

        if (
            self.event_type == StreamEventType.TOOL_CALL_COMPLETED
            and self.tool_call is None
        ):
            raise ValueError(
                "Completed tool-call events require a tool call."
            )

        if (
            self.event_type == StreamEventType.USAGE
            and self.usage is None
        ):
            raise ValueError("Usage events require token usage.")


class ModelProvider(Protocol):
    """
    Contract for a concrete language model provider.

    Implementations must translate standardised requests into
    provider-specific API requests and normalise provider responses.
    """

    @property
    def provider_name(self) -> str:
        """Return the provider's unique name."""
        ...

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:
        """Generate a complete model response."""
        ...

    def stream(
        self,
        request: GenerationRequest,
    ) -> AsyncIterator[StreamEvent]:
        """Stream normalised generation events."""
        ...

    async def get_capabilities(
        self,
        model: str,
    ) -> ModelCapabilities:
        """Return capabilities for a specific model."""
        ...

    async def health_check(self) -> bool:
        """Check whether the provider is reachable and usable."""
        ...


__all__ = [
    "MessageRole",
    "FinishReason",
    "ModelError",
    "ModelAuthenticationError",
    "ModelRateLimitError",
    "ModelUnavailableError",
    "ModelContextLengthError",
    "ModelResponseError",
    "ModelConfigurationError",
    "Message",
    "ToolDefinition",
    "ToolCall",
    "TokenUsage",
    "ModelCapabilities",
    "GenerationRequest",
    "GenerationResponse",
    "StreamEventType",
    "StreamEvent",
    "ModelProvider",
]

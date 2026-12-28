
"""Independent Agent Laboratory — Model Agent.

A model-backed agent that executes assigned tasks through the
central ModelGateway.

The agent does not manage API credentials or execute tools.
Those responsibilities belong to dedicated subsystems.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from agent_lab.models.gateway import ModelGateway
from agent_lab.models.interfaces import (
    FinishReason,
    GenerationRequest,
    Message,
    MessageRole,
)
from agent_lab.runtime import AgentContext, AgentMetadata


@dataclass(frozen=True, slots=True)
class ModelAgentConfig:
    """Configuration for an individual model-backed agent."""

    agent_id: str
    name: str
    description: str
    system_prompt: str

    model: str | None = None
    provider_name: str | None = None

    temperature: float = 0.2
    max_output_tokens: int = 4096

    def __post_init__(self) -> None:
        if not self.agent_id.strip():
            raise ValueError("agent_id cannot be empty.")

        if not self.name.strip():
            raise ValueError("name cannot be empty.")

        if not self.system_prompt.strip():
            raise ValueError("system_prompt cannot be empty.")

        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(
                "temperature must be between 0 and 2."
            )

        if self.max_output_tokens < 1:
            raise ValueError(
                "max_output_tokens must be positive."
            )

        if self.model is not None and not self.model.strip():
            raise ValueError("model cannot be blank.")

        if (
            self.provider_name is not None
            and not self.provider_name.strip()
        ):
            raise ValueError("provider_name cannot be blank.")


class ModelAgent:
    """An agent that performs tasks using a language model."""

    def __init__(
        self,
        gateway: ModelGateway,
        config: ModelAgentConfig,
    ) -> None:
        self._gateway = gateway
        self.config = config

    @property
    def metadata(self) -> AgentMetadata:
        """Return the agent's registration metadata."""

        return AgentMetadata(
            agent_id=self.config.agent_id,
            name=self.config.name,
            description=self.config.description,
            capabilities=(
                "model_generation",
                "reasoning",
                "text_generation",
                "task_execution",
            ),
        )

    async def execute(
        self,
        context: AgentContext,
    ) -> dict[str, Any]:
        """Execute an assigned task through the model gateway."""

        if context.agent_id != self.config.agent_id:
            raise ValueError(
                f"Task assigned to {context.agent_id!r}, "
                f"but this agent is {self.config.agent_id!r}."
            )

        if not isinstance(context.payload, Mapping):
            raise TypeError(
                "Agent task payload must be a mapping."
            )

        task = context.payload.get("task")

        if not isinstance(task, str) or not task.strip():
            raise ValueError(
                "Agent payload requires a non-empty 'task' string."
            )

        additional_context = context.payload.get("context")

        if additional_context is not None:
            if not isinstance(additional_context, str):
                raise TypeError(
                    "'context' must be a string when provided."
                )

        await context.report_progress(
            0.05,
            "Preparing model request.",
        )

        messages: list[Message] = [
            Message(
                role=MessageRole.SYSTEM,
                content=self.config.system_prompt,
            )
        ]

        if additional_context and additional_context.strip():
            messages.append(
                Message(
                    role=MessageRole.USER,
                    content=(
                        "Additional task context:\n\n"
                        f"{additional_context.strip()}"
                    ),
                )
            )

        messages.append(
            Message(
                role=MessageRole.USER,
                content=task.strip(),
            )
        )

        request = GenerationRequest(
            messages=tuple(messages),
            model=self.config.model,
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_output_tokens,
            tools=(),
            metadata={
                "agent_id": self.config.agent_id,
                "task_id": context.task_id,
            },
        )

        await context.report_progress(
            0.25,
            "Sending request to model provider.",
        )

        response = await self._gateway.generate(
            request,
            provider_name=self.config.provider_name,
        )

        await context.report_progress(
            0.85,
            "Processing model response.",
        )

        tool_calls = [
            {
                "call_id": call.call_id,
                "name": call.name,
                "arguments": dict(call.arguments),
            }
            for call in response.tool_calls
        ]

        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.total_tokens,
            "cached_input_tokens": (
                response.usage.cached_input_tokens
            ),
        }

        finish_reason = (
            response.finish_reason.value
            if isinstance(response.finish_reason, FinishReason)
            else str(response.finish_reason)
        )

        result = {
            "agent_id": self.config.agent_id,
            "task_id": context.task_id,
            "response": response.content,
            "model": response.model,
            "provider": response.provider,
            "response_id": response.response_id,
            "finish_reason": finish_reason,
            "usage": usage,
            "tool_calls": tool_calls,
        }

        await context.report_progress(
            1.0,
            "Model task completed.",
        )

        return result


__all__ = [
    "ModelAgentConfig",
    "ModelAgent",
]


"""Independent Agent Laboratory — Application.

Connects the model manager, agent runtime and model-backed agents
into one usable application lifecycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from agent_lab.agents.model_agent import ModelAgent, ModelAgentConfig
from agent_lab.models.manager import (
    ModelManager,
    ModelManagerConfig,
)
from agent_lab.runtime import (
    AgentRuntime,
    TaskResult,
)


@dataclass(frozen=True, slots=True)
class ApplicationConfig:
    """Configuration for the application runtime."""

    max_concurrent_agents: int = 4
    max_active_tasks: int = 16
    default_task_timeout: float = 1800.0
    agent: ModelAgentConfig | None = None
    models: ModelManagerConfig | None = None

    def __post_init__(self) -> None:
        if self.max_concurrent_agents < 1:
            raise ValueError(
                "max_concurrent_agents must be positive."
            )

        if self.max_active_tasks < 1:
            raise ValueError(
                "max_active_tasks must be positive."
            )

        if self.default_task_timeout <= 0:
            raise ValueError(
                "default_task_timeout must be positive."
            )


class AgentLabApplication:
    """Top-level owner of the agent laboratory components."""

    def __init__(
        self,
        runtime: AgentRuntime,
        models: ModelManager,
        agent: ModelAgent,
    ) -> None:
        self.runtime = runtime
        self.models = models
        self.agent = agent
        self._started = False
        self._closed = False

    @classmethod
    async def create(
        cls,
        config: ApplicationConfig | None = None,
    ) -> AgentLabApplication:
        """Construct and start a model-backed agent application."""

        selected = config or ApplicationConfig()

        agent_config = selected.agent or ModelAgentConfig(
            agent_id="primary-model-agent",
            name="Primary Model Agent",
            description=(
                "General-purpose model-backed task execution agent."
            ),
            system_prompt=(
                "You are an independent research and execution agent. "
                "Analyse assigned tasks carefully, reason through "
                "complex problems, distinguish verified facts from "
                "uncertainty, and return useful, structured results. "
                "Do not claim to have performed actions you have not "
                "actually performed."
            ),
        )

        models = ModelManager.from_environment(selected.models)

        runtime = AgentRuntime(
            max_concurrent_agents=selected.max_concurrent_agents,
            max_active_tasks=selected.max_active_tasks,
            default_task_timeout=selected.default_task_timeout,
        )

        agent = ModelAgent(
            gateway=models.gateway,
            config=agent_config,
        )

        application = cls(
            runtime=runtime,
            models=models,
            agent=agent,
        )

        try:
            await runtime.register_agent(agent)
            await runtime.start()
            application._started = True
        except Exception:
            await runtime.shutdown(graceful=False)
            await models.close()
            raise

        return application

    async def run_task(
        self,
        task: str,
        context: str | None = None,
        timeout_seconds: float | None = None,
    ) -> TaskResult:
        """Submit a task and wait for its completed result."""

        if self._closed:
            raise RuntimeError(
                "Cannot submit tasks to a closed application."
            )

        if not self._started:
            raise RuntimeError(
                "Application has not been started."
            )

        if not isinstance(task, str) or not task.strip():
            raise ValueError("Task must be a non-empty string.")

        payload: dict[str, Any] = {
            "task": task.strip(),
        }

        if context is not None:
            if not isinstance(context, str):
                raise TypeError("Context must be a string.")

            payload["context"] = context

        task_id = await self.runtime.submit(
            agent_id=self.agent.config.agent_id,
            payload=payload,
            timeout_seconds=timeout_seconds,
        )

        return await self.runtime.wait(task_id)

    async def submit_task(
        self,
        task: str,
        context: str | None = None,
        timeout_seconds: float | None = None,
    ) -> str:
        """Submit a task and return its identifier immediately."""

        if self._closed or not self._started:
            raise RuntimeError(
                "Application is not running."
            )

        if not isinstance(task, str) or not task.strip():
            raise ValueError("Task must be a non-empty string.")

        payload: dict[str, Any] = {
            "task": task.strip(),
        }

        if context is not None:
            if not isinstance(context, str):
                raise TypeError("Context must be a string.")

            payload["context"] = context

        return await self.runtime.submit(
            agent_id=self.agent.config.agent_id,
            payload=payload,
            timeout_seconds=timeout_seconds,
        )

    async def get_task(self, task_id: str) -> TaskResult:
        """Retrieve the current state of a submitted task."""

        return await self.runtime.get_task(task_id)

    async def close(
        self,
        graceful: bool = True,
        timeout: float = 30.0,
    ) -> None:
        """Shut down the runtime before closing model resources."""

        if self._closed:
            return

        try:
            await self.runtime.shutdown(
                graceful=graceful,
                timeout=timeout,
            )
        finally:
            await self.models.close()
            self._closed = True

    async def __aenter__(self) -> AgentLabApplication:
        if self._closed:
            raise RuntimeError(
                "Cannot enter a closed application."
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
    "ApplicationConfig",
    "AgentLabApplication",
]

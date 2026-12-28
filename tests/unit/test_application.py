
"""Tests for the Agent Laboratory application lifecycle."""

from __future__ import annotations

from typing import Any

import pytest

from agent_lab.application import (
    AgentLabApplication,
    ApplicationConfig,
)
from agent_lab.models.interfaces import (
    FinishReason,
    GenerationResponse,
    TokenUsage,
)


class FakeGateway:
    """Deterministic model gateway for application tests."""

    async def generate(
        self,
        request: Any,
        provider_name: str | None = None,
    ) -> GenerationResponse:
        return GenerationResponse(
            response_id="test-response-001",
            model=request.model or "test-model",
            provider=provider_name or "test-provider",
            content="Task completed successfully.",
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
            ),
        )


class FakeModelManager:
    """Model manager replacement that never contacts an API."""

    def __init__(self) -> None:
        self.gateway = FakeGateway()
        self.closed = False

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_manager(monkeypatch: pytest.MonkeyPatch) -> FakeModelManager:
    manager = FakeModelManager()

    def create_manager(
        config: Any = None,
    ) -> FakeModelManager:
        return manager

    monkeypatch.setattr(
        "agent_lab.application.ModelManager.from_environment",
        create_manager,
    )

    return manager


@pytest.mark.asyncio
async def test_application_starts_and_registers_agent(
    fake_manager: FakeModelManager,
) -> None:
    app = await AgentLabApplication.create()

    try:
        assert app.runtime.worker_count == 4
        assert app.agent.metadata.agent_id == "primary-model-agent"
        assert len(app.runtime.registered_agents) == 1
    finally:
        await app.close()

    assert fake_manager.closed is True


@pytest.mark.asyncio
async def test_application_runs_model_backed_task(
    fake_manager: FakeModelManager,
) -> None:
    app = await AgentLabApplication.create()

    try:
        result = await app.run_task(
            "Explain the purpose of an operating system."
        )

        assert result.status.value == "succeeded"
        assert result.result["response"] == (
            "Task completed successfully."
        )
        assert result.agent_id == "primary-model-agent"
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_application_passes_context_to_agent(
    fake_manager: FakeModelManager,
) -> None:
    app = await AgentLabApplication.create()

    try:
        result = await app.run_task(
            task="Explain recursion.",
            context="Use a beginner-friendly explanation.",
        )

        assert result.status.value == "succeeded"
        assert result.result["task"] == "Explain recursion."
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_application_rejects_empty_task(
    fake_manager: FakeModelManager,
) -> None:
    app = await AgentLabApplication.create()

    try:
        with pytest.raises(ValueError):
            await app.run_task("   ")
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_application_rejects_tasks_after_close(
    fake_manager: FakeModelManager,
) -> None:
    app = await AgentLabApplication.create()
    await app.close()

    with pytest.raises(RuntimeError):
        await app.run_task("This task must not run.")


def test_application_config_rejects_invalid_concurrency() -> None:
    with pytest.raises(ValueError):
        ApplicationConfig(max_concurrent_agents=0)


def test_application_config_rejects_invalid_task_capacity() -> None:
    with pytest.raises(ValueError):
        ApplicationConfig(max_active_tasks=0)


def test_application_config_rejects_invalid_timeout() -> None:
    with pytest.raises(ValueError):
        ApplicationConfig(default_task_timeout=0)


@pytest.mark.asyncio
async def test_submit_task_returns_task_identifier(
    fake_manager: FakeModelManager,
) -> None:
    app = await AgentLabApplication.create()

    try:
        task_id = await app.submit_task(
            "Describe a compiler."
        )

        assert isinstance(task_id, str)
        assert task_id

        result = await app.runtime.wait(task_id)

        assert result.status.value == "succeeded"
    finally:
        await app.close()

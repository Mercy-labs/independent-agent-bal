
"""
Independent Agent Laboratory — Runtime Engine.

Responsibilities:
- Agent registration and lifecycle management.
- Asynchronous task scheduling and execution.
- Bounded concurrent execution.
- Task timeouts and cancellation.
- Progress reporting.
- Execution result tracking.
- Graceful runtime shutdown.

This module provides the execution foundation. Model intelligence,
persistent storage and inter-agent communication are separate systems.
"""

from __future__ import annotations

import asyncio
import logging
import uuid

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol


logger = logging.getLogger("agent_lab.runtime")


def utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc)


class RuntimeState(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


class TaskStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AgentError(Exception):
    """Base exception for agent-related errors."""


class AgentNotFoundError(AgentError):
    """Raised when a requested agent is not registered."""


class DuplicateAgentError(AgentError):
    """Raised when an agent identifier is already registered."""


class RuntimeNotStartedError(RuntimeError):
    """Raised when an operation requires a running runtime."""


class RuntimeStoppingError(RuntimeError):
    """Raised when the runtime no longer accepts new work."""


class TaskNotFoundError(LookupError):
    """Raised when a task identifier does not exist."""


class AgentExecutionError(Exception):
    """Raised when an agent reports an unsuccessful execution."""


@dataclass(frozen=True, slots=True)
class AgentMetadata:
    """Descriptive information about a registered agent."""

    agent_id: str
    name: str
    description: str = ""
    capabilities: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AgentTask:
    """A task submitted for execution by a registered agent."""

    task_id: str
    agent_id: str
    payload: Mapping[str, Any]
    timeout_seconds: float
    created_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class TaskResult:
    """Public, immutable representation of a completed task."""

    task_id: str
    agent_id: str
    status: TaskStatus
    result: Any = None
    error: str | None = None
    created_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    progress: float = 0.0


@dataclass(slots=True)
class _TaskRecord:
    """Mutable internal task state."""

    task: AgentTask
    status: TaskStatus = TaskStatus.QUEUED
    result: Any = None
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    progress: float = 0.0
    completion: asyncio.Future[TaskResult] | None = None


ProgressCallback = Callable[[float, str], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class AgentContext:
    """
    Context supplied to an agent during task execution.

    Agents receive their task information and a controlled way
    to report progress to the runtime.
    """

    task_id: str
    agent_id: str
    payload: Mapping[str, Any]
    report_progress: ProgressCallback


class Agent(Protocol):
    """Interface implemented by executable agents."""

    @property
    def metadata(self) -> AgentMetadata:
        ...

    async def execute(self, context: AgentContext) -> Any:
        ...


@dataclass(slots=True)
class _RegisteredAgent:
    metadata: AgentMetadata
    implementation: Agent


class AgentRuntime:
    """
    Asynchronous execution engine for independent agents.

    This implementation provides in-process concurrency management.
    It does not claim operating-system process isolation or durable
    execution across machine restarts.
    """

    def __init__(
        self,
        max_concurrent_agents: int = 4,
        default_task_timeout: float = 1800.0,
        max_active_tasks: int = 16,
    ) -> None:
        if max_concurrent_agents < 1:
            raise ValueError("max_concurrent_agents must be at least 1.")

        if max_active_tasks < 1:
            raise ValueError("max_active_tasks must be at least 1.")

        if default_task_timeout <= 0:
            raise ValueError("default_task_timeout must be positive.")

        self.max_concurrent_agents = max_concurrent_agents
        self.default_task_timeout = default_task_timeout
        self.max_active_tasks = max_active_tasks

        self._state = RuntimeState.CREATED

        self._agents: dict[str, _RegisteredAgent] = {}
        self._tasks: dict[str, _TaskRecord] = {}

        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._workers: list[asyncio.Task[None]] = []

        self._executions: dict[str, asyncio.Task[Any]] = {}

        self._lock = asyncio.Lock()
        self._shutdown_lock = asyncio.Lock()

    @property
    def state(self) -> RuntimeState:
        return self._state

    @property
    def registered_agents(self) -> tuple[AgentMetadata, ...]:
        return tuple(
            registered.metadata
            for registered in self._agents.values()
        )

    @property
    def worker_count(self) -> int:
        return len(self._workers)

    async def register_agent(self, agent: Agent) -> AgentMetadata:
        """Register an agent implementation with the runtime."""

        if self._state in (
            RuntimeState.STOPPING,
            RuntimeState.STOPPED,
        ):
            raise RuntimeStoppingError(
                "Cannot register agents while the runtime is stopping or stopped."
            )

        metadata = agent.metadata

        if not metadata.agent_id.strip():
            raise ValueError("Agent identifier cannot be empty.")

        if not metadata.name.strip():
            raise ValueError("Agent name cannot be empty.")

        async with self._lock:
            if metadata.agent_id in self._agents:
                raise DuplicateAgentError(
                    f"Agent already registered: {metadata.agent_id}"
                )

            self._agents[metadata.agent_id] = _RegisteredAgent(
                metadata=metadata,
                implementation=agent,
            )

        logger.info(
            "Agent registered: %s",
            metadata.agent_id,
        )

        return metadata

    async def unregister_agent(self, agent_id: str) -> None:
        """Remove an agent that has no queued or running tasks."""

        async with self._lock:
            if agent_id not in self._agents:
                raise AgentNotFoundError(agent_id)

            busy = any(
                record.task.agent_id == agent_id
                and record.status in (
                    TaskStatus.QUEUED,
                    TaskStatus.RUNNING,
                )
                for record in self._tasks.values()
            )

            if busy:
                raise AgentError(
                    "Cannot unregister an agent with unfinished tasks."
                )

            del self._agents[agent_id]

        logger.info("Agent unregistered: %s", agent_id)

    async def start(self) -> None:
        """Start the runtime and its execution workers."""

        async with self._lock:
            if self._state == RuntimeState.RUNNING:
                return

            if self._state != RuntimeState.CREATED:
                raise RuntimeError(
                    f"Cannot start runtime in state {self._state.value}."
                )

            self._state = RuntimeState.RUNNING

            self._workers = [
                asyncio.create_task(
                    self._worker_loop(index),
                    name=f"agent-runtime-worker-{index}",
                )
                for index in range(self.max_concurrent_agents)
            ]

        logger.info(
            "Runtime started with %s workers.",
            self.max_concurrent_agents,
        )

    async def submit(
        self,
        agent_id: str,
        payload: Mapping[str, Any],
        timeout_seconds: float | None = None,
    ) -> str:
        """
        Submit work to an agent.

        Returns a unique task identifier immediately.
        """

        if self._state != RuntimeState.RUNNING:
            raise RuntimeNotStartedError(
                "Start the runtime before submitting tasks."
            )

        if agent_id not in self._agents:
            raise AgentNotFoundError(agent_id)

        timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else self.default_task_timeout
        )

        if timeout <= 0:
            raise ValueError("Task timeout must be positive.")

        async with self._lock:
            if self._state != RuntimeState.RUNNING:
                raise RuntimeStoppingError(
                    "Runtime is not accepting new tasks."
                )

            unfinished = sum(
                record.status in (
                    TaskStatus.QUEUED,
                    TaskStatus.RUNNING,
                )
                for record in self._tasks.values()
            )

            if unfinished >= self.max_active_tasks:
                raise RuntimeError(
                    "Maximum active task capacity has been reached."
                )

            task_id = str(uuid.uuid4())

            task = AgentTask(
                task_id=task_id,
                agent_id=agent_id,
                payload=dict(payload),
                timeout_seconds=timeout,
            )

            completion = asyncio.get_running_loop().create_future()

            self._tasks[task_id] = _TaskRecord(
                task=task,
                completion=completion,
            )

            await self._queue.put(task_id)

        logger.info(
            "Task submitted: %s to agent %s",
            task_id,
            agent_id,
        )

        return task_id

    async def wait(
        self,
        task_id: str,
        timeout: float | None = None,
    ) -> TaskResult:
        """Wait for a task to reach a terminal state."""

        record = self._tasks.get(task_id)

        if record is None:
            raise TaskNotFoundError(task_id)

        assert record.completion is not None

        if timeout is None:
            return await asyncio.shield(record.completion)

        if timeout <= 0:
            raise ValueError("Wait timeout must be positive.")

        return await asyncio.wait_for(
            asyncio.shield(record.completion),
            timeout=timeout,
        )

    async def get_task(self, task_id: str) -> TaskResult:
        """Retrieve the latest task state without waiting."""

        async with self._lock:
            record = self._tasks.get(task_id)

            if record is None:
                raise TaskNotFoundError(task_id)

            return self._snapshot(record)

    async def list_tasks(
        self,
        status: TaskStatus | None = None,
        agent_id: str | None = None,
    ) -> tuple[TaskResult, ...]:
        """List tasks with optional status and agent filters."""

        async with self._lock:
            records = [
                self._snapshot(record)
                for record in self._tasks.values()
                if (
                    status is None
                    or record.status == status
                )
                and (
                    agent_id is None
                    or record.task.agent_id == agent_id
                )
            ]

        return tuple(records)

    async def cancel(self, task_id: str) -> bool:
        """
        Request cancellation of a task.

        Returns False if the task has already completed.
        """

        async with self._lock:
            record = self._tasks.get(task_id)

            if record is None:
                raise TaskNotFoundError(task_id)

            if record.status in (
                TaskStatus.SUCCEEDED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            ):
                return False

            if record.status == TaskStatus.QUEUED:
                record.status = TaskStatus.CANCELLED
                record.error = "Task cancelled before execution."
                record.completed_at = utc_now()

                self._resolve(record)
                return True

            execution = self._executions.get(task_id)

            if execution is not None:
                execution.cancel()
                return True

            return False

    async def _worker_loop(self, worker_id: int) -> None:
        """Continuously retrieve and execute queued tasks."""

        logger.debug("Worker %s started.", worker_id)

        while True:
            task_id = await self._queue.get()

            try:
                record = self._tasks.get(task_id)

                if record is None:
                    continue

                if record.status != TaskStatus.QUEUED:
                    continue

                registered = self._agents.get(record.task.agent_id)

                if registered is None:
                    await self._finish(
                        record,
                        TaskStatus.FAILED,
                        error="Agent was unregistered before execution.",
                    )
                    continue

                await self._execute_task(record, registered)

            except asyncio.CancelledError:
                logger.debug("Worker %s stopped.", worker_id)
                raise

            except Exception:
                logger.exception(
                    "Unexpected worker error for task %s.",
                    task_id,
                )

                record = self._tasks.get(task_id)

                if record is not None:
                    await self._finish(
                        record,
                        TaskStatus.FAILED,
                        error="Unexpected runtime worker failure.",
                    )

            finally:
                self._queue.task_done()

    async def _execute_task(
        self,
        record: _TaskRecord,
        registered: _RegisteredAgent,
    ) -> None:
        """Execute a single task with timeout and cancellation support."""

        task = record.task

        async with self._lock:
            if record.status != TaskStatus.QUEUED:
                return

            record.status = TaskStatus.RUNNING
            record.started_at = utc_now()

        async def report_progress(
            progress: float,
            message: str = "",
        ) -> None:
            if not 0.0 <= progress <= 1.0:
                raise ValueError(
                    "Progress must be between 0.0 and 1.0."
                )

            async with self._lock:
                if record.status != TaskStatus.RUNNING:
                    return

                record.progress = progress

            logger.debug(
                "Task %s progress %.1f%%: %s",
                task.task_id,
                progress * 100,
                message,
            )

        context = AgentContext(
            task_id=task.task_id,
            agent_id=task.agent_id,
            payload=task.payload,
            report_progress=report_progress,
        )

        execution = asyncio.create_task(
            registered.implementation.execute(context),
            name=f"agent-execution-{task.task_id}",
        )

        self._executions[task.task_id] = execution

        try:
            result = await asyncio.wait_for(
                execution,
                timeout=task.timeout_seconds,
            )

            await self._finish(
                record,
                TaskStatus.SUCCEEDED,
                result=result,
            )

        except asyncio.TimeoutError:
            await self._finish(
                record,
                TaskStatus.FAILED,
                error=(
                    f"Task exceeded its timeout of "
                    f"{task.timeout_seconds} seconds."
                ),
            )

        except asyncio.CancelledError:
            await self._finish(
                record,
                TaskStatus.CANCELLED,
                error="Task execution was cancelled.",
            )

        except Exception as exc:
            logger.exception(
                "Agent execution failed: %s",
                task.task_id,
            )

            await self._finish(
                record,
                TaskStatus.FAILED,
                error=f"{type(exc).__name__}: {exc}",
            )

        finally:
            self._executions.pop(task.task_id, None)

    async def _finish(
        self,
        record: _TaskRecord,
        status: TaskStatus,
        result: Any = None,
        error: str | None = None,
    ) -> None:
        """Atomically transition a task to a terminal state."""

        async with self._lock:
            if record.status in (
                TaskStatus.SUCCEEDED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            ):
                return

            record.status = status
            record.result = result
            record.error = error
            record.completed_at = utc_now()

            self._resolve(record)

        logger.info(
            "Task %s completed with status %s.",
            record.task.task_id,
            status.value,
        )

    def _snapshot(self, record: _TaskRecord) -> TaskResult:
        """Create an immutable public task representation."""

        return TaskResult(
            task_id=record.task.task_id,
            agent_id=record.task.agent_id,
            status=record.status,
            result=record.result,
            error=record.error,
            created_at=record.task.created_at,
            started_at=record.started_at,
            completed_at=record.completed_at,
            progress=record.progress,
        )

    def _resolve(self, record: _TaskRecord) -> None:
        """Resolve the task completion future exactly once."""

        if (
            record.completion is not None
            and not record.completion.done()
        ):
            record.completion.set_result(self._snapshot(record))

    async def shutdown(
        self,
        graceful: bool = True,
        timeout: float = 30.0,
    ) -> None:
        """
        Stop accepting work and shut down the execution workers.

        Graceful shutdown allows queued work to finish within the
        supplied timeout. Remaining work is cancelled afterwards.
        """

        if timeout <= 0:
            raise ValueError("Shutdown timeout must be positive.")

        async with self._shutdown_lock:
            if self._state == RuntimeState.STOPPED:
                return

            if self._state == RuntimeState.CREATED:
                self._state = RuntimeState.STOPPED
                return

            self._state = RuntimeState.STOPPING

            if graceful:
                try:
                    await asyncio.wait_for(
                        self._queue.join(),
                        timeout=timeout,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "Graceful shutdown timed out; "
                        "remaining workers will be cancelled."
                    )

            for worker in self._workers:
                if not worker.done():
                    worker.cancel()

            if self._workers:
                await asyncio.gather(
                    *self._workers,
                    return_exceptions=True,
                )

            self._workers.clear()

            for execution in tuple(self._executions.values()):
                if not execution.done():
                    execution.cancel()

            if self._executions:
                await asyncio.gather(
                    *self._executions.values(),
                    return_exceptions=True,
                )

            async with self._lock:
                for record in self._tasks.values():
                    if record.status in (
                        TaskStatus.QUEUED,
                        TaskStatus.RUNNING,
                    ):
                        record.status = TaskStatus.CANCELLED
                        record.error = "Runtime shut down."
                        record.completed_at = utc_now()
                        self._resolve(record)

                self._state = RuntimeState.STOPPED

            logger.info("Agent runtime stopped.")

    async def __aenter__(self) -> AgentRuntime:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
    ) -> None:
        await self.shutdown(graceful=True)

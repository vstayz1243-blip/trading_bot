import asyncio
import json
import logging
import os
import time
from types import SimpleNamespace

import httpx
import pytest

from computing.cpu_worker import CPUWorker
from computing.exceptions import (
    ComputingShutdownError,
    TaskNotFoundError,
    TaskTimeoutError,
    WorkerCrashedError,
)
from computing.llm_worker import LLMWorker
from computing.models import Task, TaskPriority, TaskStatus, TaskType
from computing.orchestrator import ComputingOrchestrator
from computing.resource_manager import ResourceManager
from config.computing import ComputingSettings


def multiply(value, factor):
    return value * factor


def fail_with_error(payload):
    raise ValueError("intentional worker failure")


def sleep_for(seconds):
    time.sleep(seconds)
    return seconds


def crash_worker(payload):
    os._exit(1)


class FakeLLM:
    def __init__(self, response='{"action":"HOLD"}'):
        self.response = response
        self.calls = 0

    async def generate(self, prompt):
        self.calls += 1
        return self.response


class AlwaysAvailable:
    def can_start(self, *args):
        return True


class NeverAvailable:
    def can_start(self, *args):
        return False


def wait_for_status(orchestrator, task_id, status, timeout=3):
    async def _wait():
        async with asyncio.timeout(timeout):
            while orchestrator.get_task_status(task_id) is not status:
                await asyncio.sleep(0.01)
    asyncio.run(_wait())


def test_task_model_has_required_fields_and_serializes():
    task = Task(
        task_type=TaskType.BACKTEST,
        priority=TaskPriority.HIGH,
        metadata={"source": "unit-test"},
    )

    data = task.to_dict()

    assert data["task_id"] == str(task.task_id)
    assert data["task_type"] == "BACKTEST"
    assert data["priority"] == 8
    assert data["status"] == "PENDING"
    assert data["created_at"]
    assert data["started_at"] is None
    assert data["completed_at"] is None
    assert data["result"] is None
    assert data["error"] is None
    assert data["metadata"] == {"source": "unit-test"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_cpu_workers": 0},
        {"max_llm_parallel": 0},
        {"max_total_tasks": 0},
        {"max_memory_usage_percent": 101},
        {"max_cpu_usage_percent": 0},
        {"max_cpu_workers": 5, "max_total_tasks": 4},
    ],
)
def test_computing_settings_reject_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        ComputingSettings(**kwargs)


def test_resource_manager_enforces_memory_and_worker_limits(monkeypatch):
    settings = ComputingSettings(
        max_cpu_workers=1,
        max_llm_parallel=1,
        max_total_tasks=2,
    )
    manager = ResourceManager(settings)

    monkeypatch.setattr(
        "computing.resource_manager.psutil.virtual_memory",
        lambda: SimpleNamespace(
            percent=50.0,
            available=8_000_000_000,
            total=16_000_000_000,
        ),
    )
    monkeypatch.setattr(
        "computing.resource_manager.psutil.cpu_percent",
        lambda interval=None: 20.0,
    )
    monkeypatch.setattr(
        "computing.resource_manager.psutil.cpu_count",
        lambda logical=True: 8,
    )

    assert manager.can_start(TaskType.BACKTEST, 0, 0, 0)
    assert not manager.can_start(TaskType.BACKTEST, 1, 0, 1)
    assert manager.can_start(TaskType.AI_ANALYSIS, 0, 0, 0)
    assert not manager.can_start(TaskType.AI_ANALYSIS, 0, 1, 1)
    assert not manager.can_start(TaskType.AI_ANALYSIS, 0, 0, 2)

    monkeypatch.setattr(
        "computing.resource_manager.psutil.virtual_memory",
        lambda: SimpleNamespace(
            percent=85.0,
            available=2_400_000_000,
            total=16_000_000_000,
        ),
    )
    assert not manager.can_start(TaskType.AI_ANALYSIS, 0, 0, 0)


def test_cpu_worker_executes_in_process_pool():
    async def _run():
        worker = CPUWorker(
            ComputingSettings(max_cpu_workers=1, max_llm_parallel=1)
        )
        try:
            return await worker.run(multiply, (6, 7))
        finally:
            await worker.shutdown()

    assert asyncio.run(_run()) == 42


def test_llm_worker_returns_structured_json():
    async def _run():
        client = FakeLLM()
        worker = LLMWorker(
            client,
            ComputingSettings(max_cpu_workers=1, max_llm_parallel=2),
        )
        result = await worker.run({"prompt": "Analyse this portfolio"})
        return client, result

    client, result = asyncio.run(_run())
    assert client.calls == 1
    assert result["raw_response"] == '{"action":"HOLD"}'
    assert result["structured"] == {"action": "HOLD"}


def test_llm_worker_retries_transient_transport_failure():
    class FlakyLLM:
        def __init__(self):
            self.calls = 0

        async def generate(self, prompt):
            self.calls += 1
            if self.calls == 1:
                raise httpx.ConnectError("temporary connection failure")
            return '{"ok":true}'

    async def _run():
        client = FlakyLLM()
        worker = LLMWorker(
            client,
            ComputingSettings(
                max_cpu_workers=1,
                max_llm_parallel=1,
                llm_retries=1,
            ),
        )
        return client, await worker.run("prompt")

    client, result = asyncio.run(_run())
    assert client.calls == 2
    assert result["structured"] == {"ok": True}


def test_orchestrator_executes_registered_cpu_task_and_tracks_status():
    async def _run():
        settings = ComputingSettings(
            max_cpu_workers=1,
            max_llm_parallel=1,
            max_total_tasks=2,
            resource_check_interval=0.01,
        )
        orchestrator = ComputingOrchestrator(
            settings=settings,
            resource_manager=AlwaysAvailable(),
        )
        orchestrator.register_cpu_handler(TaskType.TECHNICAL_ANALYSIS, multiply)
        try:
            task = await orchestrator.submit_task(
                TaskType.TECHNICAL_ANALYSIS,
                payload=(7, 6),
                priority=TaskPriority.HIGH,
                metadata={"ticker": "AAPL_US_EQ"},
            )
            async with asyncio.timeout(3):
                while orchestrator.get_task_status(task.task_id) not in {
                    TaskStatus.COMPLETED,
                    TaskStatus.FAILED,
                }:
                    await asyncio.sleep(0.01)

            assert task.status is TaskStatus.COMPLETED
            assert task.result == 42
            assert task.started_at is not None
            assert task.completed_at is not None
            assert task.metadata["ticker"] == "AAPL_US_EQ"
        finally:
            await orchestrator.shutdown()

    asyncio.run(_run())


def test_orchestrator_marks_worker_errors_as_failed():
    async def _run():
        settings = ComputingSettings(
            max_cpu_workers=1,
            max_llm_parallel=1,
            max_total_tasks=2,
            resource_check_interval=0.01,
        )
        orchestrator = ComputingOrchestrator(
            settings=settings,
            resource_manager=AlwaysAvailable(),
        )
        orchestrator.register_cpu_handler(
            TaskType.TECHNICAL_ANALYSIS,
            fail_with_error,
        )
        try:
            task = await orchestrator.submit_task(
                TaskType.TECHNICAL_ANALYSIS,
                payload={"payload": "test"},
            )
            async with asyncio.timeout(3):
                while task.status not in {TaskStatus.FAILED, TaskStatus.COMPLETED}:
                    await asyncio.sleep(0.01)
            assert task.status is TaskStatus.FAILED
            assert "intentional worker failure" in task.error
        finally:
            await orchestrator.shutdown()

    asyncio.run(_run())


def test_pending_task_can_be_cancelled_and_unknown_task_raises():
    async def _run():
        settings = ComputingSettings(
            max_cpu_workers=1,
            max_llm_parallel=1,
            max_total_tasks=1,
            resource_check_interval=0.01,
        )
        orchestrator = ComputingOrchestrator(
            settings=settings,
            resource_manager=NeverAvailable(),
        )
        try:
            task = await orchestrator.submit_task(TaskType.BACKTEST)
            await asyncio.sleep(0.03)
            assert await orchestrator.cancel_task(task.task_id)
            assert task.status is TaskStatus.CANCELLED
            assert task.completed_at is not None
            with pytest.raises(TaskNotFoundError):
                orchestrator.get_task("00000000-0000-0000-0000-000000000000")
        finally:
            await orchestrator.shutdown()

    asyncio.run(_run())


def test_orchestrator_rejects_submissions_after_shutdown():
    async def _run():
        orchestrator = ComputingOrchestrator(
            settings=ComputingSettings(max_cpu_workers=1, max_llm_parallel=1)
        )
        await orchestrator.shutdown()
        with pytest.raises(ComputingShutdownError):
            await orchestrator.submit_task(TaskType.BACKTEST)

    asyncio.run(_run())


class OneCPUSlot:
    """Admits a CPU task only while fewer than ``slots`` CPU tasks are active."""

    def __init__(self, slots=1):
        self.slots = slots

    def can_start(self, task_type, active_cpu, *args):
        return active_cpu < self.slots

    def estimate_task_memory_mb(self, task_type, metadata=None):
        return 1


def make_orchestrator(resource_manager=None, **overrides):
    options = {
        "max_cpu_workers": 1,
        "max_llm_parallel": 1,
        "max_total_tasks": 2,
        "resource_check_interval": 0.01,
    }
    options.update(overrides)
    settings = ComputingSettings(**options)
    return ComputingOrchestrator(
        settings=settings,
        resource_manager=resource_manager or OneCPUSlot(),
    )


async def wait_until(task, statuses, timeout=5):
    async with asyncio.timeout(timeout):
        while task.status not in statuses:
            await asyncio.sleep(0.01)


FINISHED = {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True, "5"])
def test_task_rejects_invalid_timeout_seconds(timeout):
    with pytest.raises(ValueError):
        Task(task_type=TaskType.BACKTEST, metadata={"timeout_seconds": timeout})


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), True])
def test_computing_settings_reject_invalid_cpu_task_timeout(timeout):
    with pytest.raises(ValueError):
        ComputingSettings(cpu_task_timeout=timeout)


def test_computing_settings_cpu_task_timeout_defaults_to_none():
    assert ComputingSettings().cpu_task_timeout is None


def test_register_cpu_handler_rejects_unpickleable_handler():
    orchestrator = make_orchestrator()
    try:
        with pytest.raises(TypeError, match="pickleable"):
            orchestrator.register_cpu_handler(
                TaskType.TECHNICAL_ANALYSIS,
                lambda payload: payload,
            )
    finally:
        asyncio.run(orchestrator.shutdown())


def test_cancelling_running_task_frees_slot_for_next_task():
    async def _run():
        orchestrator = make_orchestrator()
        orchestrator.register_cpu_handler(TaskType.TECHNICAL_ANALYSIS, sleep_for)
        try:
            running = await orchestrator.submit_task(
                TaskType.TECHNICAL_ANALYSIS, payload=0.3
            )
            await wait_until(running, {TaskStatus.RUNNING})
            follow_up = await orchestrator.submit_task(
                TaskType.TECHNICAL_ANALYSIS, payload=(0,)
            )

            assert await orchestrator.cancel_task(running.task_id)
            await wait_until(running, FINISHED)
            assert running.status is TaskStatus.CANCELLED
            assert running.completed_at is not None

            await wait_until(follow_up, FINISHED)
            assert follow_up.status is TaskStatus.COMPLETED
            assert orchestrator.get_active_tasks() == []
        finally:
            await orchestrator.shutdown()

    asyncio.run(_run())


def test_shutdown_while_task_runs_cancels_it_and_closes_worker():
    async def _run():
        orchestrator = make_orchestrator()
        orchestrator.register_cpu_handler(TaskType.TECHNICAL_ANALYSIS, sleep_for)
        task = await orchestrator.submit_task(
            TaskType.TECHNICAL_ANALYSIS, payload=0.3
        )
        await wait_until(task, {TaskStatus.RUNNING})

        async with asyncio.timeout(5):
            await orchestrator.shutdown()

        assert task.status is TaskStatus.CANCELLED
        assert orchestrator.get_active_tasks() == []
        with pytest.raises(RuntimeError, match="shut down"):
            await orchestrator.worker_manager.cpu_worker.run(sleep_for, 0)

    asyncio.run(_run())


def test_worker_crash_fails_task_and_pool_recovers():
    async def _run():
        orchestrator = make_orchestrator()
        orchestrator.register_cpu_handler(TaskType.TECHNICAL_ANALYSIS, crash_worker)
        orchestrator.register_cpu_handler(TaskType.PORTFOLIO_ANALYSIS, multiply)
        try:
            crashed = await orchestrator.submit_task(TaskType.TECHNICAL_ANALYSIS)
            await wait_until(crashed, FINISHED)
            assert crashed.status is TaskStatus.FAILED
            assert crashed.error.startswith("WorkerCrashedError")

            recovered = await orchestrator.submit_task(
                TaskType.PORTFOLIO_ANALYSIS, payload=(6, 7)
            )
            await wait_until(recovered, FINISHED)
            assert recovered.status is TaskStatus.COMPLETED
            assert recovered.result == 42
        finally:
            await orchestrator.shutdown()

    asyncio.run(_run())


def test_cpu_worker_raises_worker_crashed_error_directly():
    async def _run():
        worker = CPUWorker(ComputingSettings(max_cpu_workers=1))
        try:
            with pytest.raises(WorkerCrashedError):
                await worker.run(crash_worker, None)
            assert await worker.run(multiply, (2, 3)) == 6
        finally:
            await worker.shutdown()

    asyncio.run(_run())


def test_task_timeout_fails_task_and_pool_stays_usable():
    async def _run():
        orchestrator = make_orchestrator()
        orchestrator.register_cpu_handler(TaskType.TECHNICAL_ANALYSIS, sleep_for)
        orchestrator.register_cpu_handler(TaskType.PORTFOLIO_ANALYSIS, multiply)
        try:
            started = time.monotonic()
            slow = await orchestrator.submit_task(
                TaskType.TECHNICAL_ANALYSIS,
                payload=30,
                metadata={"timeout_seconds": 0.5},
            )
            await wait_until(slow, FINISHED)
            assert slow.status is TaskStatus.FAILED
            assert slow.error.startswith("TaskTimeoutError")
            assert time.monotonic() - started < 5

            after = await orchestrator.submit_task(
                TaskType.PORTFOLIO_ANALYSIS, payload=(6, 7)
            )
            await wait_until(after, FINISHED)
            assert after.status is TaskStatus.COMPLETED
            assert after.result == 42
        finally:
            await orchestrator.shutdown()

    asyncio.run(_run())


def test_settings_cpu_task_timeout_applies_without_task_metadata():
    async def _run():
        worker = CPUWorker(
            ComputingSettings(max_cpu_workers=1, cpu_task_timeout=0.5)
        )
        try:
            with pytest.raises(TaskTimeoutError):
                await worker.run(sleep_for, 30)
            assert await worker.run(multiply, (3, 3)) == 9
        finally:
            await worker.shutdown()

    asyncio.run(_run())


def test_timeout_fails_other_task_running_in_same_pool_as_worker_crash():
    async def _run():
        orchestrator = make_orchestrator(
            resource_manager=OneCPUSlot(slots=2),
            max_cpu_workers=2,
        )
        orchestrator.register_cpu_handler(TaskType.TECHNICAL_ANALYSIS, sleep_for)
        try:
            slow = await orchestrator.submit_task(
                TaskType.TECHNICAL_ANALYSIS,
                payload=30,
                metadata={"timeout_seconds": 0.5},
            )
            neighbour = await orchestrator.submit_task(
                TaskType.TECHNICAL_ANALYSIS, payload=30
            )
            await wait_until(slow, FINISHED)
            await wait_until(neighbour, FINISHED)
            assert slow.error.startswith("TaskTimeoutError")
            assert neighbour.status is TaskStatus.FAILED
            assert neighbour.error.startswith("WorkerCrashedError")

            after = await orchestrator.submit_task(
                TaskType.TECHNICAL_ANALYSIS, payload=0
            )
            await wait_until(after, FINISHED)
            assert after.status is TaskStatus.COMPLETED
        finally:
            await orchestrator.shutdown()

    asyncio.run(_run())


class FlakyMemoryEstimate(OneCPUSlot):
    """Resource manager whose memory estimate fails for the first calls."""

    def __init__(self, failures):
        super().__init__(slots=2)
        self.failures = failures

    def estimate_task_memory_mb(self, task_type, metadata=None):
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("estimate unavailable")
        return 1


def test_dispatcher_survives_failing_memory_estimate_and_logs_it(caplog):
    async def _run():
        orchestrator = make_orchestrator(
            resource_manager=FlakyMemoryEstimate(failures=3),
            max_cpu_workers=2,
        )
        orchestrator.register_cpu_handler(TaskType.TECHNICAL_ANALYSIS, sleep_for)
        try:
            # The estimate is only consulted for active tasks, so a running
            # task is needed to reach the failing code path.
            first = await orchestrator.submit_task(
                TaskType.TECHNICAL_ANALYSIS, payload=0.3
            )
            await wait_until(first, {TaskStatus.RUNNING})
            second = await orchestrator.submit_task(
                TaskType.TECHNICAL_ANALYSIS, payload=0
            )
            await wait_until(second, FINISHED)
            await wait_until(first, FINISHED)

            assert second.status is TaskStatus.COMPLETED
            assert first.status is TaskStatus.COMPLETED
            assert orchestrator.scheduler._dispatcher is not None
            assert not orchestrator.scheduler._dispatcher.done()
        finally:
            await orchestrator.shutdown()

    with caplog.at_level(logging.ERROR, logger="computing.task_scheduler"):
        asyncio.run(_run())

    assert any(
        "Resource check failed" in record.getMessage()
        and record.exc_info is not None
        and "estimate unavailable" in str(record.exc_info[1])
        for record in caplog.records
    )


def test_unexpected_dispatcher_exit_is_logged_and_restarted(caplog, monkeypatch):
    async def _run():
        orchestrator = make_orchestrator()
        orchestrator.register_cpu_handler(TaskType.PORTFOLIO_ANALYSIS, multiply)
        scheduler = orchestrator.scheduler
        original_loop = scheduler._dispatch_loop

        async def broken_loop():
            raise RuntimeError("dispatcher bug")

        try:
            monkeypatch.setattr(scheduler, "_dispatch_loop", broken_loop)
            lost = await orchestrator.submit_task(
                TaskType.PORTFOLIO_ANALYSIS, payload=(1, 1)
            )
            async with asyncio.timeout(2):
                while not scheduler._dispatcher.done():
                    await asyncio.sleep(0.01)
            assert lost.status is TaskStatus.QUEUED

            monkeypatch.setattr(scheduler, "_dispatch_loop", original_loop)
            task = await orchestrator.submit_task(
                TaskType.PORTFOLIO_ANALYSIS, payload=(6, 7)
            )
            await wait_until(task, FINISHED)
            assert task.status is TaskStatus.COMPLETED
            await wait_until(lost, FINISHED)
            assert lost.status is TaskStatus.COMPLETED
        finally:
            await orchestrator.shutdown()

    with caplog.at_level(logging.ERROR, logger="computing.task_scheduler"):
        asyncio.run(_run())

    assert any(
        "Task dispatcher stopped unexpectedly" in record.getMessage()
        for record in caplog.records
    )

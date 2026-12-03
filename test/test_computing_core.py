import asyncio
from datetime import datetime

import pytest

from computing import (
    CPUWorker,
    ResourceManager,
    Task,
    TaskPriority,
    TaskRegistry,
    TaskResult,
    TaskScheduler,
    TaskStatus,
)


# Module-level functions are required for ProcessPool pickling.

def calculate_square(value: int) -> int:
    return value * value


def raise_test_error() -> None:
    raise ValueError("Expected test error")


class FakeWorker:
    """Deterministic worker for scheduler unit tests."""

    def __init__(self):
        self.execution_order = []
        self.closed = False

    async def execute(self, task, function, *args, **kwargs):
        self.execution_order.append(task.name)

        value = function(*args, **kwargs)

        return TaskResult(
            task_id=task.task_id,
            status=TaskStatus.COMPLETED,
            value=value,
        )

    async def shutdown_async(self, wait=True, cancel_futures=True):
        self.closed = True


def test_task_rejects_empty_name():
    with pytest.raises(ValueError):
        Task(name="", task_type="calculation", payload={})


def test_task_rejects_naive_datetime():
    with pytest.raises(ValueError):
        Task(
            name="Invalid task",
            task_type="calculation",
            payload={},
            created_at=datetime.now(),
        )


def test_registry_tracks_task_lifecycle():
    registry = TaskRegistry()

    task = Task(
        name="Registry test",
        task_type="test",
        payload={},
    )

    registry.register(task)

    assert registry.get_status(task.task_id) == TaskStatus.PENDING

    registry.update_status(task.task_id, TaskStatus.RUNNING)

    assert registry.get_status(task.task_id) == TaskStatus.RUNNING

    result = TaskResult(
        task_id=task.task_id,
        status=TaskStatus.COMPLETED,
        value=42,
    )

    registry.set_result(result)

    assert registry.get_result(task.task_id).value == 42
    assert registry.get_status(task.task_id) == TaskStatus.COMPLETED
    assert registry.summary()["completed"] == 1


def test_registry_rejects_duplicate_task():
    registry = TaskRegistry()

    task = Task(
        name="Duplicate test",
        task_type="test",
        payload={},
    )

    registry.register(task)

    with pytest.raises(ValueError):
        registry.register(task)


def test_resource_manager_reserves_and_releases_memory(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "computing.resource_manager.psutil.virtual_memory",
        lambda: SimpleNamespace(
            total=16 * 1024**3,
            available=8 * 1024**3,
        ),
    )

    manager = ResourceManager(
        max_memory_percent=80,
        reserved_memory_mb=512,
    )

    assert manager.can_reserve_memory(1024)
    assert manager.reserve_memory("task-1", 1024)
    assert manager.reserved_memory_total_mb == 1024

    assert not manager.reserve_memory("task-2", 9000)

    assert manager.release_memory("task-1")
    assert manager.reserved_memory_total_mb == 0
    assert not manager.release_memory("task-1")


def test_cpu_worker_executes_process_pool():
    async def run():
        worker = CPUWorker(max_workers=1)

        task = Task(
            name="Process calculation",
            task_type="calculation",
            payload={"value": 12},
        )

        try:
            result = await worker.execute(
                task,
                calculate_square,
                12,
            )

            assert result.status == TaskStatus.COMPLETED
            assert result.value == 144
            assert result.duration_seconds is not None

        finally:
            await worker.shutdown_async()

    asyncio.run(run())


def test_cpu_worker_captures_process_exception():
    async def run():
        worker = CPUWorker(max_workers=1)

        task = Task(
            name="Failing calculation",
            task_type="calculation",
            payload={},
        )

        try:
            result = await worker.execute(
                task,
                raise_test_error,
            )

            assert result.status == TaskStatus.FAILED
            assert "ValueError" in result.error
            assert "Expected test error" in result.error

        finally:
            await worker.shutdown_async()

    asyncio.run(run())


def test_scheduler_executes_tasks_by_priority():
    async def run():
        worker = FakeWorker()
        scheduler = TaskScheduler(
            worker=worker,
            max_concurrent_tasks=1,
        )

        tasks = [
            Task(
                name="Low",
                task_type="test",
                payload={},
                priority=TaskPriority.LOW,
            ),
            Task(
                name="Normal",
                task_type="test",
                payload={},
                priority=TaskPriority.NORMAL,
            ),
            Task(
                name="Critical",
                task_type="test",
                payload={},
                priority=TaskPriority.CRITICAL,
            ),
        ]

        try:
            task_ids = []

            for task in tasks:
                task_id = await scheduler.submit(
                    task,
                    calculate_square,
                    2,
                )
                task_ids.append(task_id)

            await scheduler.start()
            await asyncio.wait_for(scheduler._queue.join(), timeout=10)

            assert worker.execution_order == [
                "Critical",
                "Normal",
                "Low",
            ]

            for task_id in task_ids:
                assert scheduler.get_status(task_id) == TaskStatus.COMPLETED

        finally:
            await scheduler.shutdown(wait=True)

        assert worker.closed

    asyncio.run(run())


def test_scheduler_registers_failed_tasks():
    async def run():
        worker = FakeWorker()
        scheduler = TaskScheduler(
            worker=worker,
            max_concurrent_tasks=1,
        )

        task = Task(
            name="Failing scheduler task",
            task_type="test",
            payload={},
        )

        try:
            task_id = await scheduler.submit(
                task,
                raise_test_error,
            )

            await scheduler.start()
            await asyncio.wait_for(scheduler._queue.join(), timeout=10)

            result = scheduler.get_result(task_id)

            assert result is not None
            assert result.status == TaskStatus.FAILED
            assert "Expected test error" in result.error

        finally:
            await scheduler.shutdown(wait=True)

    asyncio.run(run())


def test_scheduler_releases_memory_after_failed_task():
    class TrackingResourceManager(ResourceManager):
        def __init__(self):
            super().__init__()
            self.released = []

        def reserve_memory(self, task_id, memory_mb):
            return True

        def release_memory(self, task_id):
            self.released.append(task_id)
            return True

    async def run():
        worker = FakeWorker()
        resources = TrackingResourceManager()

        scheduler = TaskScheduler(
            worker=worker,
            resource_manager=resources,
            max_concurrent_tasks=1,
        )

        task = Task(
            name="Memory failure test",
            task_type="test",
            payload={},
        )

        try:
            task_id = await scheduler.submit(
                task,
                raise_test_error,
                memory_mb=128,
            )

            await scheduler.start()
            await asyncio.wait_for(scheduler._queue.join(), timeout=10)

            assert scheduler.get_status(task_id) == TaskStatus.FAILED
            assert task_id in resources.released

        finally:
            await scheduler.shutdown(wait=True)

    asyncio.run(run())


def test_scheduler_shutdown_passes_wait_false_to_worker():
    class TrackingWorker(FakeWorker):
        def __init__(self):
            super().__init__()
            self.shutdown_wait = None
            self.started = asyncio.Event()
            self.block = asyncio.Event()

        async def execute(self, task, function, *args, **kwargs):
            self.started.set()
            await self.block.wait()

        async def shutdown_async(self, wait=True, cancel_futures=True):
            self.shutdown_wait = wait
            self.closed = True

    async def run():
        worker = TrackingWorker()
        scheduler = TaskScheduler(
            worker=worker,
            max_concurrent_tasks=1,
        )

        task = Task(
            name="Shutdown test",
            task_type="test",
            payload={},
        )

        await scheduler.submit(task, calculate_square, 2)
        await scheduler.start()

        await asyncio.wait_for(worker.started.wait(), timeout=5)

        await scheduler.shutdown(wait=False)

        assert worker.shutdown_wait is False
        assert worker.closed
        assert scheduler.get_status(task.task_id) == TaskStatus.CANCELLED

    asyncio.run(run())


def test_scheduler_rejects_submission_after_shutdown():
    async def run():
        worker = FakeWorker()
        scheduler = TaskScheduler(worker=worker)

        await scheduler.shutdown()

        task = Task(
            name="Late submission",
            task_type="test",
            payload={},
        )

        with pytest.raises(RuntimeError):
            await scheduler.submit(task, calculate_square, 2)

    asyncio.run(run())



def test_registry_prevents_removing_active_tasks():
    registry = TaskRegistry()

    task = Task(
        name="Active task",
        task_type="test",
        payload={},
    )

    registry.register(task)

    assert registry.remove(task.task_id) is False
    assert registry.get_task(task.task_id) is not None

    registry.update_status(task.task_id, TaskStatus.RUNNING)

    assert registry.remove(task.task_id) is False
    assert registry.get_task(task.task_id) is not None

    registry.set_result(
        TaskResult(
            task_id=task.task_id,
            status=TaskStatus.COMPLETED,
            value=42,
        )
    )

    assert registry.remove(task.task_id) is True
    assert registry.get_task(task.task_id) is None

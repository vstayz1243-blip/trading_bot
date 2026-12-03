from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable

from computing.cpu_worker import CPUWorker
from computing.models import Task, TaskResult, TaskStatus
from computing.registry import TaskRegistry
from computing.resource_manager import ResourceManager

logger = logging.getLogger(__name__)


class TaskScheduler:
    """Priority-based scheduler with centralized task registration."""

    def __init__(
        self,
        worker: CPUWorker | None = None,
        resource_manager: ResourceManager | None = None,
        registry: TaskRegistry | None = None,
        max_concurrent_tasks: int = 2,
    ) -> None:
        if max_concurrent_tasks < 1:
            raise ValueError("max_concurrent_tasks must be at least 1")

        self.worker = worker or CPUWorker(max_workers=max_concurrent_tasks)
        self.resource_manager = resource_manager or ResourceManager()
        self.registry = registry or TaskRegistry()
        self.max_concurrent_tasks = max_concurrent_tasks

        self._queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._functions: dict[str, Callable[..., Any]] = {}
        self._sequence = 0

        self._running = False
        self._closed = False
        self._runner: asyncio.Task | None = None
        self._active_tasks: set[asyncio.Task] = set()

    async def submit(
        self,
        task: Task,
        function: Callable[..., Any],
        *args: Any,
        memory_mb: int = 0,
        **kwargs: Any,
    ) -> str:
        if self._closed:
            raise RuntimeError("Scheduler has been shut down")

        if memory_mb < 0:
            raise ValueError("memory_mb cannot be negative")

        if memory_mb and not self.resource_manager.can_reserve_memory(memory_mb):
            raise ValueError(
                f"Task requires {memory_mb} MB, exceeding available memory"
            )

        self.registry.register(task)
        self._functions[task.task_id] = function
        self._sequence += 1

        self._queue.put_nowait(
            (
                -int(task.priority),
                self._sequence,
                task,
                args,
                kwargs,
                memory_mb,
            )
        )

        logger.info(
            "Task %s submitted with priority %s",
            task.task_id,
            task.priority.name,
        )

        return task.task_id

    async def start(self) -> None:
        if self._closed:
            raise RuntimeError("Scheduler has been shut down")

        if self._runner is not None and not self._runner.done():
            return

        self._running = True
        self._runner = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while self._running or not self._queue.empty() or self._active_tasks:

            while (
                not self._queue.empty()
                and len(self._active_tasks) < self.max_concurrent_tasks
            ):
                item = await self._queue.get()
                _, _, task, args, kwargs, memory_mb = item

                if memory_mb and not self.resource_manager.reserve_memory(
                    task.task_id,
                    memory_mb,
                ):
                    self._queue.task_done()
                    await self._queue.put(item)
                    break

                self.registry.update_status(
                    task.task_id,
                    TaskStatus.RUNNING,
                )

                active = asyncio.create_task(
                    self._execute_task(
                        task,
                        self._functions[task.task_id],
                        args,
                        kwargs,
                        memory_mb,
                    ),
                    name=task.task_id,
                )

                self._active_tasks.add(active)
                active.add_done_callback(self._active_tasks.discard)

            if self._active_tasks:
                await asyncio.wait(
                    self._active_tasks,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            elif not self._queue.empty():
                await asyncio.sleep(0.1)
            elif self._running:
                await asyncio.sleep(0.05)

    async def _execute_task(
        self,
        task: Task,
        function: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        memory_mb: int,
    ) -> None:
        try:
            result = await self.worker.execute(
                task,
                function,
                *args,
                **kwargs,
            )
            self.registry.set_result(result)

        except asyncio.CancelledError:
            self.registry.set_result(
                TaskResult(
                    task_id=task.task_id,
                    status=TaskStatus.CANCELLED,
                    error="Task was cancelled",
                )
            )
            raise

        except Exception as exc:
            logger.exception("Task %s failed", task.task_id)

            self.registry.set_result(
                TaskResult(
                    task_id=task.task_id,
                    status=TaskStatus.FAILED,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

        finally:
            if memory_mb:
                self.resource_manager.release_memory(task.task_id)

            self._functions.pop(task.task_id, None)
            self._queue.task_done()

    def get_result(self, task_id: str) -> TaskResult | None:
        return self.registry.get_result(task_id)

    def get_status(self, task_id: str) -> TaskStatus | None:
        return self.registry.get_status(task_id)

    async def shutdown(self, wait: bool = True) -> None:
        if self._closed:
            return

        self._closed = True
        self._running = False

        if wait:
            if self._runner is None and not self._queue.empty():
                self._runner = asyncio.create_task(self._run())

            if self._runner is not None:
                await self._runner

        else:
            while not self._queue.empty():
                try:
                    item = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

                task = item[2]

                self.registry.set_result(
                    TaskResult(
                        task_id=task.task_id,
                        status=TaskStatus.CANCELLED,
                        error="Task cancelled during scheduler shutdown",
                    )
                )

                self._functions.pop(task.task_id, None)
                self._queue.task_done()

            for active in list(self._active_tasks):
                active.cancel()

            if self._runner is not None:
                self._runner.cancel()
                await asyncio.gather(
                    self._runner,
                    return_exceptions=True,
                )

            await asyncio.gather(
                *self._active_tasks,
                return_exceptions=True,
            )

        await self.worker.shutdown_async(wait=wait)

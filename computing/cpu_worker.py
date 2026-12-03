from __future__ import annotations

import asyncio
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable

from computing.models import Task, TaskResult, TaskStatus

logger = logging.getLogger(__name__)


def _execute_function(
    function: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Execute a picklable function in a worker process."""
    return function(*args, **kwargs)


class CPUWorker:
    """Executes CPU-bound tasks in separate processes."""

    def __init__(self, max_workers: int | None = None) -> None:
        if max_workers is None:
            max_workers = max(1, (os.cpu_count() or 2) - 1)

        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")

        self.max_workers = max_workers
        self._executor = ProcessPoolExecutor(
            max_workers=self.max_workers
        )
        self._closed = False

    async def execute(
        self,
        task: Task,
        function: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> TaskResult:
        if self._closed:
            raise RuntimeError("CPUWorker has been shut down")

        started_at = datetime.now(timezone.utc)
        start_time = time.perf_counter()

        logger.info(
            "Starting CPU task %s (%s)",
            task.task_id,
            task.name,
        )

        loop = asyncio.get_running_loop()

        try:
            result = await loop.run_in_executor(
                self._executor,
                _execute_function,
                function,
                args,
                kwargs,
            )

            completed_at = datetime.now(timezone.utc)
            duration = time.perf_counter() - start_time

            logger.info(
                "CPU task %s completed in %.2f seconds",
                task.task_id,
                duration,
            )

            return TaskResult(
                task_id=task.task_id,
                status=TaskStatus.COMPLETED,
                value=result,
                started_at=started_at,
                completed_at=completed_at,
            )

        except asyncio.CancelledError:
            logger.warning(
                "CPU task %s was cancelled",
                task.task_id,
            )
            raise

        except Exception as exc:
            completed_at = datetime.now(timezone.utc)
            duration = time.perf_counter() - start_time

            logger.exception(
                "CPU task %s failed after %.2f seconds",
                task.task_id,
                duration,
            )

            return TaskResult(
                task_id=task.task_id,
                status=TaskStatus.FAILED,
                error=f"{type(exc).__name__}: {exc}",
                started_at=started_at,
                completed_at=completed_at,
            )

    def shutdown(
        self,
        wait: bool = True,
        cancel_futures: bool = True,
    ) -> None:
        if self._closed:
            return

        self._closed = True
        self._executor.shutdown(
            wait=wait,
            cancel_futures=cancel_futures,
        )

    async def shutdown_async(
        self,
        wait: bool = True,
        cancel_futures: bool = True,
    ) -> None:
        if self._closed:
            return

        self._closed = True

        await asyncio.to_thread(
            self._executor.shutdown,
            wait=wait,
            cancel_futures=cancel_futures,
        )

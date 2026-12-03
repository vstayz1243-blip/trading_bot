from __future__ import annotations

import threading

from computing.models import Task, TaskResult, TaskStatus


class TaskRegistry:
    """Central in-memory registry for computing tasks and their results."""

    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}
        self._statuses: dict[str, TaskStatus] = {}
        self._results: dict[str, TaskResult] = {}
        self._lock = threading.RLock()

    def register(self, task: Task) -> None:
        with self._lock:
            if task.task_id in self._tasks:
                raise ValueError(f"Task already registered: {task.task_id}")

            self._tasks[task.task_id] = task
            self._statuses[task.task_id] = TaskStatus.PENDING

    def update_status(
        self,
        task_id: str,
        status: TaskStatus,
    ) -> None:
        with self._lock:
            self._ensure_exists(task_id)
            self._statuses[task_id] = status

    def set_result(self, result: TaskResult) -> None:
        with self._lock:
            self._ensure_exists(result.task_id)
            self._results[result.task_id] = result
            self._statuses[result.task_id] = result.status

    def get_task(self, task_id: str) -> Task | None:
        with self._lock:
            return self._tasks.get(task_id)

    def get_status(self, task_id: str) -> TaskStatus | None:
        with self._lock:
            return self._statuses.get(task_id)

    def get_result(self, task_id: str) -> TaskResult | None:
        with self._lock:
            return self._results.get(task_id)

    def get_all_tasks(self) -> list[Task]:
        with self._lock:
            return list(self._tasks.values())

    def get_tasks_by_status(
        self,
        status: TaskStatus,
    ) -> list[Task]:
        with self._lock:
            return [
                task
                for task_id, task in self._tasks.items()
                if self._statuses[task_id] == status
            ]

    def get_results(self) -> list[TaskResult]:
        with self._lock:
            return list(self._results.values())

    def remove(self, task_id: str) -> bool:
        with self._lock:
            if task_id not in self._tasks:
                return False

            status = self._statuses[task_id]

            if status in (TaskStatus.PENDING, TaskStatus.RUNNING):
                return False

            del self._tasks[task_id]
            del self._statuses[task_id]
            self._results.pop(task_id, None)
            return True

    def _ensure_exists(self, task_id: str) -> None:
        if task_id not in self._tasks:
            raise KeyError(f"Unknown task ID: {task_id}")

    def summary(self) -> dict[str, int]:
        with self._lock:
            return {
                status.value: sum(
                    current == status
                    for current in self._statuses.values()
                )
                for status in TaskStatus
            }

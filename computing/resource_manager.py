from __future__ import annotations

import os
import threading

import psutil


class ResourceManager:
    """Tracks available CPU and memory resources for computing tasks."""

    def __init__(
        self,
        max_cpu_percent: float = 85.0,
        max_memory_percent: float = 80.0,
        reserved_memory_mb: int = 512,
    ) -> None:
        if not 0 < max_cpu_percent <= 100:
            raise ValueError("max_cpu_percent must be between 0 and 100")

        if not 0 < max_memory_percent <= 100:
            raise ValueError("max_memory_percent must be between 0 and 100")

        if reserved_memory_mb < 0:
            raise ValueError("reserved_memory_mb cannot be negative")

        self.max_cpu_percent = max_cpu_percent
        self.max_memory_percent = max_memory_percent
        self.reserved_memory_mb = reserved_memory_mb

        self._memory_reservations: dict[str, int] = {}
        self._lock = threading.Lock()

    @property
    def cpu_count(self) -> int:
        return os.cpu_count() or 1

    @property
    def reserved_memory_total_mb(self) -> int:
        with self._lock:
            return sum(self._memory_reservations.values())

    def get_available_memory_mb(self) -> int:
        memory = psutil.virtual_memory()

        allowed_memory_mb = (
            memory.total * self.max_memory_percent / 100
        ) / (1024**2)

        available_memory_mb = memory.available / (1024**2)

        available = min(allowed_memory_mb, available_memory_mb)
        available -= self.reserved_memory_mb
        available -= self.reserved_memory_total_mb

        return max(0, int(available))

    def can_reserve_memory(self, memory_mb: int) -> bool:
        if memory_mb < 0:
            raise ValueError("memory_mb cannot be negative")

        return memory_mb <= self.get_available_memory_mb()

    def reserve_memory(self, task_id: str, memory_mb: int) -> bool:
        if not task_id.strip():
            raise ValueError("task_id cannot be empty")

        if memory_mb < 0:
            raise ValueError("memory_mb cannot be negative")

        with self._lock:
            if task_id in self._memory_reservations:
                raise ValueError(
                    f"Memory is already reserved for task {task_id}"
                )

            memory = psutil.virtual_memory()

            allowed_memory_mb = (
                memory.total * self.max_memory_percent / 100
            ) / (1024**2)

            available_memory_mb = memory.available / (1024**2)

            current_reserved_mb = sum(
                self._memory_reservations.values()
            )

            budget_mb = min(
                allowed_memory_mb,
                available_memory_mb,
            )

            budget_mb -= self.reserved_memory_mb
            budget_mb -= current_reserved_mb

            if memory_mb > max(0, int(budget_mb)):
                return False

            self._memory_reservations[task_id] = memory_mb
            return True

    def release_memory(self, task_id: str) -> bool:
        with self._lock:
            return self._memory_reservations.pop(task_id, None) is not None

    def get_cpu_usage_percent(self) -> float:
        return psutil.cpu_percent(interval=None)

    def is_cpu_available(self) -> bool:
        return self.get_cpu_usage_percent() < self.max_cpu_percent

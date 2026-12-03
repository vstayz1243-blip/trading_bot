
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, IntEnum
from typing import Any
from uuid import uuid4


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskPriority(IntEnum):
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4


@dataclass(slots=True)
class Task:
    name: str
    task_type: str
    payload: Any
    priority: TaskPriority = TaskPriority.NORMAL
    task_id: str = field(
        default_factory=lambda: str(uuid4())
    )
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Task name darf nicht leer sein.")

        if not self.task_type.strip():
            raise ValueError("task_type darf nicht leer sein.")

        if not self.task_id.strip():
            raise ValueError("task_id darf nicht leer sein.")

        if not isinstance(self.priority, TaskPriority):
            raise ValueError(
                "priority muss ein TaskPriority-Wert sein."
            )

        if self.created_at.tzinfo is None:
            raise ValueError(
                "created_at muss timezone-aware sein."
            )


@dataclass(slots=True)
class TaskResult:
    task_id: str
    status: TaskStatus
    value: Any = None
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def duration_seconds(self) -> float | None:
        if self.started_at is None:
            return None

        return (
            self.completed_at - self.started_at
        ).total_seconds()

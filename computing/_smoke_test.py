import asyncio

from computing import (
    Task,
    TaskPriority,
    TaskScheduler,
    TaskStatus,
)


def calculate_square(value: int) -> int:
    return value * value


async def main() -> None:
    scheduler = TaskScheduler(max_concurrent_tasks=1)

    try:
        critical_task = Task(
            name="Critical calculation",
            task_type="calculation",
            payload={"value": 12},
            priority=TaskPriority.CRITICAL,
        )

        normal_task = Task(
            name="Normal calculation",
            task_type="calculation",
            payload={"value": 7},
            priority=TaskPriority.NORMAL,
        )

        critical_id = await scheduler.submit(
            critical_task,
            calculate_square,
            12,
        )

        normal_id = await scheduler.submit(
            normal_task,
            calculate_square,
            7,
        )

        assert scheduler.get_status(critical_id) == TaskStatus.PENDING
        assert scheduler.get_status(normal_id) == TaskStatus.PENDING

        await scheduler.start()

        await asyncio.wait_for(
            scheduler._queue.join(),
            timeout=30,
        )

        critical_result = scheduler.get_result(critical_id)
        normal_result = scheduler.get_result(normal_id)

        assert critical_result is not None
        assert normal_result is not None

        assert critical_result.status == TaskStatus.COMPLETED
        assert normal_result.status == TaskStatus.COMPLETED

        assert critical_result.value == 144
        assert normal_result.value == 49

        print("Task execution: OK")
        print("ProcessPool execution: OK")
        print("Priority queue submission: OK")
        print("Result management: OK")
        print("Critical result:", critical_result.value)
        print("Normal result:", normal_result.value)
        print("Registry summary:", scheduler.registry.summary())

    finally:
        await scheduler.shutdown(wait=True)


if __name__ == "__main__":
    asyncio.run(main())

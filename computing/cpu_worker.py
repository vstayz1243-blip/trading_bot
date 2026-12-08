import asyncio
import logging
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from typing import Any, Callable

from computing.exceptions import TaskTimeoutError, WorkerCrashedError
from config.computing import COMPUTING_SETTINGS, ComputingSettings


logger = logging.getLogger(__name__)


class CPUWorker:
    """Runs CPU-bound, pickleable callables in isolated worker processes.

    A worker process that dies (for example through a segfault, an
    out-of-memory kill or ``os._exit``) breaks the whole process pool. The
    affected tasks fail with ``WorkerCrashedError`` and the pool is rebuilt,
    so later tasks run on fresh processes.

    A running callable cannot be interrupted safely inside its process. When a
    task exceeds its execution timeout, the processes of the current pool are
    terminated and the pool is rebuilt. Any other task running in that pool at
    the same moment fails with ``WorkerCrashedError``.
    """

    def __init__(self, settings: ComputingSettings = COMPUTING_SETTINGS):
        self._settings = settings
        self._lock = threading.Lock()
        self._executor = self._new_executor()
        self._closed = False

    def _new_executor(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(max_workers=self._settings.max_cpu_workers)

    def _submit(
        self,
        executor: ProcessPoolExecutor,
        handler: Callable[..., Any],
        payload: Any,
    ) -> asyncio.Future[Any]:
        loop = asyncio.get_running_loop()
        if isinstance(payload, tuple):
            return loop.run_in_executor(executor, handler, *payload)
        if isinstance(payload, dict):
            return loop.run_in_executor(executor, partial(handler, **payload))
        return loop.run_in_executor(executor, handler, payload)

    def _replace_executor(
        self,
        executor: ProcessPoolExecutor,
        terminate: bool = False,
    ) -> None:
        """Swap out ``executor`` once, then dispose of it without blocking.

        Only the first caller for a given executor installs a replacement, so
        several tasks failing on the same broken pool rebuild it only once.
        No replacement is created after shutdown has started.
        """
        with self._lock:
            if not self._closed and self._executor is executor:
                self._executor = self._new_executor()
                logger.warning("CPU process pool was rebuilt.")

        if terminate:
            # Public API since Python 3.14; it also shuts the executor down.
            executor.terminate_workers()
        else:
            executor.shutdown(wait=False, cancel_futures=True)

    async def run(
        self,
        handler: Callable[..., Any],
        payload: Any,
        timeout: float | None = None,
    ) -> Any:
        """Run ``handler`` with ``payload`` in a worker process.

        ``timeout`` limits the execution time in seconds, measured from
        dispatch to the pool. ``None`` falls back to
        ``ComputingSettings.cpu_task_timeout`` (no limit by default).
        """
        if timeout is None:
            timeout = self._settings.cpu_task_timeout

        with self._lock:
            if self._closed:
                raise RuntimeError("CPUWorker is shut down.")
            executor = self._executor

        try:
            future = self._submit(executor, handler, payload)
        except BrokenProcessPool:
            # The pool broke before this task started; it is safe to retry
            # once on a fresh pool.
            self._replace_executor(executor)
            with self._lock:
                if self._closed:
                    raise RuntimeError("CPUWorker is shut down.")
                executor = self._executor
            future = self._submit(executor, handler, payload)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else None

        try:
            # asyncio.wait never cancels the future it waits on.
            done, _ = await asyncio.wait({future}, timeout=timeout)
        except asyncio.CancelledError:
            # ProcessPoolExecutor cannot reliably terminate a running callable.
            # Keep the scheduler slot occupied until the process has finished,
            # or until the execution timeout forces the pool to be rebuilt.
            remaining = (
                max(deadline - loop.time(), 0.0)
                if deadline is not None
                else None
            )
            done, _ = await asyncio.wait({future}, timeout=remaining)
            if not done:
                self._replace_executor(executor, terminate=True)
                future.add_done_callback(_consume_exception)
            elif not future.cancelled() and isinstance(
                future.exception(), BrokenProcessPool
            ):
                self._replace_executor(executor)
            raise

        if not done:
            self._replace_executor(executor, terminate=True)
            # Retrieve the BrokenProcessPool the terminated pool will set, so
            # asyncio does not log "exception was never retrieved".
            future.add_done_callback(_consume_exception)
            raise TaskTimeoutError(
                f"CPU task exceeded its timeout of {timeout} seconds; "
                "the worker processes were terminated."
            )

        if future.cancelled():
            # The pool discarded this not-yet-started work item, because
            # another task's timeout or crash replaced the pool.
            raise WorkerCrashedError(
                "The CPU process pool was rebuilt before this task ran."
            )

        try:
            return future.result()
        except BrokenProcessPool as exc:
            self._replace_executor(executor)
            raise WorkerCrashedError(
                "A CPU worker process terminated abruptly; "
                "the process pool was rebuilt."
            ) from exc

    async def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            executor = self._executor
        await asyncio.to_thread(
            executor.shutdown,
            wait=True,
            cancel_futures=True,
        )


def _consume_exception(future: asyncio.Future[Any]) -> None:
    if not future.cancelled():
        future.exception()

# SPDX-License-Identifier: Apache-2.0
"""Optional CPU process pool for large public completion requests."""

from __future__ import annotations

import asyncio
import logging
import multiprocessing as mp
from collections.abc import AsyncIterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager

from pydantic_core import from_json

from .protocol import Text

log = logging.getLogger(__name__)


def _validate_text(body: bytearray) -> Text | None:
    # Identical decoder and schema to the inline path. Returning a validated
    # model sends compact arrays over trusted local IPC, never raw Python
    # integers or serialized validation errors containing the request.
    try:
        data = from_json(body, allow_inf_nan=False, cache_strings=False)
        return Text.model_validate(data)
    except ValueError:
        # Let the original boundary and FastAPI construct the exact HTTP error.
        return None


class ParsePool:
    def __init__(self, workers: int) -> None:
        if not 0 <= workers <= 16:
            raise ValueError("DEEPINFER_API_PARSE_WORKERS must be between 0 and 16")
        self.workers = workers
        self.pool: ProcessPoolExecutor | None = None
        self.slots = asyncio.BoundedSemaphore(2 * workers)

    @asynccontextmanager
    async def lifecycle(self) -> AsyncIterator[None]:
        if not self.workers:
            yield
            return
        # Never fork a process which may have initialized accelerator libraries.
        executor = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"))
        self.pool = executor
        try:
            yield
        finally:
            self.pool = None
            await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)

    def _finished(self, result: asyncio.Future[Text | None]) -> None:
        self.slots.release()
        if not result.cancelled():
            result.exception()  # The HTTP task may already have disconnected.

    async def validate(self, body: bytearray) -> Text | None:
        if self.pool is None or len(body) < 65536:
            return None
        await self.slots.acquire()
        pool = self.pool
        if pool is None:
            self.slots.release()
            return None
        try:
            try:
                future = asyncio.get_running_loop().run_in_executor(pool, _validate_text, body)
            except BaseException:
                self.slots.release()
                raise
            future.add_done_callback(self._finished)
            # Cancellation must not return the admission slot while a child
            # still owns this work. The caller never edits a pending body.
            return await asyncio.shield(future)
        except BrokenProcessPool:
            if self.pool is pool:
                log.error("API parser process exited. Using inline validation until restart.")
                self.pool = None
            return None

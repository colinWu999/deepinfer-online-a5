# SPDX-License-Identifier: Apache-2.0
"""The HTTP app keeps a reference to the pool after lifespan shutdown."""
import asyncio
import gc
import multiprocessing as mp
import threading
import weakref
from types import SimpleNamespace

from serving.pool import RankPool, _finish_feeders


def test_queue_cleanup_without_interpreter_exit() -> None:
    pool = RankPool(SimpleNamespace(dp=8, drain_timeout=1))
    ctx = mp.get_context("spawn")
    pool.inputs.extend(ctx.Queue(maxsize=4) for _ in range(8))
    refs = [weakref.ref(q) for q in pool.inputs]
    asyncio.run(pool.close())
    gc.collect()
    assert not pool.inputs
    assert all(ref() is None for ref in refs)
    assert not pool.ready()
    assert not pool.release(0, "ended")


def test_existing_feeders_exit_before_lifespan_returns() -> None:
    pool = RankPool(SimpleNamespace(dp=8, drain_timeout=1))
    ctx = mp.get_context("spawn")
    pool.inputs.extend(ctx.Queue(maxsize=4) for _ in range(8))
    threads = []
    for channel in pool.inputs:
        channel.put(0)
        assert channel.get(timeout=5) == 0
        threads.append(channel._thread)
    asyncio.run(pool.close())
    assert all(not thread.is_alive() for thread in threads)


def test_stalled_feeder_is_bounded() -> None:
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait, args=(3,))
    thread.start()
    try:
        _finish_feeders([thread], budget=0.01)
        assert thread.is_alive()
    finally:
        stop.set()
        thread.join(1)

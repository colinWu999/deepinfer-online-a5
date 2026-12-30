# SPDX-License-Identifier: Apache-2.0
"""A rank must not reorder requests, cancellations, or ticket releases."""

import multiprocessing as mp
import queue
import time
from array import array

import pytest

from serving.wire import Job, Release
from serving.worker import _Inbox


def wait_for(predicate):
    end = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < end
        time.sleep(0.005)


def test_large_messages_are_available_between_steps():
    source = mp.get_context("spawn").Queue(maxsize=16)
    inbox = _Inbox(source, 16)
    try:
        jobs = [Job(str(i), array("i", [i]) * 100352, {"max_tokens": 1}) for i in range(8)]
        messages = [*jobs[:3], "1", Release("stage"), *jobs[3:]]
        for message in messages:
            source.put_nowait(message)
        wait_for(lambda: inbox._queue.qsize() == len(messages))
        assert [inbox.get_nowait() for _ in messages] == messages
        with pytest.raises(queue.Empty):
            inbox.get_nowait()
    finally:
        inbox.close()
        source.cancel_join_thread()
        source.close()
    assert not inbox._thread.is_alive()


def test_reader_errors_propagate_after_earlier_messages():
    class Broken:
        calls = 0

        def get(self, timeout):
            self.calls += 1
            if self.calls == 1:
                return "cancel"
            raise EOFError

    inbox = _Inbox(Broken(), 2)
    try:
        wait_for(lambda: inbox._queue.qsize() == 2)
        assert inbox.get_nowait() == "cancel"
        with pytest.raises(RuntimeError, match="command reader") as caught:
            inbox.get_nowait()
        assert isinstance(caught.value.__cause__, EOFError)
    finally:
        inbox.close()


def test_bounded_backpressure_does_not_block_close():
    source = queue.Queue()
    for i in range(12):
        source.put_nowait(str(i))
    inbox = _Inbox(source, 2)
    wait_for(lambda: source.qsize() == 9)
    assert inbox._queue.qsize() == 2
    inbox.close()
    assert not inbox._thread.is_alive()


@pytest.mark.parametrize("depth", [-1, 0, 65])
def test_invalid_buffer(depth):
    with pytest.raises(ValueError, match="depth"):
        _Inbox(queue.Queue(), depth)


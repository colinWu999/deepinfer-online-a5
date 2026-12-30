"""Worker ordering checks using borrowed outputs and a one-step asynchronous driver."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import Future
from operator import attrgetter
from types import SimpleNamespace as NS

import pytest

from serving.wire import Job
from serving.worker import Native


class Driver:
    """Schedule before processing N-1. Return pointers that the next step invalidates."""

    def __init__(self) -> None:
        self.driver_worker = NS(prev_step_state=None)
        self._so_matcher_builder = None
        self.deferred_release = NS(release=self.release)
        self.finished_payload = []
        self.rows: dict[str, NS] = {}
        self.borrowed: list[NS] = []
        self.aborted: list[str] = []
        self.votes = 0

    def add(self, rid: str, budget: int) -> NS:
        row = NS(request_id=rid, state_id=len(self.rows) + 1, pos=0, limit=budget, done=False, cached_hit_tokens=0)
        row.is_finished = lambda: row.done
        row.sampling_params = NS(prompt_logprobs=False)
        self.rows[rid] = row
        return row

    def has_unfinished_requests(self) -> bool:
        self.votes += 1
        return bool(self.rows)

    def release(self) -> None:
        # Releasing before Native._outputs copied an event would now fail.
        for event in self.borrowed:
            vars(event).clear()
        self.borrowed.clear()

    def flush_inflight_reqs(self) -> list[NS]:
        prev = self.driver_worker.prev_step_state
        self.driver_worker.prev_step_state = None
        batch = []
        for row, token in prev.tokens if prev else ():
            assert row.state_id > 0, "Reused an in-flight row"
            if not row.done:
                row.done = token == row.limit
                batch.append(NS(rid=row.request_id, token=token, done=row.done))
        self.borrowed.extend(batch)
        return batch

    def step(self) -> list[NS]:
        self.release()
        submitted = []
        finished = []
        for row in self.rows.values():
            if row.done:
                finished.append(row)
            else:
                row.pos += 1
                submitted.append((row, row.pos))
        batch = self.flush_inflight_reqs()
        for row in finished:
            row.state_id = -1
            del self.rows[row.request_id]
        self.driver_worker.prev_step_state = NS(is_placeholder=not submitted, tokens=submitted)
        return batch

    def abort_request(self, rid: str) -> None:
        if rid in self.rows:
            assert self.driver_worker.prev_step_state is None
            self.rows.pop(rid).state_id = -1
        self.aborted.append(rid)


def owner(*, decode: bool, budget: int = 3) -> Native:
    runner = Native.__new__(Native)
    runner.zos, runner.inflight, runner.decode_zos = True, False, decode
    runner.engine = Driver()
    runner.server = None
    runner.client = NS() if decode else None
    runner.pd = NS(abort=runner.engine.abort_request) if decode else None
    runner.counters = Counter()
    runner.seqs = {rid: runner.engine.add(rid, budget) for rid in ("cancel", "keep")}
    runner.reserved = dict.fromkeys(runner.seqs, 3)
    runner.retiring, runner.retry, runner.receiving = {}, set(), {}
    runner.scored = {"keep"}
    runner.cfg = NS(max_num_seqs=2)
    runner.raw = NS(
        get_request_id=attrgetter("rid"),
        get_finished=attrgetter("done"),
        get_token_id=attrgetter("token"),
        get_finish_reason=lambda _: "length",
        get_prompt_len=lambda _: 128,
        get_draft_tok=lambda _: 6,
        get_accept_tok=lambda _: 1,
        get_token_logprobs=lambda event: -float(event.token),
        get_top_token_ids=lambda _: [],
        get_top_logprobs=lambda _: [],
    )
    return runner


@pytest.mark.parametrize("decode", [False, True], ids=["normal", "completion"])
def test_cancel_flush_preserves_neighbour_and_suppresses_speculative_tail(decode: bool) -> None:
    runner = owner(decode=decode)
    assert runner.tick(set()) == (True, [])  # N submitted, no CPU outputs yet
    packets = []
    for cancels in ({"cancel"}, set(), set(), set(), set()):
        busy, batch = runner.tick(cancels)
        packets.extend(batch)
    assert not busy and not runner.inflight and runner.engine.votes == 6
    assert runner.engine.aborted == ["cancel"]
    assert [p.id for p in packets] == ["keep"] * 3
    assert [p.tokens for p in packets] == [[1], [2], [3]]
    assert [p.scores for p in packets] == [[(-float(i), [], [])] for i in (1, 2, 3)]
    assert [p.finish for p in packets] == ["", "", "length"]
    assert not runner.engine.rows and not runner.seqs and not runner.retiring and not runner.reserved
    if decode:
        assert not runner.engine.borrowed
        assert runner.counters["zos_steps"] == 4
        assert runner.counters["zos_overlap_steps"] == 2
        assert runner.counters["zos_flushes"] == 2


def test_decode_keeps_state_and_budget_until_scheduled_tail_completed() -> None:
    runner = owner(decode=True, budget=1)
    assert runner.tick(set()) == (True, [])
    busy, packets = runner.tick(set())
    assert busy and len(packets) == 2 and all(p.terminal for p in packets)
    assert not runner.seqs and len(runner.retiring) == 2 and sum(runner.reserved.values()) == 6
    assert not runner.accept(Job("new", [], {"max_tokens": 2}))
    # A late close after the client received the terminal packet is harmless.
    assert runner.tick({"keep"}) == (True, [])
    assert not runner.retiring and not runner.reserved and not runner.engine.aborted
    assert runner.tick(set()) == (False, [])
    assert not runner.engine.borrowed and runner.counters["zos_flushes"] == 1


def test_cancel_pending_transfer_never_drains_unrelated_forward() -> None:
    runner = owner(decode=True)
    future = Future()
    runner.receiving["fetch"] = (Job("fetch", [], {"max_tokens": 2}), future)
    runner.reserved["fetch"] = 2
    assert runner.tick(set()) == (True, [])
    _, packets = runner.tick({"fetch"})
    assert future.cancelled() and not runner.receiving
    assert [p.tokens for p in packets] == [[1], [1]]
    assert "fetch" not in runner.reserved and runner.counters["zos_flushes"] == 0
    assert runner.counters["zos_overlap_steps"] == 1


def test_cancellation_coinciding_with_terminal_output_only_keeps_neighbour() -> None:
    runner = owner(decode=True, budget=1)
    assert runner.tick(set()) == (True, [])
    busy, batch = runner.tick({"cancel"})
    assert busy and len(batch) == 1 and batch[0].id == "keep" and batch[0].tokens == [1] and batch[0].terminal
    assert not runner.retiring and not runner.reserved and not runner.engine.rows
    assert runner.tick(set()) == (False, [])

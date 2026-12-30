"""Load-balanced sticky routing for confirmed NORMAL prefill completions."""

import pytest

from serving.cluster import Router
from serving.config import Config
from serving.wire import Job


def make(prefix: int, suffix: int = 0, **params):
    return Job(str(suffix), [prefix] * 512 + [suffix] * 150, {"max_tokens": 2, **params})


@pytest.fixture
def router(monkeypatch):
    monkeypatch.setenv("DEEPINFER_NORMAL_PREFIX_CACHE", "1")
    monkeypatch.setenv("DEEPINFER_NORMAL_AFFINITY", "1")
    return Router(Config(role="normal", dp=4, ep=4, checkpoint_tokens=512))


def test_hot_sequential_requests_use_first_replica(router):
    for i in range(12):
        item = router.acquire(make(4, i))
        assert item.rank == 0
        item.first_token()
        item.close()
    other = router.acquire(make(7))
    assert other.rank == 1
    other.close()


def test_inflight_work_beats_affinity_and_replicas_rotate(router):
    leases = []
    for i in range(8):
        item = router.acquire(make(2, i))
        item.first_token()
        assert item.rank == i % 4
        leases.append(item)
    for item in leases:
        item.close()
    assert len(router.replicas) == 1
    assert next(iter(router.replicas.values())) == set(range(4))
    for rank in range(4):
        item = router.acquire(make(2))
        assert item.rank == rank
        item.close()


def test_declined_or_ineligible_jobs_cannot_learn(router):
    item = router.acquire(make(8))
    item.close()
    item.first_token()
    for job in [make(8, prompt_logprobs=2), make(8, so_args={}), make(8, golden_token_ids=[1]), make(5), make(7)]:
        if job.ids[0] == 5:
            job.images = [b"x"]
        if job.ids[0] == 7:
            job.ids = job.ids[:511]
        item = router.acquire(job)
        item.first_token()
        item.close()
    assert not router.replicas


@pytest.mark.parametrize("setting", ["DEEPINFER_NORMAL_AFFINITY", "DEEPINFER_NORMAL_PREFIX_CACHE"])
def test_disabled_keeps_round_robin(router, monkeypatch, setting):
    monkeypatch.setenv(setting, "0")
    r = Router(router.cfg)
    for i in range(6):
        item = r.acquire(make(5))
        assert item.rank == i % 4
        item.first_token()
        item.close()
    assert not r.replicas


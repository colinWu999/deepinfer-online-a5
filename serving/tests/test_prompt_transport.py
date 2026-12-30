# SPDX-License-Identifier: Apache-2.0
"""Long token prompts preserve exact IDs, vocabulary checks and queue limits."""

from __future__ import annotations

import asyncio
import json
import zlib
from array import array
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import replace
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace as NS

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from serving.api import create_app
from serving.cluster import Remote, Router
from serving.codec import Codec
from serving.config import Config
from serving.errors import ServiceError
from serving.kv import KVStore
from serving.native_pd import NativePD
from serving.protocol import Text
from serving.tests.test_api import MODEL, TEXT, Stub
from serving.tests.test_cluster import free_port, live
from serving.tests.test_codec import MODEL as TOKENIZER_DIR
from serving.tests.test_native_pd import request as engine_request
from serving.wire import PACK_THRESHOLD, Job, Packet, decode, encode, unpack_ids


@pytest.fixture(scope="module")
def codec() -> Codec:
    return Codec(Config(role="proxy", model_dir=str(TOKENIZER_DIR), max_model_len=139264))


@pytest.mark.parametrize("random_ids", [True, False])
@pytest.mark.parametrize("local", [True, False])
def test_large_prompt_legacy_wire_and_rank_queue(codec: Codec, random_ids: bool, local: bool) -> None:
    n = 100352
    expected = np.random.default_rng(1).integers(0, 128000, n, dtype="<i4") if random_ids else np.arange(n, dtype="<i4") % 23
    prompt = expected.tolist()
    bodies = Text(model=MODEL, prompt=prompt, n=2, max_tokens=1).jobs()
    assert bodies[0]["prompt"] is bodies[1]["prompt"]
    job, _ = codec.prepare("large", bodies[0])
    assert isinstance(job.ids, array) and job.ids.itemsize == 4
    legacy = Job(job.id, prompt, job.params)
    assert Router.hints(job) == Router.hints(legacy)
    assert job.bytes == legacy.bytes
    message = job.remote(local=local)
    # Check with an independent implementation of the original wire format.
    assert zlib.decompress(decode(message["tokens"])) == expected.tobytes()
    assert unpack_ids(message["tokens"], n) == prompt
    assert Job.parse(message, n) == legacy
    for incoming in (message, legacy.remote()):
        parsed = Job.parse(incoming, n, compact=True)
        assert isinstance(parsed.ids, array)
        # Only trusted local process queues use Python serialization.
        payload = ForkingPickler.dumps(parsed)
        assert len(payload) < 4 * n + 1024
        arrived = ForkingPickler.loads(payload)
        assert arrived.ids.tolist() == prompt
        assert np.asarray(arrived.ids, dtype=np.int32).nbytes == 4 * n


def test_prompt_union_strictness_and_batch(codec: Codec) -> None:
    ids = [99] * PACK_THRESHOLD
    for bad in (True, 1.0, "2", -1, 1 << 31, None, [], {}):
        with pytest.raises(ValidationError) as error:
            Text(model=MODEL, prompt=ids + [bad])
        assert error.value.error_count() <= 4
    for bad in (codec.vocab, 129264):
        with pytest.raises(ServiceError) as exc:
            codec.prepare("a", Text(model=MODEL, prompt=ids + [bad]).jobs()[0])
        assert exc.value.status_code == 400
    with pytest.raises(ServiceError):
        codec.prepare("a", {"prompt": array("f", [0.5] * PACK_THRESHOLD)})
    with pytest.raises(ServiceError):
        codec.prepare("a", {"prompt": ids + [True]})
    jobs = Text(model=MODEL, prompt=[ids, [42]], n=2).jobs()
    assert [list(job["prompt"]) for job in jobs] == [ids, ids, [42], [42]]
    for s in ("The quick brown fox jumped. " * 2500, "你好世界\n" * 2400):
        job, _ = codec.prepare("text", {"prompt": s})
        assert isinstance(job.ids, array)
        assert list(job.ids) == codec.tokenizer.encode(s, add_special_tokens=False).ids


@pytest.mark.parametrize("length", [1, PACK_THRESHOLD - 1, PACK_THRESHOLD, 100352])
def test_strict_id_boundaries_and_serialization(length: int) -> None:
    ids = [0] * (length - 1) + [2**31 - 1]
    parsed = Text(model=MODEL, prompt=ids, n=2)
    assert isinstance(parsed.prompt, array) == (length >= PACK_THRESHOLD)
    assert parsed.jobs()[0]["prompt"] is parsed.prompt
    assert parsed.model_dump()["prompt"] == ids
    assert json.loads(parsed.model_dump_json())["prompt"] == ids
    for invalid in (True, 1.0, -1, 2**31, 2**100):
        with pytest.raises(ValidationError):
            Text(model=MODEL, prompt=[ids, [0] * (length - 1) + [invalid]])


def test_affinity_covers_full_prompt_blocks_and_image_identity() -> None:
    job = Job("ids", array("i", [10] * 100352), {"max_tokens": 1})
    before = Router.hints(job)
    assert len(before) == 5 and all(len(h) == 12 for h in before)
    job.ids[97280] += 1
    after = Router.hints(job)
    assert after[:-1] == before[:-1] and after[-1] != before[-1]
    job.images = [b"image"]
    assert not set(after).intersection(Router.hints(job))


def test_wire_limits_and_trailing_data() -> None:
    payload = Job("bounded", [123] * PACK_THRESHOLD, {"max_tokens": 1}).remote()
    raw = decode(payload["tokens"])
    for blob in (
        raw[:-1],
        raw + b"garbage",
        raw + raw,
        zlib.compress(bytes(4 * PACK_THRESHOLD + 1)),
        zlib.compress(bytes(4 * PACK_THRESHOLD - 1)),
        zlib.compress(np.full(PACK_THRESHOLD, -1, dtype="<i4")),
        zlib.compress(np.full(PACK_THRESHOLD, 0x110000, dtype="<i4")),
    ):
        with pytest.raises(ValueError):
            Job.parse({**payload, "tokens": encode(blob)}, PACK_THRESHOLD, compact=True)


def test_public_long_body_guard() -> None:
    headers = {"content-type": "application/json", "authorization": "Bearer test-only"}
    body = json.dumps({"model": MODEL, "prompt": [123] * PACK_THRESHOLD}).encode()
    with TestClient(create_app(Stub(), api_key="test-only", max_body_bytes=len(body))) as c:
        assert c.post(TEXT, content=body).status_code == 401
        assert c.post(TEXT, content=body + b" ", headers=headers).status_code == 413
        for bad in (b"true", b"-1", b"NaN", b'"X"', b'"\\ud800"'):
            assert c.post(TEXT, content=body.replace(b"123", bad, 1).replace(b", ", b",", 8), headers=headers).status_code == 400
        response = c.post(TEXT, content=iter([body[:41], body[41:]]), headers=headers)
        assert response.status_code == 200
        assert list(c.app.state.service.inputs[-1][1]["prompt"]) == [123] * PACK_THRESHOLD


def test_text_pe_owns_stable_checkpoint_ids() -> None:
    pe = NativePD.__new__(NativePD)
    pe.server, pe.client, pe.limit, pe.vocab = True, None, 139264, 129280
    pe._closed, pe._active, pe._pending, pe._ready = False, set(), {}, {}
    pe.store = KVStore("pe", block_size=128, checkpoint_tokens=32768)
    queue = []
    pe.engine = NS(
        add_request=engine_request,
        scheduler=NS(waiting=queue, add_sequence=queue.append),
        scheduler_config=NS(chunked_prefill=True),
    )
    ids = np.arange(100352, dtype=np.int32)
    pe.prefill("request", ids, {"max_tokens": 1})
    saved = pe._pending["request"].ids
    assert isinstance(saved, np.ndarray) and saved.dtype == np.int32
    assert queue[0].chunk_checkpoints == [32768, 65536, 98304]
    ids.fill(0)
    assert saved.tolist() == queue[0].ids


def test_loopback_long_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPINFER_PD_SECRET", "local-prompt-transport-fixture")
    monkeypatch.delenv("DEEPINFER_API_KEY", raising=False)

    async def exercise() -> None:
        p = Config(
            backend="fixture",
            role="prefill",
            port=free_port(),
            kv_port=free_port(),
            dp=1,
            ep=1,
            max_model_len=139264,
            timeout=15,
            drain_timeout=3,
        )
        proxy = replace(p, role="proxy", port=free_port(), prefill_only=True, prefill_url=f"http://127.0.0.1:{p.port}")
        connections = []

        async def record_peer(response: httpx.Response) -> None:
            if response.request.url.path == "/internal/generate":
                assert response.http_version == "HTTP/1.1"
                connections.append(response.extensions["network_stream"].get_extra_info("client_addr"))

        async with live(p), live(proxy) as (client, app):
            app.state.service.backend.client.event_hooks["response"].append(record_peer)
            model = (await client.get("/v1/models")).json()["data"][0]["id"]
            prefix = [42] * 98304
            for suffix, hit in ((1, 0), (2, len(prefix))):
                response = await client.post(TEXT, json={"model": model, "prompt": [*prefix, suffix], "max_tokens": 1})
                assert response.status_code == 200
                usage = response.json()["usage"]
                assert usage["prompt_tokens"] == len(prefix) + 1
                assert usage["prompt_tokens_details"]["cached_tokens"] == hit
            # Closing the P generator at the first NDJSON line must leave its
            # socket ready for the next request on the same local TCP port.
            assert len(connections) == 2 and connections[0] and connections[0] == connections[1]

    asyncio.run(exercise())


def test_peer_rejects_trailing_packets_and_truncation() -> None:
    async def exercise() -> None:
        remote = Remote(Config(role="proxy", backend="fixture"))
        job = Job("request", [1], {"max_tokens": 1})
        end = Packet(job.id, [123], "length", 1).line()
        partial = Packet(job.id, [123], prompt_len=1).line()
        for body in (b"", partial, end + end, end + partial, end + b"junk\n"):
            transport = httpx.MockTransport(lambda _: httpx.Response(200, content=body))
            async with httpx.AsyncClient(transport=transport) as remote.client, aclosing(remote._call("prefill", 0, job)) as stream:
                with pytest.raises(ServiceError) as failure:
                    await anext(stream)
                assert failure.value.status_code == 502 and failure.value.code == "peer_error"

    asyncio.run(exercise())


def test_decode_cancels_immediately_and_keeps_nonterminal_streaming() -> None:
    class PausedPeer(httpx.AsyncByteStream):
        closed = False
        resumed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield Packet("decode", [100], prompt_len=1).line()
            self.resumed = True
            await asyncio.Future()

        async def aclose(self) -> None:
            self.closed = True

    async def exercise() -> None:
        peer = PausedPeer()
        transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=peer))
        remote = Remote(Config(role="proxy", backend="fixture"))
        job = Job("decode", [], {"max_tokens": 20}, handoff=b"ticket")
        async with httpx.AsyncClient(transport=transport) as remote.client, aclosing(remote._call("decode", 0, job)) as stream:
            first = await asyncio.wait_for(anext(stream), 2)
            assert first.tokens == [100] and not peer.resumed and not peer.closed
        assert peer.closed and not peer.resumed

    asyncio.run(exercise())

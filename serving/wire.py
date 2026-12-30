"""Typed internal messages. Never unpickle network data."""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from array import array
from dataclasses import dataclass, field
from typing import Self, TypedDict

import numpy as np
from numpy.typing import NDArray

from .errors import ServiceError

PACK_THRESHOLD = 4096


def encode(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def decode(data: str) -> bytes:
    return base64.b64decode(data, validate=True)


def _id_view(data: str, limit: int) -> NDArray[np.int32]:
    inflater = zlib.decompressobj()
    try:
        raw = inflater.decompress(decode(data), limit * 4 + 1)
    except zlib.error as exc:
        raise ValueError("Invalid compressed token IDs") from exc
    if len(raw) > limit * 4 or len(raw) % 4 or not inflater.eof or inflater.unused_data:
        raise ValueError("Invalid prompt size or encoding")
    return np.frombuffer(raw, "<i4")


def unpack_ids(data: str, limit: int) -> list[int]:
    return _id_view(data, limit).tolist()


def _compress_ids(ids: list[int] | array[int], local: bool) -> str:
    # Keep the identical zlib / base64 envelope for older peers. On loopback
    # highly variable IDs often cost more to compress than to transmit. Sample
    # only a small prefix and preserve compression for repetitive prompts.
    raw = memoryview(np.asarray(ids, dtype="<i4")).cast("B")
    level = 1
    if local and len(ids) >= PACK_THRESHOLD and len(zlib.compress(raw[:4096], 1)) > 2048:
        level = 0
    return encode(zlib.compress(raw, level))


class RemoteJob(TypedDict):
    id: str
    tokens: str
    params: dict
    images: list[str]
    handoff: str


@dataclass(frozen=True, slots=True)
class Release:
    ticket_id: str


@dataclass(slots=True)
class Job:
    id: str
    ids: list[int] | array[int]
    params: dict
    images: list[bytes] = field(default_factory=list)
    sizes: list[tuple[int, int]] = field(default_factory=list)
    handoff: bytes = b""

    @property
    def bytes(self) -> int:
        return 256 + 36 * len(self.ids) + sum(map(len, self.images)) + len(self.handoff) + len(json.dumps(self.params))

    @property
    def image_digest(self) -> str:
        if not self.images:
            return ""
        return hashlib.sha256(b"".join(hashlib.sha256(x).digest() for x in self.images)).hexdigest()

    def remote(self, *, local: bool = False) -> RemoteJob:
        return {
            "id": self.id,
            "tokens": _compress_ids(self.ids, local),
            "params": self.params,
            "images": [encode(img) for img in self.images],
            "handoff": encode(self.handoff),
        }

    @classmethod
    def parse(cls, data: RemoteJob, limit: int, *, compact: bool = False) -> Self:
        from .codec import image_size

        images = [decode(x) for x in data["images"]]
        if len(images) > 16:
            raise ValueError("Too many images")
        sizes = [image_size(x) for x in images]
        values = _id_view(data["tokens"], limit)
        if values.size and (values.min() < 0 or values.max() > 0x10FFFF):
            raise ValueError("Invalid token ID")
        ids: list[int] | array[int]
        if compact and values.size >= PACK_THRESHOLD:
            # Native-endian storage for the rank's local multiprocessing
            # queue. The network representation is always little-endian.
            ids = array("i")
            ids.frombytes(memoryview(values.astype(np.int32, copy=False)).cast("B"))
        else:
            ids = values.tolist()
        return cls(data["id"], ids, data["params"], images, sizes, decode(data["handoff"]))


@dataclass(slots=True)
class Packet:
    id: str
    tokens: list[int] = field(default_factory=list)
    finish: str = ""
    prompt_len: int = 0
    cached: int = 0
    handoff: bytes = b""
    error: tuple[int, str, str] | None = None
    scores: list[tuple[float, list[int], list[float]]] = field(default_factory=list)
    prompt_scores: list[float] = field(default_factory=list)

    @property
    def terminal(self) -> bool:
        return bool(self.finish or self.handoff or self.error)

    def check(self) -> Self:
        if self.error:
            raise ServiceError(*self.error)
        if self.finish and self.finish not in {"stop", "length"}:
            raise ServiceError(502, "Unexpected engine termination", "engine_error")
        return self

    def line(self) -> bytes:
        data = [self.id, self.tokens, self.finish, self.prompt_len, self.cached, encode(self.handoff), self.error]
        if self.scores or self.prompt_scores:
            data.extend((self.scores, self.prompt_scores))
        return json.dumps(data, separators=(",", ":"), allow_nan=False).encode() + b"\n"

    @classmethod
    def parse(cls, line: str | bytes) -> Self:
        rid, tokens, finish, n, cached, handoff, error, *extra = json.loads(line)
        packet = cls(rid, tokens, finish, n, cached, decode(handoff), error)
        if extra:
            scores, packet.prompt_scores = extra
            packet.scores = [(value, ids, values) for value, ids, values in scores]
            if len(packet.scores) != (1 if packet.handoff else len(packet.tokens)):
                raise ValueError("Inconsistent token logprob count")
        return packet

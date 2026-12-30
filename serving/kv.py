"""Rank-local, immutable block cache for DeepInfer's uint8 KV and SWA tensors.

Only the engine thread populates accelerator cache entries. The optional
direct transport uses a separate device stream for immutable packet buffers.
No pickled objects, pointers or physical block numbers cross the wire.
"""

from __future__ import annotations

import hashlib
import secrets
import struct
import threading
import weakref
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .kv_shared import SharedKV


def _hash(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _component(value: str | bytes) -> bytes:
    return _hash(value.encode() if isinstance(value, str) else value)


@dataclass(frozen=True, slots=True)
class Prefix:
    """Each key commits to every earlier token, block length and model identity."""

    length: int
    keys: tuple[bytes, ...]

    @property
    def state_key(self) -> bytes:
        return b"S" + self.keys[-1][1:]


# The generation changes on insert, including after eviction and reinsertion.
# Retain metadata only while a prompt is executing, so active requests do not
# keep evicted payloads alive outside of the configured Host budget.
HostRows = tuple[tuple[bytes, int], ...]


@dataclass(slots=True)
class PrefixMatch:
    kv_matched_tokens: int
    hit_tokens: int
    blocks: Any
    state: Any
    checkpoints: list[int]
    host_rows: HostRows = ()


class _DeviceRef:
    """A lease on an immutable D row, with no tensor or device action on this thread."""

    __slots__ = ("_store", "key", "size")

    def __init__(self, store: KVStore, key: bytes, item: _Item) -> None:
        self.key = key
        self.size = item.size
        self._store = weakref.ref(store)
        item.pins += 1
        if item.pins == 1:
            store._device.protect(key)
            store._stats["device_pinned_bytes"] += self.size

    def __len__(self) -> int:
        return self.size

    def release(self) -> None:
        store = self._store()
        if store is None or not self.size:
            return
        with store._lock:
            item = store._device.items[self.key]
            item.pins -= 1
            if not item.pins:
                store._device.unprotect(self.key)
                store._stats["device_pinned_bytes"] -= self.size
            self.size = 0
            # Drop this temporary reference while eviction is still locked.
            # A network callback must never be the last tensor owner.
            del item

    def __del__(self) -> None:
        self.release()


DecodeRow = bytes | _DeviceRef
DecodeRows = tuple[list[DecodeRow], DecodeRow]


def _physical_keys(prefix: Prefix, digests: list[bytes]) -> list[bytes]:
    return [k[:1] + b"D" + digest for k, digest in zip((*prefix.keys, prefix.state_key), digests, strict=True)]


class VerifiedRows(list[DecodeRow]):
    """Host result with authenticated physical IDs for D's optional hot tier.

    Cache keys differ from P's semantic prefix keys. D can reuse an HBM
    copy only when every byte matches the current manifest. DeviceRows
    additionally holds separately owned packet views until consumption.
    """

    def __init__(self, rows: list[DecodeRow], state: DecodeRow, prefix: Prefix, digests: list[bytes]) -> None:
        super().__init__(rows)
        self.sources = (*rows, state)
        self.device_keys = _physical_keys(prefix, digests)


@dataclass(slots=True)
class _Item:
    data: Any
    size: int
    digest: bytes | None = None
    generation: int = 0
    pins: int = 0
    direct_id: bytes | None = None


def _identical(blocks: Any, state: Any, old: list[_Item | None]) -> list[bool]:
    """Compare cached physical bytes on the device, copy only equality flags.

    A matching logical prefix never authorizes reuse by itself. Work in
    bounded runs so comparison does not allocate another full prompt.
    """
    if not any(old) or not hasattr(blocks, "shape"):
        return [False] * len(old)
    import torch

    slots = [i for i, item in enumerate(old[:-1]) if item is not None]
    flags = []
    step = max(1, (8 << 20) // blocks.shape[1])
    for begin in range(0, len(slots), step):
        indices = slots[begin : begin + step]
        prior = torch.stack([old[i].data for i in indices])
        if indices[-1] - indices[0] + 1 == len(indices):
            current = blocks[indices[0] : indices[-1] + 1]
        else:
            current = blocks.index_select(0, torch.tensor(indices, dtype=torch.int64, device=blocks.device))
        flags.append(torch.eq(prior, current).all(dim=1))
    if old[-1] is not None:
        slots.append(len(old) - 1)
        flags.append(torch.eq(old[-1].data, state).all().reshape(1))
    matches = [False] * len(old)
    if flags:
        for i, same in zip(slots, torch.cat(flags).tolist(), strict=True):
            matches[i] = bool(same)
    return matches


class _Pool:
    """One LRU with additional limits on state bytes and short tails."""

    def __init__(self, budget: int, max_tails: int, state_fraction: float) -> None:
        self.budget = budget
        self.state_budget = int(budget * state_fraction)
        self.max_tails = max_tails
        self.items: dict[bytes, _Item] = {}
        self.evictable: OrderedDict[bytes, None] = OrderedDict()
        self.states: OrderedDict[bytes, None] = OrderedDict()
        self.tails: OrderedDict[bytes, None] = OrderedDict()
        self.size = self.state_size = 0
        self.state_count = self.tail_count = 0
        self.evictions = 0

    def protect(self, key: bytes) -> None:
        # Keeping only unleased keys on eviction lists avoids a scan over a
        # long pinned prefix for each new row. Accounting still includes it.
        self.evictable.pop(key)
        self.states.pop(key, None)
        self.tails.pop(key, None)

    def unprotect(self, key: bytes) -> None:
        self.evictable[key] = None
        if key[:1] == b"S":
            self.states[key] = None
        if key[:1] == b"T":
            self.tails[key] = None

    def get(self, key: bytes) -> _Item | None:
        item = self.items.get(key)
        if item is not None and not item.pins:
            self.evictable.move_to_end(key)
            if key in self.states:
                self.states.move_to_end(key)
            if key in self.tails:
                self.tails.move_to_end(key)
        return item

    def pop(self, key: bytes) -> _Item:
        self.evictable.pop(key)
        item = self.items.pop(key)
        self.size -= item.size
        if key in self.states:
            self.states.pop(key)
            self.state_size -= item.size
            self.state_count -= 1
        if key in self.tails:
            self.tails.pop(key)
            self.tail_count -= 1
        return item

    def fits(self, key: bytes, size: int) -> bool:
        if key[:1] == b"T" and self.max_tails == 0:
            return False
        return size <= (self.state_budget if key[:1] == b"S" else self.budget)

    def put(self, key: bytes, item: _Item) -> list[tuple[bytes, _Item]]:
        if key in self.items:
            if self.items[key].pins:
                return [(key, item)]
            self.pop(key)
        if not self.fits(key, item.size):
            return [(key, item)]
        self.size += item.size
        self.items[key] = item
        self.unprotect(key)
        if key[:1] == b"S":
            self.state_size += item.size
            self.state_count += 1
        if key[:1] == b"T":
            self.tail_count += 1
        evicted = []
        for group, excess in (
            (self.tails, lambda: self.tail_count > self.max_tails),
            (self.states, lambda: self.state_size > self.state_budget),
            (self.evictable, lambda: self.size > self.budget),
        ):
            while excess():
                # A D fetch may depend on this row as its only local copy.
                # The newly inserted item is unpinned, so admission always
                # has a bounded fallback even if all old items are leased.
                oldest = next(iter(group))
                evicted.append((oldest, self.pop(oldest)))
                self.evictions += 1
        return evicted


def _is_tensor(data: Any) -> bool:
    return hasattr(data, "detach") and hasattr(data, "device")


def _host(data: Any) -> bytes:
    if isinstance(data, bytes):
        return data
    if _is_tensor(data):
        data = data.detach().contiguous().cpu().numpy()
    view = memoryview(data)
    if view.itemsize != 1 or view.ndim != 1 or view.format != "B":
        raise ValueError("expected uint8 vector")
    return view.tobytes()


def _rows(data: Any) -> list[bytes]:
    if _is_tensor(data):
        data = data.detach().contiguous().cpu().numpy()
    return [_host(row) for row in data]


def _width(data: Any) -> int:
    if isinstance(data, (bytes, _DeviceRef)):
        return len(data)
    if _is_tensor(data):
        if str(data.dtype) != "torch.uint8" or data.ndim != 1:
            raise ValueError("expected torch.uint8 vector")
        return data.numel()
    view = memoryview(data)
    if view.itemsize != 1 or view.ndim != 1 or view.format != "B":
        raise ValueError("expected uint8 vector")
    return view.nbytes


def dimensions(prefix: Prefix, blocks: Any, state: Any) -> tuple[int, int]:
    if len(blocks) != len(prefix.keys):
        raise ValueError("KV block count differs from the token count")
    block_bytes, state_bytes = _width(blocks[0]), _width(state)
    if not block_bytes or not state_bytes:
        raise ValueError("empty block or state")
    if _is_tensor(blocks) or isinstance(blocks, np.ndarray):
        if blocks.ndim != 2:
            raise ValueError("expected KV matrix")
    elif any(_width(row) != block_bytes for row in blocks):
        raise ValueError("inconsistent KV block lengths")
    return block_bytes, state_bytes


class KVStore:
    """Use a separate store for each rank, model revision, KV layout and trust domain.

    Only the engine thread writes the optional accelerator tier. A D network
    worker can pin immutable entries while an earlier result is consumed.
    """

    class _PrefixRows(list[Any]):
        """Only P match() may mark rows as candidates for a packed device copy."""

        __slots__ = ("keys", "owner")

        def __init__(self, store: KVStore, keys: tuple[bytes, ...], rows: list[Any]) -> None:
            super().__init__(rows)
            self.owner = weakref.ref(store)
            self.keys = keys

    def __init__(
        self,
        namespace: str,
        block_size: int = 128,
        device_bytes: int = 0,
        host_bytes: int = 2 << 30,
        checkpoint_tokens: int = 32768,
        *,
        device: str = "cuda:0",
        max_tails: int = 64,
        state_fraction: float = 0.5,
    ) -> None:
        import os

        if not namespace or block_size <= 0 or min(host_bytes, device_bytes, max_tails) < 0:
            raise ValueError("invalid KV namespace, block size or capacity")
        if checkpoint_tokens < 0 or checkpoint_tokens % block_size:
            raise ValueError("checkpoint_tokens must be 0 or a multiple of block_size")
        if not 0 < state_fraction <= 1:
            raise ValueError("invalid KV state budget fraction")
        self.namespace = namespace
        self.block_size = block_size
        self.device = device
        self.checkpoint_tokens = checkpoint_tokens
        self._base = b"DeepInfer-KV-1" + _component(namespace) + struct.pack("<I", block_size)
        self._host = _Pool(host_bytes, max_tails, state_fraction)
        self._device = _Pool(device_bytes, max_tails, state_fraction)
        self._stats: Counter[str] = Counter(
            device_hit_bytes=0, device_pinned_bytes=0, device_promoted_bytes=0, gathered_rows=0, gather_saved_rows=0, gather_fallbacks=0
        )
        self._lock = threading.RLock()
        self._layout: tuple[int, int] | None = None
        self._generation = 0
        self.shared: SharedKV | None = None
        # A single optional, additional per-rank HBM allocation. It cannot
        # serve a match by itself or keep the original per-row tensors alive.
        hot_mb = int(os.getenv("DEEPINFER_KV_HOT_PREFIX_MB", "0"))
        if not 0 <= hot_mb <= 256:
            raise ValueError("DEEPINFER_KV_HOT_PREFIX_MB must be in 0..256")
        self._hot_limit = (hot_mb << 20) if device_bytes else 0
        self._hot_pack = None
        self._hot_sources: tuple[Any, ...] = ()
        self._hot_context = None
        self._hot_version = None
        # One bounded memo of semantic keys. No prompt bytes, row references,
        # or state are retained here. A hit only skips repeating the hash chain.
        self._hot_keys: tuple[bytes, bytes, tuple[bytes, ...]] | None = None
        if self._hot_limit:
            self._stats.update(hot_prefix_hits=0, hot_prefix_builds=0, hot_prefix_bytes=0, hot_prefix_bypasses=0, hot_key_rows=0)

    def publish_shared(self, prefix: Prefix, rows: list[DecodeRow], state: DecodeRow) -> None:
        if self.shared is None:
            return
        # No D2H just for publication. Leases and mixed snapshots stay local.
        snapshot = (*rows, state)
        if all(type(x) is bytes for x in snapshot):
            self.shared.submit(prefix, snapshot)

    def prefix(self, token_ids: Any, image_digest: str | bytes = "") -> Prefix:
        tokens = np.asarray(token_ids)
        if tokens.ndim != 1 or not tokens.size or tokens.dtype.kind not in "iu":
            raise ValueError("expected a non-empty array of token IDs")
        if tokens.min() < 0 or tokens.max() > 0xFFFFFFFF:
            raise ValueError("invalid token ID")
        # The fingerprint and the hash chain must observe the same bytes
        # even if a caller later edits the input buffer.
        values = np.array(tokens, dtype="<u4", copy=True) if self._hot_limit else np.ascontiguousarray(tokens, dtype="<u4")
        raw = memoryview(values).cast("B")
        grain = self.block_size * 4
        previous = _hash(self._base + _component(image_digest))
        keys = []
        # A long shared prompt usually ends at a periodic checkpoint. Verify
        # every input byte in one SHA-256 call and bind the namespace, image
        # digest and block count before reusing the earlier chain. Physical
        # rows, generations and exact state are still checked by match().
        step = self.checkpoint_tokens
        n = (len(tokens) // step) * (step // self.block_size) if self._hot_limit and step else 0
        memo = None
        if 16 <= n <= 8192:
            digest = hashlib.sha256(raw[: n * grain]).digest()
            cached = self._hot_keys
            if cached and cached[0] == previous and cached[1] == digest and len(cached[2]) == n:
                keys.extend(cached[2])
                previous = keys[-1][1:]
                with self._lock:
                    self._stats["hot_key_rows"] += n
            else:
                memo = previous, digest
        for start in range(len(keys) * grain, len(raw), grain):
            chunk = raw[start : start + grain]
            previous = _hash(previous + chunk)
            keys.append((b"B" if len(chunk) == grain else b"T") + previous)
        if memo:
            self._hot_keys = (*memo, tuple(keys[:n]))
        return Prefix(len(tokens), tuple(keys))

    def check_layout(self, block_bytes: int, state_bytes: int) -> None:
        with self._lock:
            if self._layout is None:
                self._layout = (block_bytes, state_bytes)
            elif self._layout != (block_bytes, state_bytes):
                raise ValueError("KV layout changed inside a namespace")

    def _put_host(self, key: bytes, data: bytes, generation: int) -> None:
        with self._lock:
            if key not in self._device.items:
                self._host.put(key, _Item(data, len(data), generation=generation))

    def _host_rows(self, prefix: Prefix, count: int) -> HostRows:
        """Called under the cache lock only for a restored or freshly saved prefix."""
        if self._device.budget or not self._host.budget:
            return ()
        rows = []
        for key in prefix.keys[:count]:
            item = self._host.items.get(key)
            if item is None or key[:1] != b"B" or not isinstance(item.data, bytes):
                return ()
            rows.append((key, item.generation))
        return tuple(rows)

    def gather_prefix(self, source: HostRows, length: int) -> tuple[bytes, ...]:
        """Acquire strong, immutable refs before asking the device for the suffix.

        A semantic key alone is not proof of physical identity. Any eviction
        or intervening rewrite makes the full active block table authoritative.
        """
        count = (length + self.block_size - 1) // self.block_size
        with self._lock:
            rows = []
            if 0 < len(source) < count and not self._device.budget:
                for key, generation in source:
                    item = self._host.items.get(key)
                    if item is None or item.generation != generation:
                        rows.clear()
                        break
                    rows.append(item.data)
            self._stats.update(
                gathered_rows=count - len(rows),
                gather_saved_rows=len(rows),
                gather_fallbacks=int(bool(source) and not rows),
                reused_host_rows=len(rows),
            )
            return tuple(rows)

    def export_host(self, prefix: Prefix, blocks: Any, reused_tokens: int) -> list[bytes]:
        """Freeze a complete matrix, accepting a reuse hint from byte-based probes.

        For device snapshots only gather_prefix() has proof of which Host
        generation was restored. Never substitute another request's live
        row based on the semantic key and a token count alone.
        """
        if not 0 <= reused_tokens <= prefix.length or reused_tokens % self.block_size:
            raise ValueError("invalid restored KV length")
        rows = []
        with self._lock:
            limit = reused_tokens // self.block_size if isinstance(blocks, (list, tuple)) else 0
            for key in prefix.keys[:limit]:
                item = self._host.get(key)
                current = blocks[len(rows)]
                if item is None or not isinstance(current, bytes) or item.data != current:
                    break
                rows.append(item.data)
            self._stats["reused_host_rows"] += len(rows)
        rows.extend(_rows(blocks[len(rows) :]))
        return rows

    def can_retain_state(self, size: int) -> bool:
        return max(self._host.state_budget, self._device.state_budget, self.shared.limit if self.shared else 0) >= size

    def manifest(self, prefix: Prefix, payloads: tuple[bytes, ...]) -> bytes:
        """Memoize physical digests only for the same immutable staging objects."""
        with self._lock:
            items = [self._host.items.get(k) for k in (*prefix.keys, prefix.state_key)]
        result = []
        for item, row in zip(items, payloads, strict=True):
            if item is not None and item.data is row:
                # Concurrent readers may compute the same digest harmlessly.
                if item.digest is None:
                    item.digest = _hash(row)
                result.append(item.digest)
            else:
                result.append(_hash(row))
        return b"".join(result)

    def commit_host(
        self,
        prefix: Prefix,
        blocks: list[DecodeRow],
        state: DecodeRow,
        digests: list[bytes] | None = None,
        *,
        track_host: bool = False,
    ) -> HostRows | None:
        """Publish after complete transfer verification; keep strong refs during eviction."""
        self.check_layout(*dimensions(prefix, blocks, state))
        self.publish_shared(prefix, blocks, state)
        if not self._host.budget:
            return () if track_host else None
        with self._lock:
            self._generation += 1
            for i, (key, data) in enumerate(zip((*prefix.keys, prefix.state_key), (*blocks, state), strict=True)):
                if isinstance(data, _DeviceRef):
                    continue
                if key not in self._device.items:
                    old = self._host.get(key)
                    if key[:1] != b"S" and old is not None and old.data == data:
                        continue
                    self._host.put(key, _Item(data, len(data), None if digests is None else digests[i], self._generation))
            return self._host_rows(prefix, prefix.length // self.block_size) if track_host else None

    def local_rows(self, prefix: Prefix, digests: list[bytes], *, device_hits: bool = False) -> list[DecodeRow | None]:
        """Use authenticated HBM IDs if no immutable matching host copy survives."""
        with self._lock:
            rows = [self._host.get(key) for key in (*prefix.keys, prefix.state_key)]
        local: list[DecodeRow | None] = [
            item.data if item is not None and (item.digest or _hash(item.data)) == expected else None
            for item, expected in zip(rows, digests, strict=True)
        ]
        if device_hits and self._device.budget:
            keys = _physical_keys(prefix, digests)
            with self._lock:
                for i, (key, source) in enumerate(zip(keys, local, strict=True)):
                    if source is None and key in self._device.items:
                        item = self._device.get(key)
                        local[i] = _DeviceRef(self, key, item)
        if self.shared:
            missing = self.shared.missing([digest for digest, row in zip(digests, local, strict=True) if row is None])
            local = [missing.get(digest) if row is None else row for digest, row in zip(digests, local, strict=True)]
        return local

    def _save_device(self, prefix: Prefix, blocks: Any, state: Any, *, direct: bool = False) -> bytes:
        """Publish a consistent snapshot. Semantic keys alone never authorize reuse.

        Preserve an unchanged row's generation so earlier checkpoints stay
        valid. A changed row must invalidate older states. The direct path
        also names each immutable physical version for the receiving peer.
        """
        keys = (*prefix.keys, prefix.state_key)
        with self._lock:
            old = [self._device.get(k) for k in keys]
            self._generation += 1
            generation = self._generation
        same = _identical(blocks, state, old)
        ids = []
        for i, key in enumerate(keys):
            item = old[i] if same[i] else None
            is_state = i == len(prefix.keys)
            row = state if is_state else blocks[i]
            size = row.numel()
            marker = item.direct_id if item is not None else None
            if direct:
                marker = marker or secrets.token_bytes(32)
                ids.append(marker)
            if item is not None and not is_state:
                item.direct_id = marker
                continue
            if not self._device.fits(key, size):
                # A spill is optional. Direct transport always reads from its
                # own independent device snapshot, including oversized states.
                if self._device.budget and self._host.fits(key, size):
                    backup = _host(row)
                    with self._lock:
                        prior = self._host.get(key)
                        if not is_state and prior is not None and prior.data == backup:
                            continue
                    self._put_host(key, backup, generation)
                continue
            # No cached row may retain the entire gather allocation. A state
            # can reuse unchanged storage but its generation must be renewed.
            copy = item.data if item is not None else row.detach().contiguous().clone()
            with self._lock:
                if key in self._host.items:
                    self._host.pop(key)
                evicted = self._device.put(key, _Item(copy, size, generation=generation, direct_id=marker))
            for dropped, victim in evicted:
                if self._host.fits(dropped, victim.size):
                    self._put_host(dropped, _host(victim.data), victim.generation)
        return b"".join(ids)

    def save(
        self,
        token_ids: Any,
        blocks: Any,
        state: Any,
        image_digest: str | bytes = "",
        *,
        reused_tokens: int = 0,
        track_host: bool = False,
    ) -> HostRows | None:
        """Save an aligned checkpoint or a full prompt, including a partial last row."""
        prefix = self.prefix(token_ids, image_digest)
        dims = dimensions(prefix, blocks, state)
        self.check_layout(*dims)
        if self._device.budget and _is_tensor(blocks) and _is_tensor(state):
            self._save_device(prefix, blocks, state)
        elif self._host.budget or self.shared:
            return self.commit_host(prefix, self.export_host(prefix, blocks, reused_tokens), _host(state), track_host=track_host)
        return () if track_host else None

    def _decode_tensors(self, blocks: VerifiedRows) -> tuple[Any, Any]:
        """Resolve authenticated D leases only on the engine stream."""
        with self._lock:
            hot = [self._device.get(key) for key in blocks.device_keys]
            for source, key, item in zip(blocks.sources, blocks.device_keys, hot, strict=True):
                if isinstance(source, _DeviceRef) and (
                    source._store() is not self or not source.size or source.key != key or not item or not item.pins
                ):
                    raise ValueError("Invalid, stale or foreign KV device lease")
            self._stats["device_hit_bytes"] += sum(item.size for item in hot if item is not None)
        data = [item.data if item is not None else row for item, row in zip(hot, blocks.sources, strict=True)]
        rows, tail = self._materialize(data[:-1], data[-1])
        present = [item is not None for item in hot]
        del data, hot
        for i, (key, hit) in enumerate(zip(blocks.device_keys, present, strict=True)):
            if hit:
                continue
            size = len(blocks.sources[i])
            if not self._device.fits(key, size):
                continue
            data = (tail if i == len(blocks) else rows[i]).detach().clone()
            with self._lock:
                self._device.put(key, _Item(data, size))
                if key in self._device.items:
                    self._stats["device_promoted_bytes"] += size
        return rows, tail

    def as_tensors(self, blocks: list[Any], state: Any) -> tuple[Any, Any]:
        """Materialize an independent, contiguous copy on the current engine stream."""
        if (
            self._device.budget
            and isinstance(blocks, VerifiedRows)
            and len(blocks) + 1 == len(blocks.sources)
            and all(row is original for row, original in zip((*blocks, state), blocks.sources, strict=True))
        ):
            return self._decode_tensors(blocks)
        if self._hot_limit and (packed := self._packed_prefix(blocks)) is not None:
            # Public callers may mutate both tensors immediately.
            return packed.clone(), self._state_tensor(state)
        return self._materialize(blocks, state)

    def restore_prefix(self, hit: PrefixMatch, *, borrow_state: bool = False) -> tuple[Any, Any]:
        """P engine only. Consume the rows immediately, read-only, on this stream.

        The caller must have reserved active slots. borrow_state is only for
        engines that copy this exact state directly into an exclusive slot.
        Public materialization and the default state still own their copies.
        """
        if not self._hot_limit:
            return self.as_tensors(hit.blocks, hit.state)
        if (packed := self._packed_prefix(hit.blocks)) is not None:
            if borrow_state and _is_tensor(hit.state) and hit.state.device == packed.device:
                return packed, hit.state
            return packed, self._state_tensor(hit.state)
        return self._materialize(hit.blocks, hit.state)

    def record_restore(self, contiguous: bool, match_us: int, restore_us: int) -> None:
        """Successful P restores only. Timings cover host work and dispatch, without extra syncs."""
        with self._lock:
            self._stats["restore_contiguous" if contiguous else "restore_scattered"] += 1
            self._stats["restore_match_us"] += match_us
            self._stats["restore_dispatch_us"] += restore_us

    def _packed_prefix(self, blocks: list[Any]) -> Any:
        """Cache at most one exact, immutable set of P rows on one engine stream."""
        if not isinstance(blocks, self._PrefixRows) or blocks.owner() is not self:
            return None
        import torch

        n = len(blocks)
        with self._lock:
            size = n * self._layout[0] if self._layout else 0
            if (
                n < 2
                or n != len(blocks.keys)
                or not 0 < size <= self._hot_limit
                or not all(
                    (item := self._device.items.get(key)) is not None and item.data is row
                    for key, row in zip(blocks.keys, blocks, strict=True)
                )
            ):
                # Evictions, host/mixed restores and edited deferred lists
                # must still materialize the exact rows originally selected.
                self._stats["hot_prefix_bypasses"] += 1
                return None
        device = blocks[0].device
        if device != torch.device(self.device):
            with self._lock:
                self._stats["hot_prefix_bypasses"] += 1
            return None
        stream = None if device.type == "cpu" else getattr(torch, device.type).current_stream(device)
        context = device, stream
        # The pool never edits a stored row in-place. Changed physical bytes
        # create a new tensor even when the logical key is identical. Test
        # identity via weak references so allocator address reuse is harmless.
        if (
            self._hot_pack is not None
            and self._hot_context == context
            and self._hot_version == self._hot_pack._version
            and len(self._hot_sources) == n
            and all(ref() is row for ref, row in zip(self._hot_sources, blocks, strict=True))
        ):
            with self._lock:
                self._stats["hot_prefix_hits"] += 1
            return self._hot_pack
        # Evict before building to avoid retaining two full packed buffers.
        self._hot_pack = self._hot_context = self._hot_version = None
        self._hot_sources = ()
        with self._lock:
            self._stats["hot_prefix_bytes"] = 0
        # Track version changes even when called under engine inference_mode.
        # An accidental write to a borrowed matrix invalidates its next use.
        with torch.inference_mode(False):
            packed = torch.stack(blocks)
        self._hot_sources = tuple(weakref.ref(row) for row in blocks)
        self._hot_pack, self._hot_version, self._hot_context = packed, packed._version, context
        with self._lock:
            self._stats["hot_prefix_bytes"] = size
            self._stats["hot_prefix_builds"] += 1
        return packed

    def _state_tensor(self, data: Any) -> Any:
        import torch

        if _is_tensor(data):
            return data.to(self.device, copy=True)
        return torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy()).to(self.device)

    def _materialize(self, blocks: list[Any], state: Any) -> tuple[Any, Any]:
        import torch

        def host_rows(data: list[bytes]) -> Any:
            # stack copies immutable inputs directly into one writable matrix,
            # avoiding a second request-sized buffer from bytes.join + copy.
            cpu = np.stack([np.frombuffer(row, dtype=np.uint8) for row in data])
            return torch.from_numpy(cpu).to(self.device)

        if all(isinstance(block, bytes) for block in blocks):
            rows = host_rows(blocks)
        elif all(_is_tensor(block) for block in blocks):
            rows = torch.stack(blocks).to(self.device)
        else:
            rows = torch.empty((len(blocks), _width(blocks[0])), dtype=torch.uint8, device=self.device)
            start = 0
            while start < len(blocks):
                end = start + 1
                on_device = _is_tensor(blocks[start])
                while end < len(blocks) and _is_tensor(blocks[end]) == on_device:
                    end += 1
                run = blocks[start:end]
                if on_device:
                    rows[start:end].copy_(torch.stack(run))
                else:
                    rows[start:end].copy_(host_rows(run))
                start = end
        return rows, self._state_tensor(state)

    def match(
        self, token_ids: Any, image_digest: str | bytes = "", *, as_tensors: bool = False, defer: bool = False, replay_tokens: int = 1
    ) -> PrefixMatch:
        """P-side reuse requires contiguous complete rows AND an exact state snapshot.

        Leave at least one prompt token for the P engine to sample. Compact
        YoCo needs its entire consumer window recomputed on every request.
        Apply that bound before probing either local or shared snapshots. A longer
        contiguous KV match without state becomes a new checkpoint this round.
        With defer=True, keep immutable source references and let the engine
        call as_tensors only after it has successfully reserved active slots.
        """
        if defer and as_tensors:
            raise ValueError("choose deferred or immediate tensor materialization")
        if type(replay_tokens) is not int or replay_tokens < 1:
            raise ValueError("At least one prompt token must be replayed")
        prefix = self.prefix(token_ids, image_digest)
        grain = self.block_size
        max_rows = max(0, prefix.length - replay_tokens) // grain
        blocks = []
        newest = [0]
        state = None
        n = 0
        with self._lock:
            for key in prefix.keys[:max_rows]:
                item = self._device.get(key) or self._host.get(key)
                if item is None:
                    break
                blocks.append(item.data)
                newest.append(max(newest[-1], item.generation))
            for n in range(len(blocks), 0, -1):
                key = b"S" + prefix.keys[n - 1][1:]
                item = self._device.get(key) or self._host.get(key)
                # An older state cannot be reused with a changed or reinserted
                # row even if the original token IDs still match exactly.
                if item is not None and item.generation >= newest[n]:
                    state = item.data
                    break
            if state is None:
                n = 0
            matched, hit = len(blocks) * grain, n * grain
            host_rows = self._host_rows(prefix, n) if defer and hit else ()
            state_bytes = self._layout[1] if self._layout else 1
        if self.shared and n < max_rows:
            shared_hit = self.shared.restore(prefix.keys[:max_rows], n, self._layout)
            if shared_hit:
                # Exact state and rows travel together. A local generation
                # with the same semantic keys is not a substitute.
                blocks, state = shared_hit
                self.check_layout(len(blocks[0]), len(state))
                n = len(blocks)
                hit = n * grain
                matched = max(matched, hit)
                host_rows = ()
        with self._lock:
            self._stats.update(requests=1, prompt_tokens=prefix.length, kv_matched_tokens=matched, hit_tokens=hit)
            if not self.can_retain_state(state_bytes):
                # No complete snapshot will fit. Avoid expensive intermediate
                # captures and extra chunk boundaries in this configuration.
                return PrefixMatch(matched, 0, None, None, [])
        step = self.checkpoint_tokens
        checkpoints = set(range((hit // step + 1) * step, prefix.length, step)) if step else set()
        if matched > hit:
            checkpoints.add(matched)
        if hit:
            blocks = blocks[:n]
            if self._hot_limit and (defer or as_tensors):
                blocks = self._PrefixRows(self, prefix.keys[:n], blocks)
            if as_tensors:
                blocks, state = self.as_tensors(blocks, state)
            elif not defer:
                blocks, state = _rows(blocks), _host(state)
        else:
            blocks = None
        return PrefixMatch(matched, hit, blocks, state, sorted(checkpoints), host_rows)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                **self._stats,
                **(self.shared.stats() if self.shared else {}),
                "host_bytes": self._host.size,
                "device_bytes": self._device.size,
                "states": self._host.state_count + self._device.state_count,
                "tails": self._host.tail_count + self._device.tail_count,
                "evictions": self._host.evictions + self._device.evictions,
            }

"""Bounded CPU tokenization cache, independent of KV matching.

Never splice cached IDs at arbitrary character offsets. For the exact reference
tokenizer a role token is an isolated added token. LF before a letter is also a
hard cut (digit/CJK split, then punctuation/whitespace split, then ByteLevel).
Never apply those rules to another tokenizer revision.
"""

from __future__ import annotations

import hashlib
import re
import threading
from array import array
from collections import OrderedDict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tokenizers import Tokenizer

TOKENIZER_SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
CUT = re.compile(r"<｜(?:User|Assistant|System|end▁of▁sentence)｜>|\n(?=[a-zA-Z一-龥])")


class TokenCache:
    def __init__(self, tokenizer: Tokenizer, budget: int, known: bool) -> None:
        self.tokenizer = tokenizer
        self.budget = budget
        self.known = known
        self.lock = threading.Lock()
        self.cache: OrderedDict[bytes, array[int]] = OrderedDict()
        self.used = 0
        self.hits = 0

    def encode(self, text: str) -> list[int]:
        if len(text) < 4096 or self.budget <= 0:
            return self.tokenizer.encode(text, add_special_tokens=False).ids
        breaks = []
        start = 0
        if self.known:
            for m in CUT.finditer(text):
                if m.end() - start >= 4096:
                    start = m.end()
                    breaks.append(start)
        if start < len(text):
            breaks.append(len(text))
        tokens: list[int] = []
        start = 0
        for end in breaks:
            piece = text[start:end]
            start = end
            key = hashlib.sha256(piece.encode()).digest()
            with self.lock:
                cached = self.cache.get(key)
                if cached is not None:
                    self.cache.move_to_end(key)
                    self.hits += len(cached)
            if cached is not None:
                tokens.extend(cached)
                continue
            ids = self.tokenizer.encode(piece, add_special_tokens=False).ids
            tokens.extend(ids)
            item = array("I", ids)
            size = len(item) * item.itemsize + 256
            if size > self.budget:
                continue
            with self.lock:
                if key in self.cache:
                    continue
                while self.used + size > self.budget:
                    _, old = self.cache.popitem(last=False)
                    self.used -= len(old) * old.itemsize + 256
                self.cache[key] = item
                self.used += size
        return tokens

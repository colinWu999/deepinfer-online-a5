"""The reference V4.1 template plus incremental decoding and tool dispatch."""

from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import io
import json
import os
import re
import secrets
import uuid
from array import array
from pathlib import Path
from typing import TypedDict

import numpy as np
from jsonschema import Draft202012Validator, SchemaError, ValidationError
from PIL import Image
from tokenizers import Tokenizer, decoders

from .config import Config
from .errors import ServiceError
from .prefix import TOKENIZER_SHA256, TokenCache
from .vendor import v41
from .wire import PACK_THRESHOLD, Job, Packet

CALLS = "<｜DSML｜ calls>"
CLOSE = "</think>"


def image_size(raw: bytes) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as im:
            if im.width * im.height > 16_777_216 or getattr(im, "is_animated", False):
                raise ValueError("Image exceeds pixel budget or is animated")
            size = im.size
            im.verify()
            return size
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ServiceError(400, "Invalid or oversized image (16 MP maximum)") from exc


def image_input(record: dict[str, str]) -> tuple[bytes, tuple[int, int]]:
    url = record.get("url", "")
    header, _, data = url.partition(",")
    if not re.fullmatch("data:image/(png|jpeg|webp);base64", header, flags=re.I):
        raise ServiceError(400, "Only base64 image data URLs are accepted")
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ServiceError(400, "Invalid base64 image") from exc
    return raw, image_size(raw)


def validate_schema(schema: object) -> dict:
    if not isinstance(schema, dict) or len(json.dumps(schema)) > 65536:
        raise ServiceError(400, "Expected a JSON Schema object of at most 64 KiB")

    def walk(item: object, depth: int = 0) -> None:
        if depth > 48:
            raise ServiceError(400, "Schema nesting limit exceeded")
        if isinstance(item, dict):
            for key, val in item.items():
                if key in ("$id", "$dynamicRef", "$recursiveRef") or (key == "$ref" and not str(val).startswith("#/")):
                    raise ServiceError(400, "Only local fragment references are supported")
                walk(val, depth + 1)
        elif isinstance(item, list):
            for val in item:
                walk(val, depth + 1)

    walk(schema)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ServiceError(400, "Invalid JSON Schema") from exc
    return schema


class Grammar(TypedDict, total=False):
    schema_type: str
    schema: str
    trigger_token_ids: list[int]


def constraint(body: dict, messages: list[dict]) -> tuple[dict[str, dict], bool, Grammar | None]:
    choice = body.get("tool_choice", "auto")
    tools = copy.deepcopy(body.get("tools") or []) if choice != "none" else []
    if isinstance(choice, dict):
        name = choice["function"]["name"]
        tools = [t for t in tools if t["function"]["name"] == name]
    required = choice == "required" or isinstance(choice, dict)
    if not tools and required:
        raise ServiceError(400, "Required function missing")
    if len(tools) > 128:
        raise ServiceError(400, "At most 128 functions")
    definitions = {}
    for t in tools:
        fn = t["function"]
        if not re.fullmatch(r"[\w.-]{1,128}", fn["name"]) or fn["name"] in definitions:
            raise ServiceError(400, "Invalid or duplicate function name")
        validate_schema(fn.setdefault("parameters", {"type": "object", "properties": {}}))
        definitions[fn["name"]] = fn

    fmt = body.get("response_format") or {"type": "text"}
    kind = fmt["type"]
    if tools and kind != "text":
        raise ServiceError(400, "Cannot combine response_format and tools")
    schema = None
    if kind == "json_schema":
        schema = validate_schema(fmt["json_schema"]["schema"])
    elif kind == "json_object":
        schema = {"type": "object", "additionalProperties": True}
    elif kind not in ("text", "regex", "ebnf"):
        raise ServiceError(400, "Unsupported response_format")
    # For forced calls the grammar constrains the *complete* name/argument object.
    # The caller sees the usual function tool_call, never the internal envelope.
    if required:
        variants = [
            {
                "type": "object",
                "properties": {"name": {"type": "string", "enum": [name]}, "arguments": fn["parameters"]},
                "required": ["name", "arguments"],
                "additionalProperties": False,
            }
            for name, fn in definitions.items()
        ]
        schema = variants[0] if len(variants) == 1 else {"anyOf": variants}
    if tools or schema:
        if messages and messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        if messages:
            if schema:
                messages[0]["response_format"] = schema
            if tools and required:
                messages[0]["content"] = (
                    (messages[0].get("content") or "")
                    + "\nChoose one function. Return only the JSON object with name and arguments.\n"
                    + json.dumps(tools, ensure_ascii=False)
                )
            elif tools:
                messages[0]["tools"] = tools
    grammar: Grammar | None = None
    if schema:
        grammar = {"schema_type": "json", "schema": json.dumps(schema, ensure_ascii=False)}
    elif kind in ("regex", "ebnf"):
        if not isinstance(fmt.get(kind), str) or not 0 < len(fmt[kind]) <= 65536:
            raise ServiceError(400, "Invalid output constraint")
        grammar = {"schema_type": kind, "schema": fmt[kind]}
    if grammar and len(grammar["schema"]) > 131072:
        raise ServiceError(400, "Combined output grammar exceeds 128 KiB")
    return definitions, required, grammar


class Codec:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.tokenizer: Tokenizer | None = None
        self.eos = -1
        if cfg.backend == "native":
            path = Path(cfg.model_dir) / "tokenizer.json"
            self.tokenizer = Tokenizer.from_file(str(path))
            self.cache = TokenCache(
                self.tokenizer, cfg.tokenizer_cache_mb << 20, hashlib.sha256(path.read_bytes()).hexdigest() == TOKENIZER_SHA256
            )
            self.eos = self.tokenizer.token_to_id(v41.eos_token)
            if self.eos is None or self.tokenizer.token_to_id(CLOSE) is None:
                raise ValueError("Expected a DeepSeek V4.1 tokenizer")
            self.vocab = self.tokenizer.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        if not self.tokenizer:
            return list(map(ord, text))
        return self.cache.encode(text)

    def prepare(self, rid: str, body: dict) -> tuple[Job, Decoder]:
        try:
            return self._prepare(rid, body)
        except (KeyError, AssertionError, TypeError, ValueError, NotImplementedError, IndexError, AttributeError, RecursionError) as exc:
            raise ServiceError(400, "Invalid prompt, messages or generation settings") from exc

    def _prepare(self, rid: str, body: dict) -> tuple[Job, Decoder]:
        messages = copy.deepcopy(body.get("messages") or [])
        thinking = (
            bool(messages)
            and (body.get("thinking") or {}).get("type", "enabled" if body.get("reasoning_effort") else "disabled") == "enabled"
        )
        for m in messages:
            if m["role"] == "developer":
                m["role"] = "system"
            if m["role"] != "user" and isinstance(m.get("content"), list):
                if any(x.get("type") != "text" for x in m["content"]):
                    raise ServiceError(400, "Images must be in user messages")
                m["content"] = "\n".join(x["text"] for x in m["content"])
        defs, required, grammar = constraint(body, messages)
        images, sizes = [], []
        if messages:
            effort = body.get("reasoning_effort")
            effort = {"medium": 65, "minimal": 25, "xhigh": 100}.get(effort, effort)
            prompt, media = v41.encode_messages(
                messages, "thinking" if thinking else "chat", reasoning_effort=effort, return_multi_modal_data=True
            )
            if len(media["images"]) > 16:
                raise ServiceError(400, "At most 16 images")
            for record in media["images"]:
                raw, size = image_input(record)
                images.append(raw)
                sizes.append(size)
            ids = self.encode(prompt)
        else:
            prompt = body["prompt"]
            ids = prompt if isinstance(prompt, (list, array)) else self.encode(prompt)
        # Long text produced by our tokenizer is already strictly integral.
        # Never cast an unvalidated caller-provided Python list before checking
        # types: a float, True or overflowing ID must not become a valid token.
        if len(ids) >= PACK_THRESHOLD and self.cfg.routed and (messages or isinstance(body.get("prompt"), str)):
            ids = array("i", ids)
        upper = getattr(self, "vocab", 0x110000)
        image_id = self.tokenizer.token_to_id(v41.IMAGE_PLACEHOLDER) if self.tokenizer else None
        if isinstance(ids, array):
            if not ids or ids.typecode != "i" or ids.itemsize != 4:
                raise ServiceError(400, "Invalid token buffer")
            view = np.asarray(ids)
            invalid = view.min() < 0 or view.max() >= upper
            placeholders = np.count_nonzero(view == image_id) if image_id is not None else 0
        else:
            invalid = not ids or any(type(i) is not int or i < 0 or i >= upper for i in ids)
            placeholders = ids.count(image_id) if image_id is not None else 0
        if invalid:
            raise ServiceError(400, "Empty prompt or invalid token IDs")
        if self.tokenizer and placeholders != len(images):
            raise ServiceError(400, "Image token count mismatch")
        if sum(w * h for w, h in sizes) > 48 * 1024 * 1024:
            raise ServiceError(400, "Total image pixel limit exceeded")
        limit = body.get("max_tokens", 512)
        if limit < 1 or len(ids) + limit > self.cfg.max_model_len:
            raise ServiceError(
                400, f"Prompt ({len(ids)}) plus output ({limit}) exceeds context {self.cfg.max_model_len}", "context_length_exceeded"
            )
        if grammar and thinking:
            grammar["trigger_token_ids"] = self.encode(CLOSE)
        params = {
            "temperature": body.get("temperature", 1.0),
            "top_p": body.get("top_p", 1.0),
            "top_k": body.get("top_k", -1),
            "max_tokens": limit,
            "seq_seed": body["seed"] if body.get("seed") is not None else secrets.randbits(63),
            "so_args": grammar,
        }
        stop = body.get("stop") or []
        stop = [stop] if isinstance(stop, str) else stop
        if body.get("logprobs"):
            if self.cfg.backend != "native" or stop or thinking or defs or grammar:
                raise ServiceError(400, "logprobs require plain native generation")
            params.update(logprobs=True, top_logprobs=body.get("top_logprobs", 0))
            if body.get("prompt_logprobs"):
                if messages or not isinstance(body["prompt"], str) or len(ids) > 32768:
                    raise ServiceError(400, "Scored echo requires a text prompt of at most 32768 tokens")
                if self.cfg.role == "normal" and (
                    os.getenv("DEEPINFER_NORMAL_YOCO") == "1" or os.getenv("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "off") != "off"
                ):
                    raise ServiceError(400, "Scored echo requires DEEPINFER_NORMAL_YOCO=0 and DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=off")
                params["prompt_logprobs"] = True
        if len(stop) > 16 or any(not s or len(s) > 4096 for s in stop):
            raise ServiceError(400, "Invalid stop sequence")
        decoder = Decoder(self, thinking, defs, required, stop, bool(messages))
        if params.get("prompt_logprobs"):
            decoder.scored_prompt = (body["prompt"], ids)
        return Job(rid, ids, params, images, sizes), decoder


class Decoder:
    """Hold back only ambiguous suffixes. A stop string can span several MTP steps."""

    def __init__(self, codec: Codec, thinking: bool, functions: dict[str, dict], required: bool, stop: list[str], chat: bool) -> None:
        self.codec = codec
        self.stream = decoders.DecodeStream(skip_special_tokens=False) if codec.tokenizer else None
        self.thinking = thinking
        self.functions = functions
        self.required = required
        self.chat = chat
        self.stop = stop
        self.pending = ""
        self.tool: list[str] = []
        self.count = 0
        self.reasoning_count = 0
        self.finished = False
        self.force_json = required
        self.stop_sequence: str | None = None
        self.reported = False
        self.scored_prompt: tuple[str, list[int]] | None = None

    def _call(self, name: str, args: object) -> dict:
        fn = self.functions.get(name)
        if fn is None or not isinstance(args, dict):
            raise ValueError("Unknown function or invalid arguments")
        if self.required or fn.get("strict"):
            Draft202012Validator(fn["parameters"]).validate(args)
        return {
            "id": "call_" + uuid.uuid4().hex[:24],
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False, allow_nan=False)},
        }

    def _tools(self) -> list[dict]:
        try:
            raw = "".join(self.tool)
            if self.force_json:
                obj = json.loads(raw)
                return [self._call(obj["name"], obj["arguments"])]
            parsed = v41.parse_message_from_completion_text("\n\n" + raw.strip() + v41.eos_token, "chat")
            return [self._call(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in parsed["tool_calls"]]
        except (ValueError, KeyError, AssertionError, ValidationError, TypeError, RecursionError, LookupError) as exc:
            raise ServiceError(502, "Model returned malformed or schema-invalid tool calls", "invalid_tool_call") from exc

    def _consume(self, text: str, final: bool = False) -> list[dict]:
        events = []
        if self.tool:
            self.tool.append(text)
            return events
        self.pending += text
        while self.pending:
            markers = list(self.stop)
            if self.thinking:
                markers.append(CLOSE)
            elif self.required:
                self.tool.append(self.pending)
                self.pending = ""
                break
            elif self.functions:
                markers.append(CALLS)
            key = "reasoning_content" if self.thinking else "content"
            matches = [(self.pending.index(m), m) for m in markers if m in self.pending]
            if matches:
                idx, marker = min(matches)
                if idx:
                    events.append({key: self.pending[:idx]})
                self.pending = self.pending[idx + len(marker) :]
                if marker in self.stop:
                    self.stop_sequence = marker
                    self.finished = True
                    self.pending = ""
                    break
                if marker == CLOSE:
                    self.thinking = False
                    continue
                self.tool.extend((marker, self.pending))
                self.pending = ""
                break
            keep = 0
            if not final:
                for m in markers:
                    for n in range(min(len(self.pending), len(m) - 1), keep, -1):
                        if self.pending.endswith(m[:n]):
                            keep = n
                            break
            if len(self.pending) > keep:
                events.append({key: self.pending[: len(self.pending) - keep]})
                self.pending = self.pending[len(self.pending) - keep :]
            break
        return events

    def feed(self, packet: Packet, *, early_delta: bool = False) -> list[dict]:
        # Preserve the entire first visible packet and all terminal packets.
        # For a plain OpenAI stream the remaining fragments would otherwise
        # traverse three async generators individually before the same join.
        if (
            early_delta
            and self.reported
            and not packet.terminal
            and not self.finished
            and not self.stop
            and not self.pending
            and not self.thinking
            and not self.functions
            and not self.required
            and not self.tool
            and self.scored_prompt is None
            and not packet.scores
            and not packet.prompt_scores
            and self.codec.eos not in packet.tokens
        ):
            # BPE code points can span packets. Always advance the same
            # DecodeStream for *every* token, including invisible pieces.
            if self.stream:
                step = self.stream.step
                tokenizer = self.codec.tokenizer
                text = "".join(step(tokenizer, token) or "" for token in packet.tokens)
            else:
                text = "".join(map(chr, packet.tokens))
            self.count += len(packet.tokens)
            return [{"content": text}] if text else []
        events = []
        finish = packet.finish
        if self.scored_prompt is not None:
            prompt, prompt_ids = self.scored_prompt
            if len(packet.prompt_scores) != len(prompt_ids) - 1 or packet.cached:
                raise ServiceError(502, "Incomplete prompt scores", "engine_error")
            scores = []
            for token, value in zip(prompt_ids, [None, *packet.prompt_scores], strict=True):
                item = self._score(token, value)
                item["top_logprobs"] = []
                scores.append(item)
            events.append({"content": prompt, "logprobs": scores})
            self.scored_prompt = None
        for index, token in enumerate(packet.tokens):
            self.count += 1
            if token == self.codec.eos:
                finish = "stop"
                break
            if self.thinking:
                self.reasoning_count += 1
            piece = self.stream.step(self.codec.tokenizer, token) if self.stream else chr(token)
            emitted = self._consume(piece) if piece else []
            if packet.scores:
                value, ids, values = packet.scores[index]
                item = self._score(token, value)
                item["top_logprobs"] = [self._score(t, v) for t, v in zip(ids, values, strict=True)]
                if not emitted:
                    emitted = [{"content": ""}]
                emitted[0]["logprobs"] = [item]
            events.extend(emitted)
            if self.finished:
                finish = "stop"
                break
        if finish:
            events.extend(self._consume("", final=True))
            if (self.tool or self.required) and finish != "length":
                calls = self._tools()
                if not calls:
                    raise ServiceError(502, "Empty tool call", "invalid_tool_call")
                events.append({"tool_calls": calls})
                finish = "tool_calls"
            usage = {
                "prompt_tokens": packet.prompt_len,
                "completion_tokens": self.count,
                "total_tokens": packet.prompt_len + self.count,
                "prompt_tokens_details": {"cached_tokens": packet.cached},
                "completion_tokens_details": {"reasoning_tokens": self.reasoning_count},
            }
            events.append({"finish_reason": finish, "usage": usage})
            if self.stop_sequence:
                events[-1]["stop_sequence"] = self.stop_sequence
            self.finished = True
        if events and not self.reported:
            events[0]["prompt_tokens"] = packet.prompt_len
            self.reported = True
        return events

    def _score(self, token: int, value: float | None) -> dict:
        # ByteLevel BPE can split a single CJK character across token boundaries.
        # Preserve raw bytes even when the one-token display string has U+FFFD.
        tok = self.codec.tokenizer
        text = tok.decode([token], skip_special_tokens=False)
        piece = tok.id_to_token(token) or ""
        raw = bytes(BYTE_MAP[c] for c in piece) if piece and all(c in BYTE_MAP for c in piece) else text.encode()
        return {"token": text, "bytes": list(raw), "logprob": float(value) if value is not None else None}


def _byte_map() -> dict[str, int]:
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    return {**{chr(i): i for i in direct}, **{chr(256 + j): b for j, b in enumerate(sorted(set(range(256)) - set(direct)))}}


BYTE_MAP = _byte_map()

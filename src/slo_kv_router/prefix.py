from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence


def stable_prefix_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use stable system/context messages, falling back to all but the final turn."""
    stable = [m for m in messages if m.get("role") in {"system", "developer"}]
    if not stable and len(messages) > 1:
        stable = list(messages[:-1])
    return stable


class PrefixFingerprinter:
    def __init__(
        self,
        min_prefix_tokens: int,
        fingerprint_tokens: int,
        encode_messages: Callable[[Sequence[dict[str, Any]]], Sequence[int]] | None = None,
    ):
        self.min_prefix_tokens = min_prefix_tokens
        self.fingerprint_tokens = fingerprint_tokens
        self.encode_messages = encode_messages

    @property
    def mode(self) -> str:
        return "chat_template_token_ids" if self.encode_messages else "utf8_fallback"

    def count_tokens(self, messages: Sequence[dict[str, Any]]) -> int:
        if self.encode_messages:
            return len(self.encode_messages(messages))
        return len(json.dumps(list(messages), ensure_ascii=False, sort_keys=True).encode("utf-8"))

    def fingerprint(self, messages: Sequence[dict[str, Any]]) -> tuple[str | None, int]:
        stable = stable_prefix_messages(messages)
        if self.encode_messages:
            token_ids = list(self.encode_messages(stable))
            count = len(token_ids)
            if count < self.min_prefix_tokens:
                return None, count
            payload = b"".join(int(i).to_bytes(8, "big", signed=True) for i in token_ids[: self.fingerprint_tokens])
        else:
            # Explicit bring-up fallback. Formal Qwen evaluation must configure the model tokenizer.
            units = json.dumps(stable, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            count = len(units)
            if count < self.min_prefix_tokens:
                return None, count
            payload = units[: self.fingerprint_tokens]
        return hashlib.sha256(payload).hexdigest(), count


def load_chat_template_encoder(tokenizer_path: str) -> Callable[[Sequence[dict[str, Any]]], Sequence[int]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, trust_remote_code=False)

    def encode(messages: Sequence[dict[str, Any]]) -> Sequence[int]:
        if not messages:
            return []
        return tokenizer.apply_chat_template(
            list(messages), tokenize=True, add_generation_prompt=False, return_tensors=None
        )

    return encode


def rendezvous_order(prefix_hash: str, worker_ids: Sequence[str]) -> list[str]:
    def score(worker_id: str) -> int:
        data = f"{prefix_hash}\0{worker_id}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(data).digest(), "big")
    return sorted(worker_ids, key=score, reverse=True)


@dataclass
class AffinityEntry:
    last_routed_ts: float
    hits_seen: int = 1


class AffinityTable:
    def __init__(self, ttl_s: float):
        self.ttl_s = ttl_s
        self._entries: dict[tuple[str, str], AffinityEntry] = {}

    def record(self, prefix_hash: str | None, worker_id: str, now: float | None = None) -> None:
        if not prefix_hash:
            return
        now = time.monotonic() if now is None else now
        key = (prefix_hash, worker_id)
        entry = self._entries.get(key)
        self._entries[key] = AffinityEntry(now, 1 if entry is None else entry.hits_seen + 1)

    def score(self, prefix_hash: str | None, worker_id: str, now: float | None = None) -> float:
        if not prefix_hash:
            return 0.0
        now = time.monotonic() if now is None else now
        entry = self._entries.get((prefix_hash, worker_id))
        if entry is None:
            return 0.0
        age = max(0.0, now - entry.last_routed_ts)
        if age >= self.ttl_s:
            self._entries.pop((prefix_hash, worker_id), None)
            return 0.0
        recency = 1.0 - age / self.ttl_s
        confidence = 1.0 - math.exp(-entry.hits_seen / 3.0)
        return recency * confidence

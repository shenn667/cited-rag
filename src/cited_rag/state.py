"""Persistent state for cited-rag: score, rejection memory, circuit breaker.

State is stored per-index as ``<index_path>.state.json`` (atomic write,
0600 perms, 0700 dirs, umask 0077 during write). No secrets/PII: only hashes,
scores, counters, and normalized fingerprints.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from typing import Any

STATE_SUFFIX = ".state.json"
STATE_VERSION = "1"


@contextmanager
def _umask_0077():
    old = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(old)


def state_path_for(index_path: str) -> str:
    return index_path + STATE_SUFFIX


def default_state() -> dict[str, Any]:
    return {
        "version": STATE_VERSION,
        "score_last": None,
        "score_best": None,
        "rejected_chunk_hashes": [],  # diff_hash SHA-256 hex strings
        "last_refusal_fingerprint": None,
        "last_refusal_was_blocked": False,
        "last_refusal_reason": None,
    }


def _atomic_write_json(path: str, data: dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    with _umask_0077():
        os.makedirs(parent, mode=0o700, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=parent, prefix=".tmp-state-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise


def load_state(index_path: str) -> dict[str, Any]:
    path = state_path_for(index_path)
    state = default_state()
    if not os.path.exists(path):
        return state
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            # Merge conservatively; keep known keys.
            for k in state:
                if k in data:
                    state[k] = data[k]
            # Preserve any extra additive fields.
            for k, v in data.items():
                if k not in state:
                    state[k] = v
    except (OSError, ValueError, TypeError):
        # Corrupt state is non-fatal: start fresh but do not crash ask.
        return default_state()
    # Normalize types
    if not isinstance(state.get("rejected_chunk_hashes"), list):
        state["rejected_chunk_hashes"] = []
    state["rejected_chunk_hashes"] = [
        h for h in state["rejected_chunk_hashes"] if isinstance(h, str) and h
    ]
    return state


def save_state(index_path: str, state: dict[str, Any]) -> None:
    path = state_path_for(index_path)
    _atomic_write_json(path, state)


def diff_hash(text: str) -> str:
    """Canonical SHA-256 hex for chunk/content rejection memory."""
    normalized = " ".join((text or "").split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def refusal_fingerprint(source: str, check: str = "refusal", detail: str = "") -> str:
    """Canonical SHA-256 fingerprint: source/check/detail[:200]."""
    src = " ".join((source or "").strip().lower().split())
    chk = " ".join((check or "").strip().lower().split()) or "refusal"
    det = " ".join((detail or "").strip().split())[:200]
    payload = f"{src}\n{chk}\n{det}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_progress_score(passed: bool, n_failures: int = 0) -> float:
    """Continuous score: 1.0 if PASS else 1/(1+n_failures)."""
    if passed:
        return 1.0
    n = max(1, int(n_failures))
    return 1.0 / (1.0 + float(n))


def compute_score(refused: bool, fidelity: float, citations: list, n_failures: int) -> float:
    """Backward-compatible wrapper around compute_progress_score."""
    has_citations = bool(citations)
    passed = (not refused) and float(fidelity) >= 0.5 and has_citations
    return compute_progress_score(passed, n_failures)


def update_progress_scores(state: dict[str, Any], score: float) -> dict[str, Any]:
    """Persist last/best score (flow patron)."""
    s = round(float(score), 6)
    state["score_last"] = s
    best = state.get("score_best")
    if best is None or float(s) > float(best):
        state["score_best"] = s
    return state


def update_score(state: dict[str, Any], score: float) -> dict[str, Any]:
    """Backward-compatible alias."""
    return update_progress_scores(state, score)


def add_rejected_hashes(state: dict[str, Any], hashes: list[str]) -> dict[str, Any]:
    existing = set(state.get("rejected_chunk_hashes") or [])
    for h in hashes:
        if isinstance(h, str) and h:
            existing.add(h)
    state["rejected_chunk_hashes"] = sorted(existing)
    return state


def is_hash_rejected(state: dict[str, Any], h: str) -> bool:
    return h in set(state.get("rejected_chunk_hashes") or [])

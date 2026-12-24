"""Extractive answer generation with exact citations + refusal gate.

Every affirmative sentence is a verbatim phrase from a retrieved chunk,
followed by ``[file:L1-L2]`` with the chunk's exact line offsets.
``fidelity`` = fraction of answer sentences found verbatim in their cited
chunk (1.0 by construction). Refusal ("Insufficient evidence") fires when
``max_score < min_score`` or fidelity < 0.5, carries zero citations, and
exits 0 (nominal outcome, not an error).

V2 additions: continuous score, rejection memory for low-fidelity chunks,
and circuit-breaker metadata. Additive fields preserve backward compat.
"""
from __future__ import annotations

import re

from .state import compute_score, diff_hash
from .tokenize import normalize, tokenize

FIDELITY_THRESHOLD = 0.5
REFUSAL_TEXT = "Insufficient evidence"
BLOCKED_TEXT = "BLOCKED"
IDENTICAL_FAILURE_LOOP = "IDENTICAL_FAILURE_LOOP"
CITATION_RE = re.compile(r"\[([^\[\]\r\n]+):L(\d+)-L(\d+)\]")
_CITATION_ESCAPES = str.maketrans({"%": "%25", "[": "%5B", "]": "%5D", "\r": "%0D", "\n": "%0A"})

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'“”‘’(\[]?[A-Z0-9])")


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    """Split chunk text into candidate verbatim sentences.

    Non-heading blocks are joined with spaces first so sentences wrapped
    across source lines stay whole; headings are dropped (titles, not claims).
    """
    blocks = [
        b.strip()
        for b in text.split("\n")
        if b.strip() and not b.lstrip().startswith("#")
    ]
    if not blocks:
        return []
    parts = _SENT_SPLIT_RE.split(" ".join(blocks))
    return [p.strip() for p in parts if p.strip()]


def format_citation(chunk: dict) -> str:
    """Keep the marker on one line and escape its delimiters in the path.

    Percent-decode the first ``CITATION_RE`` group once to recover the filename.
    Structured JSON citations retain the original path.
    """
    filename = chunk["file"].translate(_CITATION_ESCAPES)
    return f"[{filename}:L{chunk['start_line']}-L{chunk['end_line']}]"


def compute_fidelity(sentences: list[str], chunks: list[dict]) -> float:
    """Fraction of answer sentences found verbatim in their cited chunk.

    Comparison is whitespace-insensitive (source line-wraps are joins, not
    edits), so wrapped sentences still verify against exact line offsets.
    """
    if not sentences:
        return 0.0
    normalized = [_collapse_ws(normalize(c["text"])) for c in chunks]
    supported = 0
    for sent in sentences:
        needle = _collapse_ws(normalize(sent))
        if needle and any(needle in body for body in normalized):
            supported += 1
    return supported / len(sentences)


def select_sentences(query: str, hits: list[dict], max_sentences: int = 3) -> list[tuple[str, dict]]:
    """Pick verbatim query-relevant sentences from ranked hits.

    Returns ``(sentence, chunk)`` pairs, chunk-rank ordered, deduped.
    Falls back to each hit's first sentence so an answer is never empty
    when evidence exists.
    """
    query_terms = set(tokenize(query))
    picked: list[tuple[str, dict]] = []
    seen: set[str] = set()
    fallback: list[tuple[str, dict]] = []
    for hit in hits:
        chunk = hit["chunk"]
        sentences = split_sentences(chunk["text"])
        first_body = next(
            (s for s in sentences if not s.lstrip().startswith("#")), None
        )
        if first_body and first_body not in seen:
            fallback.append((first_body, chunk))
        for sent in sentences:
            if sent.lstrip().startswith("#"):
                continue  # headings are titles, not claims
            key = normalize(sent)
            if key in seen or len(picked) >= max_sentences:
                continue
            if query_terms and not (set(tokenize(sent)) & query_terms):
                continue
            seen.add(key)
            picked.append((sent, chunk))
        if len(picked) >= max_sentences:
            break
    if not picked:
        for sent, chunk in fallback[:max_sentences]:
            if normalize(sent) not in seen:
                seen.add(normalize(sent))
                picked.append((sent, chunk))
    return picked[:max_sentences]


def _count_failures(*, refused: bool, fidelity: float, citations: list, reason: str | None) -> int:
    failures = 0
    if refused:
        failures += 1
    if reason:
        failures += 1
    if float(fidelity) < FIDELITY_THRESHOLD:
        failures += 1
    if not citations:
        failures += 1
    return max(1, failures)


def _rejected_hashes_from_hits(hits: list[dict]) -> list[str]:
    hashes: list[str] = []
    for h in hits:
        ch = h.get("chunk") or {}
        text = ch.get("text", "")
        if text:
            hashes.append(diff_hash(text))
    return hashes


def generate_answer(
    query: str, hits: list[dict], min_score: float = 0.35
) -> dict:
    """Build the answer payload (refused or cited)."""
    max_score = max((h["score"] for h in hits), default=0.0)
    if not hits or max_score < min_score:
        n_failures = _count_failures(refused=True, fidelity=0.0, citations=[], reason="insufficient_evidence")
        score = compute_score(True, 0.0, [], n_failures)
        return {
            "answer": [],
            "citations": [],
            "fidelity": 0.0,
            "max_score": max_score,
            "refused": True,
            "refusal_reason": "insufficient_evidence",
            "n_failures": n_failures,
            "score": round(score, 6),
            "rejected_chunk_hashes": _rejected_hashes_from_hits(hits),
        }
    pairs = select_sentences(query, hits)
    sentences = [s for s, _ in pairs]
    chunks = [c for _, c in pairs]
    fidelity = compute_fidelity(sentences, chunks)
    if fidelity < FIDELITY_THRESHOLD or not sentences:
        n_failures = _count_failures(
            refused=True,
            fidelity=fidelity,
            citations=[],
            reason="low_fidelity" if fidelity < FIDELITY_THRESHOLD else "no_sentences",
        )
        score = compute_score(True, fidelity, [], n_failures)
        return {
            "answer": [],
            "citations": [],
            "fidelity": round(float(fidelity), 4),
            "max_score": round(max_score, 4),
            "refused": True,
            "refusal_reason": "low_fidelity" if fidelity < FIDELITY_THRESHOLD else "no_sentences",
            "n_failures": n_failures,
            "score": round(score, 6),
            "rejected_chunk_hashes": _rejected_hashes_from_hits(hits),
        }
    citations = [
        {
            "file": chunk["file"],
            "start_line": chunk["start_line"],
            "end_line": chunk["end_line"],
            "score": round(hit_score_for(hits, chunk), 4),
        }
        for (_, chunk) in pairs
    ]
    n_failures = 0
    score = compute_score(False, fidelity, citations, n_failures)
    return {
        "answer": sentences,
        "citations": citations,
        "fidelity": round(fidelity, 4),
        "max_score": round(max_score, 4),
        "refused": False,
        "refusal_reason": None,
        "n_failures": n_failures,
        "score": round(score, 6),
        "rejected_chunk_hashes": [],
    }


def hit_score_for(hits: list[dict], chunk: dict) -> float:
    for hit in hits:
        if hit["chunk"] is chunk or hit["chunk"] == chunk:
            return hit["score"]
    return 0.0


def format_text(result: dict, k: int, min_score: float) -> str:
    if result.get("blocked"):
        return (
            f"{BLOCKED_TEXT}: {IDENTICAL_FAILURE_LOOP} "
            f"(fingerprint={result.get('refusal_fingerprint', '')[:12]})"
        )
    if result["refused"]:
        extra = ""
        if result.get("score") is not None:
            extra += f" score={result['score']:.2f}"
        if result.get("score_last") is not None:
            extra += f" score_last={result['score_last']:.2f}"
        if result.get("score_best") is not None:
            extra += f" score_best={result['score_best']:.2f}"
        return (
            f"{REFUSAL_TEXT} (max_score={result['max_score']:.2f} "
            f"< min-score={min_score:.2f}, k={k}).{extra}"
        )
    lines = []
    # Re-associate sentences with citations in order.
    for sent, cite in zip(result["answer"], result["citations"]):
        lines.append(f"{sent} {format_citation(cite)}")
    total = len(result["answer"])
    supported = round(result["fidelity"] * total)
    score_bits = ""
    if result.get("score") is not None:
        score_bits += f" | score={result['score']:.2f}"
    if result.get("score_last") is not None:
        score_bits += f" | score_last={result['score_last']:.2f}"
    if result.get("score_best") is not None:
        score_bits += f" | score_best={result['score_best']:.2f}"
    lines.append(
        f"Fidelity: {result['fidelity']:.2f} ({supported}/{total} supported) "
        f"| max_score={result['max_score']:.2f} | k={k}{score_bits}"
    )
    return "\n".join(lines)


def format_json_payload(result: dict) -> dict:
    if result.get("blocked"):
        payload = {
            "answer": BLOCKED_TEXT,
            "citations": [],
            "fidelity": 0.0,
            "max_score": float(result.get("max_score", 0.0)),
            "refused": True,
            "blocked": True,
            "reason": IDENTICAL_FAILURE_LOOP,
            "refusal_fingerprint": result.get("refusal_fingerprint"),
        }
    elif result["refused"]:
        payload = {
            "answer": REFUSAL_TEXT,
            "citations": [],
            "fidelity": float(result.get("fidelity", 0.0)),
            "max_score": result["max_score"],
            "refused": True,
        }
    else:
        payload = {
            "answer": result["answer"],
            "citations": result["citations"],
            "fidelity": result["fidelity"],
            "max_score": result["max_score"],
            "refused": False,
        }
    # Additive V2 fields
    for k in ("score", "score_last", "score_best", "n_failures", "refusal_reason", "blocked", "reason", "refusal_fingerprint"):
        if k in result and k not in payload:
            payload[k] = result[k]
    # Always include score fields when present
    for k in ("score", "score_last", "score_best"):
        if k in result:
            payload[k] = result[k]
    return payload

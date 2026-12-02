"""V2: continuous score, rejection memory, circuit breaker, snapshot/restore."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys

from cited_rag.generate import BLOCKED_TEXT, IDENTICAL_FAILURE_LOOP, REFUSAL_TEXT
from cited_rag.index import index_corpus, load_index
from cited_rag.state import (
    compute_score,
    diff_hash,
    load_state,
    refusal_fingerprint,
    save_state,
    state_path_for,
    update_score,
)

PYBIN = sys.executable


def _run_cli(*args, cwd=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.abspath("src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    p = subprocess.run(
        [PYBIN, "-m", "cited_rag.cli", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )
    return p


def test_score_persistence_last_best(tmp_path):
    idx = str(tmp_path / "idx.json")
    st = load_state(idx)
    update_score(st, 0.5)
    save_state(idx, st)
    st2 = load_state(idx)
    assert st2["score_last"] == 0.5
    assert st2["score_best"] == 0.5
    update_score(st2, 0.25)
    save_state(idx, st2)
    st3 = load_state(idx)
    assert st3["score_last"] == 0.25
    assert st3["score_best"] == 0.5
    mode = stat.S_IMODE(os.stat(state_path_for(idx)).st_mode)
    assert mode == 0o600


def test_compute_score_pass_and_fail():
    assert compute_score(False, 1.0, [{"file": "a"}], 0) == 1.0
    assert compute_score(True, 0.0, [], 1) == 0.5
    assert compute_score(False, 0.4, [], 2) == 1 / 3


def test_rejection_memory_excludes_chunks(tmp_path, corpus_dir):
    idx = str(tmp_path / "index.json")
    index_corpus(corpus_dir, idx)
    # Force rejection memory by injecting hashes for all chunks.
    data = load_index(idx)
    st = load_state(idx)
    hashes = [diff_hash(ch["text"]) for ch in data["chunks"]]
    st["rejected_chunk_hashes"] = hashes
    save_state(idx, st)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.abspath("src")
    p = subprocess.run(
        [PYBIN, "-m", "cited_rag.cli", "ask", "BM25 term frequency saturation",
         "--index", idx, "--json"],
        cwd=os.getcwd(), env=env, capture_output=True, text=True,
    )
    assert p.returncode == 0
    payload = json.loads(p.stdout)
    assert payload["refused"] is True
    assert payload["citations"] == []


def test_circuit_breaker_identical_insufficient_evidence_blocks(tmp_path, corpus_dir):
    idx = str(tmp_path / "index.json")
    index_corpus(corpus_dir, idx)
    question = "xylophone quantum zebras marsupial"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.abspath("src")

    p1 = subprocess.run(
        [PYBIN, "-m", "cited_rag.cli", "ask", question, "--index", idx, "--json"],
        cwd=os.getcwd(), env=env, capture_output=True, text=True,
    )
    assert p1.returncode == 0
    r1 = json.loads(p1.stdout)
    assert r1["refused"] is True
    assert r1.get("blocked") is not True
    assert r1["answer"] == REFUSAL_TEXT

    p2 = subprocess.run(
        [PYBIN, "-m", "cited_rag.cli", "ask", question, "--index", idx, "--json"],
        cwd=os.getcwd(), env=env, capture_output=True, text=True,
    )
    assert p2.returncode == 1
    r2 = json.loads(p2.stdout)
    assert r2["refused"] is True
    assert r2["blocked"] is True
    assert r2["reason"] == IDENTICAL_FAILURE_LOOP
    assert r2["answer"] == BLOCKED_TEXT
    assert "refusal_fingerprint" in r2

    # No 2nd retrieval: state indicates blocked, and asking again should still block
    # without requiring index presence? We check it stays blocked; retrieval is not run
    # because we return before loading retriever. Validate by removing index file.
    os.remove(idx)
    p3 = subprocess.run(
        [PYBIN, "-m", "cited_rag.cli", "ask", question, "--index", idx, "--json"],
        cwd=os.getcwd(), env=env, capture_output=True, text=True,
    )
    assert p3.returncode == 1
    r3 = json.loads(p3.stdout)
    assert r3.get("blocked") is True


def test_snapshot_before_reindex_and_restore_on_regression(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nAlpha beta gamma delta epsilon zeta eta theta.\n" * 3)
    (docs / "b.md").write_text("# B\n\nIota kappa lambda mu nu xi omicron pi.\n" * 3)
    idx = str(tmp_path / "index.json")
    s1 = index_corpus(str(docs), idx)
    assert s1["num_chunks"] >= 1
    snap = idx + ".best"
    assert os.path.exists(snap)

    # Regress corpus to empty-ish/small
    for p in docs.iterdir():
        p.unlink()
    (docs / "tiny.md").write_text("tiny\n")
    s2 = index_corpus(str(docs), idx)
    assert s2["regression_detected"] is True
    assert s2["restored_best"] is True
    loaded = load_index(idx)
    assert loaded["stats"]["num_chunks"] == s1["num_chunks"]

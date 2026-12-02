"""Local JSON/SQLite index build + load (stdlib only).

JSON is the default artifact (``.cited-rag/index.json``). Paths ending in
``.db`` / ``.sqlite`` / ``.sqlite3`` use SQLite instead (same logical
content: chunks table + meta table). Both round-trip through the same
``index_to_dict`` / ``dict_to_hits`` normalized form.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import time
from contextlib import contextmanager

from .chunking import (
    CHUNK_LINES,
    OVERLAP,
    chunk_file,
    find_secrets,
    iter_corpus_files,
)
from .tokenize import term_counts, tokenize

INDEX_VERSION = "0.1.0"
SQLITE_SUFFIXES = (".db", ".sqlite", ".sqlite3")
BEST_SNAPSHOT_SUFFIX = ".best"
BEST_META_SUFFIX = ".best.meta.json"


@contextmanager
def _umask_0077():
    old = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(old)


def is_sqlite_path(path: str) -> bool:
    return path.lower().endswith(SQLITE_SUFFIXES)


def build_index_data(root: str) -> tuple[dict, list[str]]:
    """Walk ``root`` and build the in-memory index dict + secret warnings."""
    entries = iter_corpus_files(root)
    chunks: list[dict] = []
    for rel, abs_path in entries:
        chunks.extend(chunk_file(abs_path, rel))

    chunk_tf: list[dict[str, int]] = []
    chunk_len: list[int] = []
    doc_freq: dict[str, int] = {}
    total_len = 0
    for chunk in chunks:
        counts = term_counts(tokenize(chunk["text"]))
        chunk_tf.append(counts)
        length = sum(counts.values())
        chunk_len.append(length)
        total_len += length
        for term in counts:
            doc_freq[term] = doc_freq.get(term, 0) + 1

    num_files = len({rel for rel, _ in entries})
    data = {
        "version": INDEX_VERSION,
        "chunk_lines": CHUNK_LINES,
        "overlap": OVERLAP,
        "chunks": chunks,
        "chunk_tf": chunk_tf,
        "chunk_len": chunk_len,
        "stats": {
            "num_files": num_files,
            "num_chunks": len(chunks),
            "avgdl": (total_len / len(chunks)) if chunks else 0.0,
            "df": doc_freq,
        },
    }

    warnings: list[str] = []
    for chunk in chunks:
        for hit in find_secrets(chunk["text"]):
            warnings.append(
                f"possible secret in {chunk['file']}:L{chunk['start_line']}: {hit}..."
            )
    return data, warnings


# ---------------------------------------------------------------- JSON ---

def _atomic_copy(src: str, dst: str) -> None:
    parent = os.path.dirname(os.path.abspath(dst)) or "."
    with _umask_0077():
        os.makedirs(parent, mode=0o700, exist_ok=True)
        tmp = dst + ".tmp"
        with open(src, "rb") as sfh, open(tmp, "wb") as dfh:
            shutil.copyfileobj(sfh, dfh)
            dfh.flush()
            os.fsync(dfh.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, dst)


def _best_snapshot_paths(index_path: str) -> tuple[str, str]:
    return index_path + BEST_SNAPSHOT_SUFFIX, index_path + BEST_META_SUFFIX


def _snapshot_meta(index_path: str, data: dict | None = None) -> dict:
    meta = {
        "index_path": os.path.abspath(index_path),
        "snapshot_path": os.path.abspath(index_path + BEST_SNAPSHOT_SUFFIX),
    }
    if data is not None:
        stats = data.get("stats") or {}
        meta["num_chunks"] = int(stats.get("num_chunks", 0))
        meta["num_files"] = int(stats.get("num_files", 0))
    elif os.path.exists(index_path):
        try:
            loaded = load_index(index_path)
            stats = loaded.get("stats") or {}
            meta["num_chunks"] = int(stats.get("num_chunks", 0))
            meta["num_files"] = int(stats.get("num_files", 0))
        except Exception:
            pass
    return meta


def snapshot_best_index(index_path: str, data: dict | None = None) -> dict | None:
    """Snapshot current index (+state) as best before risky reindex."""
    if not os.path.exists(index_path):
        return None
    snap, meta_path = _best_snapshot_paths(index_path)
    _atomic_copy(index_path, snap)
    meta = _snapshot_meta(index_path, data=data)
    _atomic_write_meta(meta_path, meta)
    # Also snapshot sidecar state if present.
    state_path = index_path + ".state.json"
    if os.path.exists(state_path):
        _atomic_copy(state_path, snap + ".state.json")
    return meta


def _atomic_write_meta(path: str, meta: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    with _umask_0077():
        os.makedirs(parent, mode=0o700, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)


def _load_best_meta(index_path: str) -> dict | None:
    _, meta_path = _best_snapshot_paths(index_path)
    if not os.path.exists(meta_path):
        # Back-compat: infer from snapshot if present.
        snap = index_path + BEST_SNAPSHOT_SUFFIX
        if not os.path.exists(snap):
            return None
        try:
            loaded = load_index(snap)
            stats = loaded.get("stats") or {}
            return {
                "num_chunks": int(stats.get("num_chunks", 0)),
                "num_files": int(stats.get("num_files", 0)),
            }
        except Exception:
            return None
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _is_regression(new_data: dict, old_meta: dict | None) -> bool:
    """Heuristic regression: new index is materially worse than best snapshot."""
    if not old_meta:
        return False
    new_stats = new_data.get("stats") or {}
    new_chunks = int(new_stats.get("num_chunks", 0))
    new_files = int(new_stats.get("num_files", 0))
    old_chunks = int(old_meta.get("num_chunks", 0) or 0)
    old_files = int(old_meta.get("num_files", 0) or 0)
    if old_chunks <= 0:
        return new_chunks == 0
    if new_chunks == 0:
        return True
    # Any substantial reduction is treated as regression.
    if new_chunks < old_chunks or new_files < old_files:
        # Allow tiny noise only for very large indexes; default: strict.
        if old_chunks >= 20 and new_chunks >= int(old_chunks * 0.9) and new_files >= old_files:
            return False
        return True
    return False


def restore_best_snapshot(index_path: str) -> bool:
    snap, _meta_path = _best_snapshot_paths(index_path)
    if not os.path.exists(snap):
        return False
    _atomic_copy(snap, index_path)
    snap_state = snap + ".state.json"
    state_path = index_path + ".state.json"
    if os.path.exists(snap_state):
        _atomic_copy(snap_state, state_path)
    return True


def save_json(data: dict, path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    with _umask_0077():
        os.makedirs(parent, mode=0o700, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "chunks" not in data or "stats" not in data:
        raise ValueError(f"corrupt index: {path}")
    return data


# --------------------------------------------------------------- SQLite ---

_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    file TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    hash TEXT NOT NULL,
    text TEXT NOT NULL,
    tf TEXT NOT NULL,
    len INTEGER NOT NULL
);
"""


def save_sqlite(data: dict, path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    with _umask_0077():
        os.makedirs(parent, mode=0o700, exist_ok=True)
        tmp = path + ".tmp"
        if os.path.exists(tmp):
            os.remove(tmp)
        con = sqlite3.connect(tmp)
        try:
            con.executescript(_SQLITE_SCHEMA)
            stats = dict(data["stats"])
            meta = {
                "version": data.get("version", INDEX_VERSION),
                "chunk_lines": str(data.get("chunk_lines", CHUNK_LINES)),
                "overlap": str(data.get("overlap", OVERLAP)),
                "stats": json.dumps(stats),
            }
            con.executemany(
                "INSERT INTO meta (k, v) VALUES (?, ?)", list(meta.items())
            )
            rows = [
                (
                    i,
                    ch["file"],
                    ch["start_line"],
                    ch["end_line"],
                    ch["hash"],
                    ch["text"],
                    json.dumps(tf),
                    length,
                )
                for i, (ch, tf, length) in enumerate(
                    zip(data["chunks"], data["chunk_tf"], data["chunk_len"])
                )
            ]
            con.executemany(
                "INSERT INTO chunks (id, file, start_line, end_line, hash, text, tf, len)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            con.commit()
        finally:
            con.close()
        os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def load_sqlite(path: str) -> dict:
    con = sqlite3.connect(path)
    try:
        try:
            meta = dict(con.execute("SELECT k, v FROM meta").fetchall())
            rows = con.execute(
                "SELECT file, start_line, end_line, hash, text, tf, len"
                " FROM chunks ORDER BY id"
            ).fetchall()
        except sqlite3.Error as exc:
            raise ValueError(f"corrupt index: {path} ({exc})") from exc
    finally:
        con.close()
    if "stats" not in meta:
        raise ValueError(f"corrupt index: {path}")
    chunks, chunk_tf, chunk_len = [], [], []
    for file, start, end, digest, text, tf_json, length in rows:
        chunks.append(
            {
                "file": file,
                "start_line": start,
                "end_line": end,
                "hash": digest,
                "text": text,
            }
        )
        chunk_tf.append(json.loads(tf_json))
        chunk_len.append(length)
    return {
        "version": meta.get("version", INDEX_VERSION),
        "chunk_lines": int(meta.get("chunk_lines", CHUNK_LINES)),
        "overlap": int(meta.get("overlap", OVERLAP)),
        "chunks": chunks,
        "chunk_tf": chunk_tf,
        "chunk_len": chunk_len,
        "stats": json.loads(meta["stats"]),
    }


# ------------------------------------------------------------ dispatch ---

def save_index(data: dict, path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    if is_sqlite_path(path):
        save_sqlite(data, path)
    else:
        save_json(data, path)


def load_index(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"index not found: {path} (run 'cited-rag index' first)")
    if is_sqlite_path(path):
        return load_sqlite(path)
    return load_json(path)


def index_corpus(root: str, index_path: str) -> dict:
    """Build the index for ``root`` and persist it. Returns a summary.

    V2: snapshot best index before re-index and restore auto on regression.
    """
    started = time.perf_counter()
    old_meta = _load_best_meta(index_path)
    had_index = os.path.exists(index_path)
    if had_index and not old_meta:
        # First best snapshot is the existing index before overwrite.
        snapshot_best_index(index_path)
        old_meta = _load_best_meta(index_path)
    elif had_index:
        # Refresh snapshot of current on-disk index; keep meta as best-known.
        snapshot_best_index(index_path)

    data, warnings = build_index_data(root)

    regression = had_index and _is_regression(data, old_meta)
    restored = False
    if regression:
        restored = restore_best_snapshot(index_path)
        if restored:
            try:
                restored_data = load_index(index_path)
                data = restored_data
            except Exception:
                pass
    else:
        save_index(data, index_path)
        new_stats = data.get("stats") or {}
        new_chunks = int(new_stats.get("num_chunks", 0))
        new_files = int(new_stats.get("num_files", 0))
        old_chunks = int((old_meta or {}).get("num_chunks", 0) or 0)
        old_files = int((old_meta or {}).get("num_files", 0) or 0)
        if (not old_meta) or (new_chunks > old_chunks or (new_chunks == old_chunks and new_files >= old_files)):
            snapshot_best_index(index_path, data=data)

    elapsed = time.perf_counter() - started
    size = os.path.getsize(index_path) if os.path.exists(index_path) else 0
    return {
        "num_files": data["stats"]["num_files"],
        "num_chunks": data["stats"]["num_chunks"],
        "index_path": index_path,
        "size_bytes": size,
        "elapsed_s": elapsed,
        "warnings": warnings,
        "regression_detected": regression,
        "restored_best": restored,
    }

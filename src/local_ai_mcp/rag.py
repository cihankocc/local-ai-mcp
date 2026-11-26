"""SQLite + NumPy local semantic search (RAG) store backed by local embeddings."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import config, runtimes

ALLOWED_EXTENSIONS = {
    ".py",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cc",
    ".hh",
    ".cu",
    ".cuh",
    ".ino",
    ".kt",
    ".kts",
    ".java",
    ".cs",
    ".dart",
    ".rs",
    ".go",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".vert",
    ".frag",
    ".glsl",
    ".comp",
    ".mat",
    ".hlsl",
    ".wgsl",
    ".xml",
    ".gradle",
    ".properties",
    ".csproj",
    ".sln",
    ".md",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".sql",
    ".sh",
    ".ps1",
    ".bat",
    ".html",
    ".css",
    ".cmake",
    ".ini",
    ".cfg",
    ".jsonl",
}

ALLOWED_FILENAMES = {"Makefile", "Dockerfile", "CMakeLists.txt", "Kconfig", "sdkconfig.defaults"}

IGNORED_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    "dist",
    "build",
    "target",
    ".idea",
    ".gradle",
    ".dart_tool",
    "Pods",
    "obj",
    "third_party",
    "vendor",
    "external",
    "filament_bin",
    "generated",
    ".mypy_cache",
    ".ruff_cache",
    "bin",
    "obj",
    ".vs",
    ".vscode",
}


def chunk_text(
    text: str,
    lines_per_chunk: int = 45,
    overlap: int = 10,
    max_chars: int = 2000,
) -> list[tuple[int, int, str]]:
    """Split text into overlapping line chunks with 1-based line bounds."""
    if not text:
        return []
    lines = text.splitlines()
    if not lines:
        return []

    total = len(lines)
    chunks: list[tuple[int, int, str]] = []
    idx = 0
    lines_per_chunk = max(1, int(lines_per_chunk))
    overlap = max(0, min(int(overlap), lines_per_chunk - 1))
    max_chars = max(100, int(max_chars))

    while idx < total:
        end_limit = min(total, idx + lines_per_chunk)
        selected: list[str] = []
        char_count = 0
        actual_end = idx

        for pos in range(idx, end_limit):
            line = lines[pos]
            added_len = len(line) + (1 if selected else 0)
            if selected and char_count + added_len > max_chars:
                break
            if not selected and len(line) > max_chars:
                selected.append(line[:max_chars])
                actual_end = pos + 1
                break
            selected.append(line)
            char_count += added_len
            actual_end = pos + 1

        chunk_str = "\n".join(selected)
        if chunk_str.strip():
            chunks.append((idx + 1, actual_end, chunk_str))

        if actual_end >= total:
            break

        next_idx = max(idx + 1, actual_end - overlap)
        idx = next_idx

    return chunks


def _normalize_vector(vec: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def _is_eligible_file(path: Path) -> bool:
    return path.name in ALLOWED_FILENAMES or path.suffix.lower() in ALLOWED_EXTENSIONS


class LocalRAGIndex:
    """Incremental file chunker and cosine-similarity search index stored in SQLite."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else config.RAG_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embed_fn = embed_fn or (lambda texts: runtimes.embed_texts(texts))
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS collections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    root_path TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
                    rel_path TEXT NOT NULL,
                    abs_path TEXT NOT NULL,
                    mtime REAL NOT NULL,
                    sha256 TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    UNIQUE(collection_id, rel_path)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_files_collection ON files(collection_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_id);
                """
            )

    def _collect_files(self, root: Path, max_files: int) -> tuple[list[Path], bool]:
        candidates: list[Path] = []
        truncated = False
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for fname in sorted(filenames):
                p = Path(dirpath) / fname
                if not _is_eligible_file(p):
                    continue
                candidates.append(p)
                if len(candidates) >= max_files:
                    truncated = True
                    return candidates, truncated
        return candidates, truncated

    def index_directory(
        self,
        path: str,
        collection: str | None = None,
        max_files: int = 500,
        max_file_bytes: int = 1024 * 1024,
    ) -> dict[str, Any]:
        """Incrementally index a directory tree into the SQLite RAG store."""
        t0 = time.perf_counter()
        root = Path(path).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {root}")

        col_name = (collection or root.name).strip() or "default"
        candidates, truncated = self._collect_files(root, max(1, int(max_files)))

        indexed_files = 0
        skipped_files = 0
        deleted_files = 0
        seen_rel_paths: set[str] = set()
        now = time.time()

        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM collections WHERE name = ?", (col_name,)
            ).fetchone()
            if row is None:
                cur = conn.execute(
                    "INSERT INTO collections(name, root_path, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (col_name, str(root), now, now),
                )
                collection_id = int(cur.lastrowid)
            else:
                collection_id = int(row["id"])
                conn.execute(
                    "UPDATE collections SET root_path = ?, updated_at = ? WHERE id = ?",
                    (str(root), now, collection_id),
                )

            existing_rows = conn.execute(
                "SELECT id, rel_path, sha256 FROM files WHERE collection_id = ?",
                (collection_id,),
            ).fetchall()
            existing_by_rel = {r["rel_path"]: (int(r["id"]), r["sha256"]) for r in existing_rows}

            for fpath in candidates:
                rel_path = fpath.relative_to(root).as_posix()
                try:
                    stat = fpath.stat()
                    if stat.st_size == 0 or stat.st_size > max_file_bytes:
                        skipped_files += 1
                        continue
                    raw_bytes = fpath.read_bytes()
                except OSError:
                    skipped_files += 1
                    continue

                if b"\x00" in raw_bytes:
                    skipped_files += 1
                    continue

                seen_rel_paths.add(rel_path)
                sha256 = hashlib.sha256(raw_bytes).hexdigest()

                prev = existing_by_rel.get(rel_path)
                if prev is not None and prev[1] == sha256:
                    skipped_files += 1
                    continue

                text = raw_bytes.decode("utf-8", errors="replace")
                file_chunks = chunk_text(text)
                if not file_chunks:
                    skipped_files += 1
                    continue

                prefixed = [f"search_document: {chunk_str}" for _, _, chunk_str in file_chunks]
                raw_vecs = self.embed_fn(prefixed)
                norm_vecs = [_normalize_vector(v) for v in raw_vecs]

                if prev is not None:
                    file_id = prev[0]
                    conn.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
                    conn.execute(
                        "UPDATE files SET abs_path = ?, mtime = ?, sha256 = ?, chunk_count = ? WHERE id = ?",
                        (str(fpath), stat.st_mtime, sha256, len(file_chunks), file_id),
                    )
                else:
                    cur = conn.execute(
                        """
                        INSERT INTO files(collection_id, rel_path, abs_path, mtime, sha256, chunk_count)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (collection_id, rel_path, str(fpath), stat.st_mtime, sha256, len(file_chunks)),
                    )
                    file_id = int(cur.lastrowid)

                conn.executemany(
                    """
                    INSERT INTO chunks(file_id, chunk_index, start_line, end_line, content, embedding)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            file_id,
                            c_idx,
                            start_ln,
                            end_ln,
                            chunk_str,
                            norm_vecs[c_idx].tobytes(),
                        )
                        for c_idx, (start_ln, end_ln, chunk_str) in enumerate(file_chunks)
                    ],
                )
                indexed_files += 1

            if not truncated:
                for rel_path, (file_id, _) in existing_by_rel.items():
                    if rel_path not in seen_rel_paths:
                        conn.execute("DELETE FROM files WHERE id = ?", (file_id,))
                        deleted_files += 1

            total_chunks_row = conn.execute(
                """
                SELECT COUNT(c.id) AS cnt
                FROM chunks c
                JOIN files f ON c.file_id = f.id
                WHERE f.collection_id = ?
                """,
                (collection_id,),
            ).fetchone()
            total_chunks = int(total_chunks_row["cnt"]) if total_chunks_row else 0

        return {
            "ok": True,
            "collection": col_name,
            "root_path": str(root),
            "indexed_files": indexed_files,
            "skipped_files": skipped_files,
            "deleted_files": deleted_files,
            "total_chunks": total_chunks,
            "truncated_at_max_files": truncated,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def search(
        self,
        query: str,
        collection: str | None = None,
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Search indexed chunks by cosine similarity against a query embedding."""
        t0 = time.perf_counter()
        if not query or not query.strip():
            return {"ok": False, "error": "query must not be empty", "hits": []}

        q_vecs = self.embed_fn([f"search_query: {query.strip()}"])
        q_vec = _normalize_vector(q_vecs[0])

        sql = """
            SELECT
                c.start_line,
                c.end_line,
                c.content,
                c.embedding,
                f.abs_path,
                f.rel_path,
                col.name AS collection_name
            FROM chunks c
            JOIN files f ON c.file_id = f.id
            JOIN collections col ON f.collection_id = col.id
        """
        params: tuple[Any, ...] = ()
        if collection and collection.strip():
            sql += " WHERE col.name = ?"
            params = (collection.strip(),)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return {
                "ok": True,
                "query": query,
                "collection": collection,
                "count": 0,
                "hits": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        dim = q_vec.shape[0]
        valid_rows: list[sqlite3.Row] = []
        valid_vecs: list[np.ndarray] = []
        for row in rows:
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            if vec.shape[0] == dim:
                valid_rows.append(row)
                valid_vecs.append(vec)

        if not valid_vecs:
            return {
                "ok": True,
                "query": query,
                "collection": collection,
                "count": 0,
                "hits": [],
                "note": f"No embeddings matched query dimension {dim}.",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        matrix = np.vstack(valid_vecs)
        scores = matrix @ q_vec
        k = max(1, min(int(top_k), len(valid_rows)))
        top_indices = np.argsort(scores)[::-1][:k]

        hits = []
        for idx in top_indices:
            r = valid_rows[int(idx)]
            hits.append(
                {
                    "score": round(float(scores[int(idx)]), 4),
                    "collection": r["collection_name"],
                    "abs_path": r["abs_path"],
                    "rel_path": r["rel_path"],
                    "start_line": int(r["start_line"]),
                    "end_line": int(r["end_line"]),
                    "snippet": r["content"],
                }
            )

        return {
            "ok": True,
            "query": query,
            "collection": collection,
            "count": len(hits),
            "hits": hits,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def list_collections(self) -> list[dict[str, Any]]:
        """Return all indexed collections with file and chunk counts."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    col.name,
                    col.root_path,
                    col.created_at,
                    col.updated_at,
                    COUNT(DISTINCT f.id) AS file_count,
                    COALESCE(SUM(f.chunk_count), 0) AS chunk_count
                FROM collections col
                LEFT JOIN files f ON f.collection_id = col.id
                GROUP BY col.id
                ORDER BY col.updated_at DESC
                """
            ).fetchall()
        return [
            {
                "name": r["name"],
                "root_path": r["root_path"],
                "file_count": int(r["file_count"]),
                "chunk_count": int(r["chunk_count"]),
                "created_at": float(r["created_at"]),
                "updated_at": float(r["updated_at"]),
            }
            for r in rows
        ]

    def delete_collection(self, collection: str) -> dict[str, Any]:
        """Delete a collection and its cascading files and chunks."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM collections WHERE name = ?", (collection.strip(),))
            deleted = cur.rowcount > 0
        return {"ok": True, "collection": collection, "deleted": deleted}

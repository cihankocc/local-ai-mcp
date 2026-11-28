"""SQLite + NumPy local semantic search (RAG) store backed by local embeddings."""

from __future__ import annotations

import ast
import hashlib
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import config, native_core, runtimes, ts_ast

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


def _py_ast_spans(text: str, rel_path: str) -> list[tuple[int, int, str]]:
    """Extract sorted leaf Python symbol spans `(start_line, end_line, header)` without importing code_graph."""
    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError:
        return []

    spans: list[tuple[int, int, str]] = []

    def _visit(node: ast.AST, prefix: str) -> None:
        if isinstance(node, ast.ClassDef):
            qual = f"{prefix}.{node.name}" if prefix else node.name
            end_ln = int(getattr(node, "end_lineno", node.lineno) or node.lineno)
            child_fns = [
                ch
                for ch in node.body
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
            if not child_fns:
                spans.append((int(node.lineno), end_ln, f"{rel_path} | class {qual}"))
            else:
                first_child_ln = min(int(ch.lineno) for ch in child_fns)
                if first_child_ln > int(node.lineno):
                    spans.append(
                        (int(node.lineno), first_child_ln - 1, f"{rel_path} | class {qual}")
                    )
                for ch in node.body:
                    _visit(ch, qual)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qual = f"{prefix}.{node.name}" if prefix else node.name
            end_ln = int(getattr(node, "end_lineno", node.lineno) or node.lineno)
            args = [a.arg for a in node.args.args]
            sig = f"def {node.name}({', '.join(args[:6])})"
            spans.append((int(node.lineno), end_ln, f"{rel_path} | {qual} | {sig}"))

    mod = Path(rel_path).with_suffix("").as_posix().replace("/", ".")
    for stmt in tree.body:
        _visit(stmt, mod)
    spans.sort(key=lambda s: (s[0], s[1]))
    return spans


def _ts_ast_spans(text: str, rel_path: str, abs_path: str, ext: str) -> list[tuple[int, int, str]]:
    """Extract sorted leaf Tree-sitter symbol spans `(start_line, end_line, header)`."""
    res = ts_ast.extract_tree_sitter_symbols(text, rel_path, abs_path, ext)
    if not res or not res[0]:
        return []
    syms = res[0]
    spans: list[tuple[int, int, str]] = []
    class_syms = [s for s in syms if s["kind"] == "class"]
    leaf_syms = [s for s in syms if s["kind"] != "class"]

    for cls in class_syms:
        cs, ce = int(cls["start_line"]), int(cls["end_line"])
        children = [s for s in leaf_syms if int(s["start_line"]) >= cs and int(s["end_line"]) <= ce]
        if not children:
            spans.append((cs, ce, f"{rel_path} | {cls['qualname']} | {cls['signature']}"))
        else:
            first_ch = min(int(c["start_line"]) for c in children)
            if first_ch > cs:
                spans.append((cs, first_ch - 1, f"{rel_path} | {cls['qualname']} | {cls['signature']}"))

    for leaf in leaf_syms:
        spans.append(
            (
                int(leaf["start_line"]),
                int(leaf["end_line"]),
                f"{rel_path} | {leaf['qualname']} | {leaf['signature']}",
            )
        )
    spans.sort(key=lambda s: (s[0], s[1]))
    return spans


def chunk_file_content(
    text: str,
    rel_path: str,
    abs_path: str,
    lines_per_chunk: int = 45,
    overlap: int = 10,
    max_chars: int = 2000,
) -> list[tuple[int, int, str, str]]:
    """AST/Tree-sitter symbol-aware chunker with zero line loss and line-window fallback."""
    if not text or not text.strip():
        return []
    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        return []

    ext = Path(rel_path).suffix.lower()
    spans: list[tuple[int, int, str]] = []
    if ext == ".py":
        spans = _py_ast_spans(text, rel_path)
    elif ext in ts_ast._EXT_TO_LANG:
        spans = _ts_ast_spans(text, rel_path, abs_path, ext)

    if not spans:
        return [(s, e, c, "") for s, e, c in chunk_text(text, lines_per_chunk, overlap, max_chars)]

    # Keep concise single-screen files intact as one clean chunk while enriching header
    if total <= 14 and len(text) <= max_chars:
        return [(1, total, text, spans[0][2])]

    # Merge/clamp intervals cleanly so no lines are duplicated or skipped
    normalized: list[tuple[int, int, str]] = []
    prev_end = 0
    for raw_s, raw_e, hdr in spans:
        s = max(prev_end + 1, min(total, int(raw_s)))
        e = max(s, min(total, int(raw_e)))
        if s <= prev_end:
            continue
        normalized.append((s, e, hdr))
        prev_end = e

    out: list[tuple[int, int, str, str]] = []

    def _emit_slice(start_ln: int, end_ln: int, header: str, sym_max_lines: int) -> None:
        sub_lines = lines[start_ln - 1 : end_ln]
        sub_text = "\n".join(sub_lines)
        if not sub_text.strip():
            return
        if len(sub_lines) <= sym_max_lines and len(sub_text) <= max_chars:
            out.append((start_ln, end_ln, sub_text, header))
            return
        for sub_s, sub_e, sub_c in chunk_text(
            sub_text, lines_per_chunk=lines_per_chunk, overlap=overlap, max_chars=max_chars
        ):
            out.append((start_ln + sub_s - 1, start_ln + sub_e - 1, sub_c, header))

    cursor = 1
    for s, e, hdr in normalized:
        if cursor < s:
            _emit_slice(cursor, s - 1, f"{rel_path} | context", lines_per_chunk)
        _emit_slice(s, e, hdr, max(lines_per_chunk, 65))
        cursor = e + 1

    if cursor <= total:
        _emit_slice(cursor, total, f"{rel_path} | tail", lines_per_chunk)

    return out or [(s, e, c, "") for s, e, c in chunk_text(text, lines_per_chunk, overlap, max_chars)]


class LocalRAGIndex:
    """Incremental AST-aware file chunker and WAL + cached hybrid BM25/vector index."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else config.RAG_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embed_fn = embed_fn or (lambda texts: runtimes.embed_texts(texts))
        self._vec_cache: dict[str | None, tuple[tuple[int, float, int], np.ndarray, np.ndarray]] = {}
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA temp_store = MEMORY;")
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
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    content,
                    rel_path,
                    tokenize="unicode61 tokenchars '_'"
                );
                CREATE TRIGGER IF NOT EXISTS trg_chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, content, rel_path)
                    VALUES (
                        new.id,
                        new.content,
                        COALESCE((SELECT rel_path FROM files WHERE id = new.file_id), '')
                    );
                END;
                CREATE TRIGGER IF NOT EXISTS trg_chunks_ad AFTER DELETE ON chunks BEGIN
                    DELETE FROM chunks_fts WHERE rowid = old.id;
                END;
                """
            )
            c_cnt = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            f_cnt = int(conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0])
            if c_cnt != f_cnt:
                conn.execute(
                    """
                    INSERT INTO chunks_fts(rowid, content, rel_path)
                    SELECT c.id, c.content, f.rel_path
                    FROM chunks c
                    JOIN files f ON c.file_id = f.id
                    WHERE c.id NOT IN (SELECT rowid FROM chunks_fts)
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

            pending_files: list[tuple[Path, str, float, str, tuple[int, str] | None, list[tuple[int, int, str, str]]]] = []
            pending_texts: list[str] = []

            def _flush_pending() -> int:
                if not pending_files:
                    return 0
                raw_vecs = self.embed_fn(pending_texts)
                norm_vecs = [_normalize_vector(v) for v in raw_vecs]
                vec_cursor = 0
                flushed = 0
                for fpath, rel_path, mtime, sha256, prev, file_chunks in pending_files:
                    n_ch = len(file_chunks)
                    file_vecs = norm_vecs[vec_cursor : vec_cursor + n_ch]
                    vec_cursor += n_ch
                    if prev is not None:
                        file_id = prev[0]
                        conn.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
                        conn.execute(
                            "UPDATE files SET abs_path = ?, mtime = ?, sha256 = ?, chunk_count = ? WHERE id = ?",
                            (str(fpath), mtime, sha256, n_ch, file_id),
                        )
                    else:
                        cur = conn.execute(
                            """
                            INSERT INTO files(collection_id, rel_path, abs_path, mtime, sha256, chunk_count)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (collection_id, rel_path, str(fpath), mtime, sha256, n_ch),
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
                                file_vecs[c_idx].tobytes(),
                            )
                            for c_idx, (start_ln, end_ln, chunk_str, _hdr) in enumerate(file_chunks)
                        ],
                    )
                    flushed += 1
                pending_files.clear()
                pending_texts.clear()
                return flushed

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
                file_chunks = chunk_file_content(text, rel_path, str(fpath))
                if not file_chunks:
                    skipped_files += 1
                    continue

                prefixed = [
                    f"search_document: {hdr}\n{chunk_str}" if hdr else f"search_document: {chunk_str}"
                    for _, _, chunk_str, hdr in file_chunks
                ]
                pending_files.append((fpath, rel_path, stat.st_mtime, sha256, prev, file_chunks))
                pending_texts.extend(prefixed)
                if len(pending_texts) >= 64:
                    indexed_files += _flush_pending()

            indexed_files += _flush_pending()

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

        if indexed_files or deleted_files:
            self._vec_cache.clear()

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

    @staticmethod
    def _build_fts_query(query: str) -> tuple[str, list[str]]:
        raw_tokens = re.findall(r"[A-Za-z0-9_]+", query)
        fts_terms: list[str] = []
        exact_tokens: list[str] = []
        seen_fts: set[str] = set()
        seen_exact: set[str] = set()

        for tok in raw_tokens:
            low = tok.lower()
            if len(low) >= 2 and low not in seen_fts:
                seen_fts.add(low)
                fts_terms.append(f'"{low}"')
            is_code_ident = (
                low.startswith("0x")
                or "_" in tok
                or (len(tok) >= 4 and any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok))
                or (tok.isupper() and len(tok) >= 3)
            )
            if is_code_ident and low not in seen_exact:
                seen_exact.add(low)
                exact_tokens.append(low)
            for part in re.findall(r"[A-Za-z]+|[0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tok.replace("_", " "))):
                p_low = part.lower()
                if len(p_low) >= 2 and p_low not in seen_fts:
                    seen_fts.add(p_low)
                    fts_terms.append(f'"{p_low}"')

        return " OR ".join(fts_terms[:24]), exact_tokens[:8]

    def search(
        self,
        query: str,
        collection: str | None = None,
        top_k: int = 6,
        mode: str = "hybrid",
        rrf_k: int = 60,
        max_chars: int = 700,
    ) -> dict[str, Any]:
        """Search indexed chunks via SQLite FTS5 BM25 + dense vector RRF fusion."""
        t0 = time.perf_counter()
        if not query or not query.strip():
            return {"ok": False, "error": "query must not be empty", "hits": []}

        q_clean = query.strip()
        col_clean = collection.strip() if collection and collection.strip() else None
        k = max(1, int(top_k))
        candidate_cap = max(30, k * 6)
        requested_mode = (mode or "hybrid").strip().lower()
        if requested_mode not in {"hybrid", "dense", "bm25"}:
            requested_mode = "hybrid"

        # 1. BM25 FTS5 retrieval (exact identifiers, error codes, symbol names)
        bm25_rows_by_id: dict[int, sqlite3.Row] = {}
        bm25_ranks: dict[int, int] = {}
        fts_query, exact_tokens = self._build_fts_query(q_clean)
        if requested_mode in {"hybrid", "bm25"} and fts_query:
            bm25_sql = """
                SELECT
                    c.id AS chunk_id,
                    c.start_line,
                    c.end_line,
                    c.content,
                    f.abs_path,
                    f.rel_path,
                    col.name AS collection_name,
                    bm25(chunks_fts, 1.0, 2.0) AS bm25_raw
                FROM chunks_fts
                JOIN chunks c ON chunks_fts.rowid = c.id
                JOIN files f ON c.file_id = f.id
                JOIN collections col ON f.collection_id = col.id
                WHERE chunks_fts MATCH ?
            """
            bm25_params: list[Any] = [fts_query]
            if col_clean:
                bm25_sql += " AND col.name = ?"
                bm25_params.append(col_clean)
            bm25_sql += " ORDER BY bm25_raw ASC LIMIT ?"
            bm25_params.append(candidate_cap)
            try:
                with self._connect() as conn:
                    for rank_idx, row in enumerate(conn.execute(bm25_sql, tuple(bm25_params)).fetchall(), 1):
                        cid = int(row["chunk_id"])
                        bm25_rows_by_id[cid] = row
                        bm25_ranks[cid] = rank_idx
            except sqlite3.OperationalError:
                pass

        # 2. Dense semantic retrieval (with clean BM25 fallback when embedder is offline)
        dense_rows_by_id: dict[int, sqlite3.Row] = {}
        dense_scores: dict[int, float] = {}
        dense_ranks: dict[int, int] = {}
        dense_ok = False
        fallback_note: str | None = None

        if requested_mode in {"hybrid", "dense"}:
            try:
                q_vecs = self.embed_fn([f"search_query: {q_clean}"])
                q_vec = _normalize_vector(q_vecs[0])
                dense_ok = True
            except Exception as exc:
                if requested_mode == "dense":
                    raise
                fallback_note = f"Dense embedder unavailable ({exc}); served FTS5 BM25 results."

        if dense_ok:
            dim = q_vec.shape[0]
            sig_sql = """
                SELECT COUNT(c.id) AS cnt, COALESCE(MAX(col.updated_at), 0.0) AS max_u, COALESCE(MAX(c.id), 0) AS max_id
                FROM chunks c
                JOIN files f ON c.file_id = f.id
                JOIN collections col ON f.collection_id = col.id
            """
            sig_params: tuple[Any, ...] = ()
            if col_clean:
                sig_sql += " WHERE col.name = ?"
                sig_params = (col_clean,)

            with self._connect() as conn:
                sig_row = conn.execute(sig_sql, sig_params).fetchone()
                total_rows = int(sig_row["cnt"]) if sig_row else 0
                sig_key = (
                    total_rows,
                    float(sig_row["max_u"]) if sig_row else 0.0,
                    int(sig_row["max_id"]) if sig_row else 0,
                    dim,
                )

                cached = self._vec_cache.get(col_clean)
                if cached is not None and cached[0] == sig_key:
                    valid_ids, matrix = cached[1], cached[2]
                else:
                    vec_sql = """
                        SELECT c.id AS chunk_id, c.embedding
                        FROM chunks c
                        JOIN files f ON c.file_id = f.id
                        JOIN collections col ON f.collection_id = col.id
                    """
                    if col_clean:
                        vec_sql += " WHERE col.name = ?"
                    rows = conn.execute(vec_sql, sig_params).fetchall()
                    ids_list: list[int] = []
                    valid_vecs: list[np.ndarray] = []
                    for row in rows:
                        vec = np.frombuffer(row["embedding"], dtype=np.float32)
                        if vec.shape[0] == dim:
                            ids_list.append(int(row["chunk_id"]))
                            valid_vecs.append(vec)
                    if valid_vecs:
                        valid_ids = np.asarray(ids_list, dtype=np.int64)
                        matrix = np.vstack(valid_vecs)
                    else:
                        valid_ids = np.empty(0, dtype=np.int64)
                        matrix = np.empty((0, dim), dtype=np.float32)
                    self._vec_cache[col_clean] = (sig_key, valid_ids, matrix)

                if matrix.shape[0] > 0:
                    top_n = min(candidate_cap, int(matrix.shape[0]))
                    native_hits = native_core.cosine_topk_f32(matrix, q_vec, top_n)
                    if native_hits is not None:
                        top_idx_arr, top_sc_arr = native_hits
                        selected_pairs = [
                            (int(valid_ids[int(idx)]), float(sc))
                            for idx, sc in zip(top_idx_arr, top_sc_arr)
                        ]
                    else:
                        scores = matrix @ q_vec
                        top_indices = np.argsort(scores)[::-1][:top_n]
                        selected_pairs = [
                            (int(valid_ids[int(idx)]), float(scores[int(idx)]))
                            for idx in top_indices
                        ]
                    sel_ids = [cid for cid, _ in selected_pairs]
                    placeholders = ",".join("?" for _ in sel_ids)
                    detail_rows = conn.execute(
                        f"""
                        SELECT
                            c.id AS chunk_id,
                            c.start_line,
                            c.end_line,
                            c.content,
                            f.abs_path,
                            f.rel_path,
                            col.name AS collection_name
                        FROM chunks c
                        JOIN files f ON c.file_id = f.id
                        JOIN collections col ON f.collection_id = col.id
                        WHERE c.id IN ({placeholders})
                        """,
                        tuple(sel_ids),
                    ).fetchall()
                    detail_by_id = {int(r["chunk_id"]): r for r in detail_rows}
                    for rank_idx, (cid, sc) in enumerate(selected_pairs, 1):
                        r = detail_by_id.get(cid)
                        if r is not None:
                            dense_rows_by_id[cid] = r
                            dense_scores[cid] = sc
                            dense_ranks[cid] = rank_idx
                elif requested_mode == "dense" and total_rows > 0:
                    return {
                        "ok": True,
                        "query": query,
                        "collection": collection,
                        "mode": "dense",
                        "count": 0,
                        "hits": [],
                        "note": f"No embeddings matched query dimension {dim}.",
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    }

        # 3. Combine results via Reciprocal Rank Fusion (RRF) + exact-token boost
        all_ids = list(dict.fromkeys([*dense_rows_by_id.keys(), *bm25_rows_by_id.keys()]))
        if not all_ids:
            out: dict[str, Any] = {
                "ok": True,
                "query": query,
                "collection": collection,
                "mode": "bm25" if (requested_mode == "bm25" or fallback_note) else requested_mode,
                "count": 0,
                "hits": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            if fallback_note:
                out["note"] = fallback_note
            return out

        effective_mode = (
            "bm25"
            if (requested_mode == "bm25" or not dense_ok)
            else ("dense" if requested_mode == "dense" else "hybrid_rrf")
        )
        scored_items: list[tuple[float, int]] = []
        k_rrf = max(1, int(rrf_k))
        for cid in all_ids:
            row_obj = dense_rows_by_id.get(cid) or bm25_rows_by_id[cid]
            d_rank = dense_ranks.get(cid)
            b_rank = bm25_ranks.get(cid)

            if effective_mode == "dense":
                final_score = dense_scores[cid]
            elif effective_mode == "bm25":
                final_score = 1.0 / (k_rrf + float(b_rank or 1000))
            else:
                final_score = (1.0 / (k_rrf + float(d_rank)) if d_rank else 0.0) + (
                    1.0 / (k_rrf + float(b_rank)) if b_rank else 0.0
                )

            if exact_tokens and effective_mode != "dense":
                hay = (str(row_obj["rel_path"]) + "\n" + str(row_obj["content"])).lower()
                matched_exact = sum(1 for tok in exact_tokens if tok in hay)
                final_score += min(0.024, 0.008 * matched_exact)

            scored_items.append((final_score, cid))

        scored_items.sort(key=lambda item: item[0], reverse=True)
        cap = max(0, int(max_chars))
        hits = []
        for final_score, cid in scored_items[:k]:
            r = dense_rows_by_id.get(cid) or bm25_rows_by_id[cid]
            raw_snippet = str(r["content"] or "")
            snippet = (
                raw_snippet[:cap].rstrip() + "..."
                if cap > 0 and len(raw_snippet) > cap
                else raw_snippet
            )
            hit_item: dict[str, Any] = {
                "score": round(float(final_score), 5 if effective_mode != "dense" else 4),
                "retrieval_mode": effective_mode,
                "collection": r["collection_name"],
                "abs_path": r["abs_path"],
                "rel_path": r["rel_path"],
                "start_line": int(r["start_line"]),
                "end_line": int(r["end_line"]),
                "snippet": snippet,
            }
            d_score = dense_scores.get(cid)
            if d_score is not None:
                hit_item["dense_score"] = round(float(d_score), 4)
            d_rank = dense_ranks.get(cid)
            if d_rank is not None:
                hit_item["dense_rank"] = d_rank
            b_rank = bm25_ranks.get(cid)
            if b_rank is not None:
                hit_item["bm25_rank"] = b_rank
            hits.append(hit_item)

        res_dict: dict[str, Any] = {
            "ok": True,
            "query": query,
            "collection": collection,
            "mode": requested_mode if effective_mode == "hybrid_rrf" else effective_mode,
            "count": len(hits),
            "hits": hits,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        if fallback_note:
            res_dict["note"] = fallback_note
        return res_dict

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
        if deleted:
            self._vec_cache.clear()
        return {"ok": True, "collection": collection, "deleted": deleted}

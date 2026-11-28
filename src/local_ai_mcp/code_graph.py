"""AST + regex code call graph with Dijkstra blast-radius and path queries."""

from __future__ import annotations

import ast
import hashlib
import heapq
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import config, native_core, runtimes, ts_ast
from .rag import IGNORED_DIRS, _normalize_vector

PY_EXTS = {".py"}
KOTLIN_EXTS = {".kt"}
JS_EXTS = {".js", ".jsx", ".ts", ".tsx"}
C_LIKE_EXTS = {
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cc",
    ".hh",
    ".ino",
    ".cu",
    ".cuh",
    ".java",
    ".cs",
    ".dart",
    ".rs",
    ".go",
}
CODE_EXTS = PY_EXTS | KOTLIN_EXTS | JS_EXTS | C_LIKE_EXTS


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _module_prefix(rel_path: str) -> str:
    parts = Path(rel_path).with_suffix("").parts
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else Path(rel_path).stem


def _extract_file_imports(text: str, ext: str) -> list[str]:
    """Extract normalized imported module stems / symbol names from Python or polyglot source."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        clean = tok.strip().lower()
        if clean and len(clean) >= 2 and clean not in seen:
            seen.add(clean)
            found.append(clean)

    ext_low = ext.lower()
    if ext_low in PY_EXTS:
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = alias.name.split(".")
                        for p in parts[-2:]:
                            _add(p)
                        if alias.asname:
                            _add(alias.asname)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        for p in node.module.split(".")[-2:]:
                            _add(p)
                    for alias in node.names:
                        if alias.name != "*":
                            _add(alias.name)
                        if alias.asname:
                            _add(alias.asname)
            return found
        except SyntaxError:
            pass

    for m in re.finditer(r'^\s*#include\s+"([^"]+)"', text, flags=re.MULTILINE):
        _add(Path(m.group(1)).stem)
    for m in re.finditer(r"^\s*import\s+([A-Za-z0-9_.]+)", text, flags=re.MULTILINE):
        parts = [p for p in m.group(1).split(".") if p and p != "*"]
        for p in parts[-2:]:
            _add(p)
    for m in re.finditer(r"""import\s+(?:[^'"]+?)\s+from\s+['"]([^'"]+)['"]""", text):
        _add(Path(m.group(1)).stem)
    for m in re.finditer(r"^\s*(?:use|using)\s+([A-Za-z0-9_.:]+)", text, flags=re.MULTILINE):
        parts = [p for p in re.split(r"[.:]+", m.group(1)) if p]
        for p in parts[-2:]:
            _add(p)
    return found


def _extract_python_symbols(
    text: str, rel_path: str, abs_path: str
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str, float]]]:
    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError:
        return [], []

    prefix = _module_prefix(rel_path)
    symbols: list[dict[str, Any]] = []
    raw_edges: list[tuple[str, str, str, float]] = []

    def _visit_stmt(stmt: ast.AST, scope: str, owner_qual: str | None) -> None:
        if isinstance(stmt, ast.ClassDef):
            qual = f"{scope}.{stmt.name}" if scope else stmt.name
            bases = [b for b in (_dotted_name(base) for base in stmt.bases) if b]
            sig = f"class {stmt.name}({', '.join(bases)})" if bases else f"class {stmt.name}"
            symbols.append(
                {
                    "qualname": qual,
                    "name": stmt.name,
                    "kind": "class",
                    "rel_path": rel_path,
                    "abs_path": abs_path,
                    "start_line": int(stmt.lineno),
                    "end_line": int(getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno),
                    "signature": sig,
                    "docstring": (ast.get_docstring(stmt) or "").strip(),
                }
            )
            for b in bases:
                raw_edges.append((qual, b, "inherits", 1.5))
            for child in stmt.body:
                _visit_stmt(child, qual, qual)
            return

        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qual = f"{scope}.{stmt.name}" if scope else stmt.name
            args = [a.arg for a in stmt.args.args]
            if stmt.args.vararg:
                args.append(f"*{stmt.args.vararg.arg}")
            if stmt.args.kwarg:
                args.append(f"**{stmt.args.kwarg.arg}")
            kw = "async def" if isinstance(stmt, ast.AsyncFunctionDef) else "def"
            sig = f"{kw} {stmt.name}({', '.join(args)})"
            symbols.append(
                {
                    "qualname": qual,
                    "name": stmt.name,
                    "kind": "method" if "." in scope and owner_qual else "function",
                    "rel_path": rel_path,
                    "abs_path": abs_path,
                    "start_line": int(stmt.lineno),
                    "end_line": int(getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno),
                    "signature": sig,
                    "docstring": (ast.get_docstring(stmt) or "").strip(),
                }
            )
            for child in stmt.body:
                _visit_stmt(child, qual, qual)
            return

        if owner_qual is not None:
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.Call):
                    target = _dotted_name(child.func)
                    if target:
                        raw_edges.append((owner_qual, target, "calls", 1.0))
                _visit_stmt(child, scope, owner_qual)

    for node in tree.body:
        _visit_stmt(node, prefix, None)

    return symbols, raw_edges


class CodeGraphIndex:
    """Persistent AST/Tree-sitter call graph with index-only resolution and C++ CSR Dijkstra."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else config.BRAIN_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embed_fn = embed_fn or (lambda texts: runtimes.embed_texts(texts))
        self._csr_cache: dict[int, tuple[float, dict[str, Any]]] = {}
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
                CREATE TABLE IF NOT EXISTS graph_projects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    root_path TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS graph_files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER NOT NULL REFERENCES graph_projects(id) ON DELETE CASCADE,
                    rel_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    parser_used TEXT NOT NULL,
                    symbols_json TEXT NOT NULL,
                    edges_json TEXT NOT NULL,
                    imports_json TEXT NOT NULL DEFAULT '[]',
                    UNIQUE(project_id, rel_path)
                );
                CREATE TABLE IF NOT EXISTS graph_symbols (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER NOT NULL REFERENCES graph_projects(id) ON DELETE CASCADE,
                    qualname TEXT NOT NULL,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    abs_path TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    signature TEXT NOT NULL,
                    docstring TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    UNIQUE(project_id, qualname)
                );
                CREATE TABLE IF NOT EXISTS graph_edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER NOT NULL REFERENCES graph_projects(id) ON DELETE CASCADE,
                    src_symbol_id INTEGER NOT NULL REFERENCES graph_symbols(id) ON DELETE CASCADE,
                    dst_name TEXT NOT NULL,
                    dst_symbol_id INTEGER,
                    edge_type TEXT NOT NULL,
                    weight REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_gfiles_proj ON graph_files(project_id);
                CREATE INDEX IF NOT EXISTS idx_gsym_proj ON graph_symbols(project_id);
                CREATE INDEX IF NOT EXISTS idx_gsym_lookup ON graph_symbols(project_id, qualname, name);
                CREATE INDEX IF NOT EXISTS idx_gedge_proj ON graph_edges(project_id);
                CREATE INDEX IF NOT EXISTS idx_gedge_src ON graph_edges(src_symbol_id);
                CREATE INDEX IF NOT EXISTS idx_gedge_dst ON graph_edges(dst_symbol_id);
                """
            )
            gf_cols = {r["name"] for r in conn.execute("PRAGMA table_info(graph_files)").fetchall()}
            if "imports_json" not in gf_cols:
                conn.execute("ALTER TABLE graph_files ADD COLUMN imports_json TEXT NOT NULL DEFAULT '[]'")
                conn.execute("DELETE FROM graph_files")

    def _collect_code_files(self, root: Path, max_files: int) -> list[Path]:
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for fname in sorted(filenames):
                p = Path(dirpath) / fname
                if p.suffix.lower() in CODE_EXTS:
                    files.append(p)
                    if len(files) >= max_files:
                        return files
        return files

    @staticmethod
    def _symbol_card(sym: dict[str, Any] | sqlite3.Row) -> str:
        return (
            f"search_document: {sym['kind']} {sym['qualname']} ({sym['rel_path']}): "
            f"{sym['signature']} {str(sym['docstring'])[:240]}"
        )

    @staticmethod
    def _resolve_project_row(conn: sqlite3.Connection, project: str) -> sqlite3.Row | None:
        proj_clean = project.strip()
        proj_row = conn.execute(
            "SELECT id, name, root_path FROM graph_projects WHERE name = ?", (proj_clean,)
        ).fetchone()
        if proj_row is not None:
            return proj_row
        for pr in conn.execute("SELECT id, name, root_path FROM graph_projects").fetchall():
            if Path(pr["root_path"]).name == proj_clean:
                return pr
        return None

    def index_project(
        self,
        path: str,
        project: str | None = None,
        max_files: int = 400,
        max_file_bytes: int = 1024 * 1024,
    ) -> dict[str, Any]:
        """Extract symbols and call/inherit edges with file-level SHA-256 + embedding caching."""
        t0 = time.perf_counter()
        root = Path(path).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {root}")

        proj_name = (project or root.name).strip() or "default"
        files = self._collect_code_files(root, max(1, int(max_files)))

        existing_id: int | None = None
        existing_root: str | None = None
        cached_files_map: dict[str, tuple[str, str, str, str, list[str]]] = {}
        cached_vecs: dict[str, bytes] = {}
        with self._connect() as conn:
            existing_row = conn.execute(
                "SELECT id, root_path FROM graph_projects WHERE name = ?", (proj_name,)
            ).fetchone()
            if existing_row is not None:
                existing_id = int(existing_row["id"])
                existing_root = str(existing_row["root_path"])
                for gf in conn.execute(
                    "SELECT rel_path, sha256, parser_used, symbols_json, edges_json, imports_json FROM graph_files WHERE project_id = ?",
                    (existing_id,),
                ).fetchall():
                    cached_files_map[str(gf["rel_path"])] = (
                        str(gf["sha256"]),
                        str(gf["parser_used"]),
                        str(gf["symbols_json"]),
                        str(gf["edges_json"]),
                        list(json.loads(gf["imports_json"] or "[]")),
                    )
                for old in conn.execute(
                    """
                    SELECT kind, qualname, rel_path, signature, docstring, embedding
                    FROM graph_symbols WHERE project_id = ?
                    """,
                    (existing_id,),
                ).fetchall():
                    cached_vecs[self._symbol_card(old)] = bytes(old["embedding"])

        all_symbols: list[dict[str, Any]] = []
        all_raw_edges: list[tuple[str, str, str, float]] = []
        rel_to_imports: dict[str, set[str]] = {}
        used_qualnames: set[str] = set()
        parsed_files = 0
        reparsed_files = 0
        cached_files = 0
        parser_breakdown = {"python_ast": 0, "tree_sitter": 0, "unsupported": 0}
        seen_rel_paths: set[str] = set()
        upserted_file_cache: list[tuple[str, str, str, str, str, str]] = []

        for fpath in files:
            try:
                if fpath.stat().st_size == 0 or fpath.stat().st_size > max_file_bytes:
                    continue
                raw = fpath.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw:
                continue

            rel_path = fpath.relative_to(root).as_posix()
            sha256 = hashlib.sha256(raw).hexdigest()
            seen_rel_paths.add(rel_path)

            cached_entry = cached_files_map.get(rel_path)
            if (
                cached_entry is not None
                and cached_entry[0] == sha256
                and existing_root == str(root)
            ):
                parser_used = cached_entry[1]
                syms = json.loads(cached_entry[2])
                edges = [tuple(e) for e in json.loads(cached_entry[3])]
                imports_list = cached_entry[4]
                if parser_used in parser_breakdown:
                    parser_breakdown[parser_used] += 1
                cached_files += 1
            else:
                text = raw.decode("utf-8", errors="replace")
                ext = fpath.suffix.lower()
                imports_list = _extract_file_imports(text, ext)
                if ext in PY_EXTS:
                    syms, edges = _extract_python_symbols(text, rel_path, str(fpath))
                    parser_used = "python_ast"
                else:
                    ts_res = ts_ast.extract_tree_sitter_symbols(text, rel_path, str(fpath), ext)
                    if ts_res is not None:
                        syms, edges = ts_res
                        parser_used = "tree_sitter"
                    else:
                        syms, edges = [], []
                        parser_used = "unsupported"
                parser_breakdown[parser_used] += 1
                reparsed_files += 1
                upserted_file_cache.append(
                    (
                        rel_path,
                        sha256,
                        parser_used,
                        json.dumps(syms, ensure_ascii=False),
                        json.dumps(edges, ensure_ascii=False),
                        json.dumps(imports_list, ensure_ascii=False),
                    )
                )

            rel_to_imports[rel_path] = set(imports_list)

            rename_map: dict[str, str] = {}
            for sym in syms:
                sym_copy = dict(sym)
                orig_q = sym_copy["qualname"]
                unique_q = orig_q
                if unique_q in used_qualnames:
                    unique_q = f"{orig_q}@{sym_copy['start_line']}"
                while unique_q in used_qualnames:
                    unique_q = f"{unique_q}_"
                used_qualnames.add(unique_q)
                rename_map[orig_q] = unique_q
                sym_copy["qualname"] = unique_q
                all_symbols.append(sym_copy)

            for src_q, dst_name, etype, weight in edges:
                all_raw_edges.append(
                    (rename_map.get(src_q, src_q), str(dst_name), str(etype), float(weight))
                )
            parsed_files += 1

        now = time.time()
        deleted_rels = [rel for rel in cached_files_map if rel not in seen_rel_paths]
        if (
            existing_id is not None
            and existing_root == str(root)
            and reparsed_files == 0
            and not deleted_rels
            and cached_files_map
            and len(cached_vecs) == len(all_symbols)
        ):
            with self._connect() as conn:
                conn.execute("UPDATE graph_projects SET updated_at = ? WHERE id = ?", (now, existing_id))
                edge_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM graph_edges WHERE project_id = ?", (existing_id,)
                    ).fetchone()[0]
                )
                res_edge_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM graph_edges WHERE project_id = ? AND dst_symbol_id IS NOT NULL",
                        (existing_id,),
                    ).fetchone()[0]
                )
            return {
                "ok": True,
                "project": proj_name,
                "root_path": str(root),
                "parsed_files": parsed_files,
                "reparsed_files": 0,
                "cached_files": cached_files,
                "parser_breakdown": parser_breakdown,
                "symbols_count": len(all_symbols),
                "edges_count": edge_cnt,
                "resolved_edges_count": res_edge_cnt,
                "reused_embeddings": len(all_symbols),
                "embedded_symbols": 0,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        embeddings: list[np.ndarray] = []
        reused_embeddings = 0
        embedded_symbols = 0
        if all_symbols:
            embeddings = [np.empty(0, dtype=np.float32)] * len(all_symbols)
            missing_indices: list[int] = []
            missing_cards: list[str] = []
            for idx, sym in enumerate(all_symbols):
                card = self._symbol_card(sym)
                cached_blob = cached_vecs.get(card)
                if cached_blob:
                    vec = np.frombuffer(cached_blob, dtype=np.float32).copy()
                    if vec.size > 0 and np.all(np.isfinite(vec)):
                        embeddings[idx] = vec
                        reused_embeddings += 1
                        continue
                missing_indices.append(idx)
                missing_cards.append(card)

            if missing_cards:
                raw_vecs = self.embed_fn(missing_cards)
                for idx, raw_v in zip(missing_indices, raw_vecs):
                    embeddings[idx] = _normalize_vector(raw_v)
                embedded_symbols = len(missing_cards)

        with self._connect() as conn:
            if existing_id is None:
                cur = conn.execute(
                    "INSERT INTO graph_projects(name, root_path, updated_at) VALUES (?, ?, ?)",
                    (proj_name, str(root), now),
                )
                project_id = int(cur.lastrowid)
            else:
                project_id = existing_id
                conn.execute(
                    "UPDATE graph_projects SET root_path = ?, updated_at = ? WHERE id = ?",
                    (str(root), now, project_id),
                )
                conn.execute("DELETE FROM graph_edges WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM graph_symbols WHERE project_id = ?", (project_id,))

            if deleted_rels:
                conn.executemany(
                    "DELETE FROM graph_files WHERE project_id = ? AND rel_path = ?",
                    [(project_id, rel) for rel in deleted_rels],
                )
            if upserted_file_cache:
                conn.executemany(
                    """
                    INSERT INTO graph_files(
                        project_id, rel_path, sha256, parser_used, symbols_json, edges_json, imports_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(project_id, rel_path) DO UPDATE SET
                        sha256 = excluded.sha256,
                        parser_used = excluded.parser_used,
                        symbols_json = excluded.symbols_json,
                        edges_json = excluded.edges_json,
                        imports_json = excluded.imports_json
                    """,
                    [(project_id, *item) for item in upserted_file_cache],
                )

            qual_to_id: dict[str, int] = {}
            qual_to_rel: dict[str, str] = {}
            name_to_entries: dict[str, list[tuple[int, str, str]]] = {}

            for sym, vec in zip(all_symbols, embeddings):
                cur = conn.execute(
                    """
                    INSERT INTO graph_symbols(
                        project_id, qualname, name, kind, rel_path, abs_path,
                        start_line, end_line, signature, docstring, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        sym["qualname"],
                        sym["name"],
                        sym["kind"],
                        sym["rel_path"],
                        sym["abs_path"],
                        sym["start_line"],
                        sym["end_line"],
                        sym["signature"],
                        sym["docstring"],
                        vec.tobytes(),
                    ),
                )
                sid = int(cur.lastrowid)
                qual_to_id[sym["qualname"]] = sid
                qual_to_rel[sym["qualname"]] = sym["rel_path"]
                name_to_entries.setdefault(sym["name"], []).append(
                    (sid, sym["rel_path"], sym["qualname"])
                )

            resolved_count = 0
            edge_rows: list[tuple[Any, ...]] = []
            seen_edges: set[tuple[int, str, int | None, str]] = set()

            for src_q, dst_name, etype, weight in all_raw_edges:
                src_id = qual_to_id.get(src_q)
                if src_id is None:
                    continue
                src_rel = qual_to_rel[src_q]
                dst_id = self._resolve_edge_target(
                    dst_name,
                    src_rel,
                    src_q,
                    rel_to_imports.get(src_rel, set()),
                    qual_to_id,
                    name_to_entries,
                )
                if dst_id == src_id:
                    continue
                key = (src_id, dst_name, dst_id, etype)
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                if dst_id is not None:
                    resolved_count += 1
                edge_rows.append((project_id, src_id, dst_name, dst_id, etype, weight))

            if edge_rows:
                conn.executemany(
                    """
                    INSERT INTO graph_edges(
                        project_id, src_symbol_id, dst_name, dst_symbol_id, edge_type, weight
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    edge_rows,
                )

        self._csr_cache.pop(project_id, None)
        return {
            "ok": True,
            "project": proj_name,
            "root_path": str(root),
            "parsed_files": parsed_files,
            "reparsed_files": reparsed_files,
            "cached_files": cached_files,
            "parser_breakdown": parser_breakdown,
            "symbols_count": len(all_symbols),
            "edges_count": len(edge_rows),
            "resolved_edges_count": resolved_count,
            "reused_embeddings": reused_embeddings,
            "embedded_symbols": embedded_symbols,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    @staticmethod
    def _resolve_edge_target(
        dst_name: str,
        src_rel: str,
        src_qual: str,
        src_imports: set[str],
        qual_to_id: dict[str, int],
        name_to_entries: dict[str, list[tuple[int, str, str]]],
    ) -> int | None:
        if dst_name in qual_to_id:
            return qual_to_id[dst_name]

        suffix = "." + dst_name
        suffix_hits = [(sid, q) for q, sid in qual_to_id.items() if q.endswith(suffix)]
        if len(suffix_hits) == 1:
            return suffix_hits[0][0]
        if len(suffix_hits) > 1:
            for sid, q in suffix_hits:
                if Path(src_rel).stem == q.split(".", 1)[0]:
                    return sid

        parts = dst_name.split(".")
        short_name = parts[-1]
        candidates = name_to_entries.get(short_name, [])
        if not candidates:
            return None

        src_class = src_qual.rsplit(".", 1)[0] if "." in src_qual else ""
        src_dir = Path(src_rel).parent.as_posix()

        def _import_match() -> int | None:
            if not src_imports:
                return None
            imp_hits = [
                sid
                for sid, rel, qname in candidates
                if Path(rel).stem.lower() in src_imports
                or any(seg.lower() in src_imports for seg in qname.split(".")[:-1])
            ]
            return imp_hits[0] if len(imp_hits) == 1 else None

        if len(parts) >= 2:
            qual = parts[-2]
            qual_low = qual.lower()
            if qual_low in {"self", "cls", "this", "super"}:
                if src_class:
                    same_class = [
                        sid
                        for sid, rel, qname in candidates
                        if qname.startswith(src_class + ".") and rel == src_rel
                    ]
                    if len(same_class) == 1:
                        return same_class[0]
                same_file = [sid for sid, rel, _ in candidates if rel == src_rel]
                if len(same_file) == 1:
                    return same_file[0]
                return same_file[0] if same_file else _import_match()

            # Named qualifier: match file stem, enclosing class/object owner ONLY
            # (never intermediate package/directory segments), or unique owner suffix/prefix.
            def _owner_name(qname: str) -> str:
                segs = qname.split(".")
                return segs[-2].lower() if len(segs) >= 2 else ""

            file_matches = [
                sid for sid, rel, _ in candidates if Path(rel).stem.lower() == qual_low
            ]
            if len(file_matches) == 1:
                return file_matches[0]
            owner_matches = [
                sid for sid, _, qname in candidates if _owner_name(qname) == qual_low
            ]
            if len(owner_matches) == 1:
                return owner_matches[0]
            if len(qual_low) >= 4:
                affix_matches = [
                    sid
                    for sid, _, qname in candidates
                    if _owner_name(qname).endswith(qual_low)
                    or _owner_name(qname).startswith(qual_low)
                ]
                if len(affix_matches) == 1:
                    return affix_matches[0]
            if file_matches:
                return file_matches[0]
            if owner_matches:
                return owner_matches[0]
            return candidates[0][0] if len(candidates) == 1 else None

        # Unqualified call: same class -> same file -> unique symbol -> unique import match -> unique dir symbol
        if src_class:
            same_class = [
                sid
                for sid, rel, qname in candidates
                if qname.startswith(src_class + ".") and rel == src_rel
            ]
            if len(same_class) == 1:
                return same_class[0]

        same_file = [sid for sid, rel, _ in candidates if rel == src_rel]
        if same_file:
            return same_file[0]

        if len(candidates) == 1:
            return candidates[0][0]

        imp_id = _import_match()
        if imp_id is not None:
            return imp_id

        same_dir = [
            sid for sid, rel, _ in candidates if Path(rel).parent.as_posix() == src_dir
        ]
        if len(same_dir) == 1:
            return same_dir[0]
        return None

    def _load_symbols(self, project: str | None) -> list[dict[str, Any]]:
        sql = """
            SELECT
                s.id, s.project_id, p.name AS project_name,
                s.qualname, s.name, s.kind, s.rel_path, s.abs_path,
                s.start_line, s.end_line, s.signature, s.embedding
            FROM graph_symbols s
            JOIN graph_projects p ON s.project_id = p.id
        """
        params: tuple[Any, ...] = ()
        if project and project.strip():
            sql += " WHERE p.name = ?"
            params = (project.strip(),)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [dict(r) for r in rows]

    @staticmethod
    def _public_symbol(sym: dict[str, Any]) -> dict[str, Any]:
        raw_sig = str(sym.get("signature") or "")
        sig = raw_sig[:120].rstrip() + "..." if len(raw_sig) > 120 else raw_sig
        return {
            "id": int(sym["id"]),
            "project": sym["project_name"],
            "qualname": sym["qualname"],
            "name": sym["name"],
            "kind": sym["kind"],
            "rel_path": sym["rel_path"],
            "abs_path": sym["abs_path"],
            "start_line": int(sym["start_line"]),
            "end_line": int(sym["end_line"]),
            "signature": sig,
        }

    @staticmethod
    def _compact_blast_item(
        sym: dict[str, Any],
        depth: int,
        cost: float,
        path_quals: list[str],
    ) -> dict[str, Any]:
        raw_sig = str(sym.get("signature") or "")
        sig = raw_sig[:120].rstrip() + "..." if len(raw_sig) > 120 else raw_sig
        item: dict[str, Any] = {
            "id": int(sym["id"]),
            "qualname": sym["qualname"],
            "name": sym["name"],
            "kind": sym["kind"],
            "rel_path": sym["rel_path"],
            "start_line": int(sym["start_line"]),
            "end_line": int(sym["end_line"]),
            "signature": sig,
            "depth": int(depth),
            "cost": round(float(cost), 3),
        }
        if int(depth) > 1:
            item["path"] = path_quals
        return item

    @staticmethod
    def _symbol_row_by_id(conn: sqlite3.Connection, sid: int) -> dict[str, Any] | None:
        row = conn.execute(
            """
            SELECT
                s.id, s.project_id, p.name AS project_name,
                s.qualname, s.name, s.kind, s.rel_path, s.abs_path,
                s.start_line, s.end_line, s.signature
            FROM graph_symbols s
            JOIN graph_projects p ON s.project_id = p.id
            WHERE s.id = ?
            """,
            (int(sid),),
        ).fetchone()
        return dict(row) if row is not None else None

    def _resolve_symbol(
        self, query: str, project: str | None = None
    ) -> tuple[dict[str, Any] | None, str]:
        q = query.strip()
        if not q:
            return None, "none"
        q_low = q.lower()
        suffix = "." + q_low

        with self._connect() as conn:
            scope = ""
            sp: tuple[Any, ...] = ()
            if project and project.strip():
                prow = conn.execute(
                    "SELECT id FROM graph_projects WHERE name = ?", (project.strip(),)
                ).fetchone()
                if prow is None:
                    return None, "none"
                scope = " AND project_id = ?"
                sp = (int(prow["id"]),)

            checks: tuple[tuple[str, str, tuple[Any, ...]], ...] = (
                (
                    "exact",
                    f"SELECT id FROM graph_symbols WHERE (qualname = ? OR name = ?){scope} ORDER BY id LIMIT 1",
                    (q, q),
                ),
                (
                    "exact",
                    f"SELECT id FROM graph_symbols WHERE (lower(qualname) = ? OR lower(name) = ?){scope} ORDER BY id LIMIT 1",
                    (q_low, q_low),
                ),
                (
                    "substring",
                    f"SELECT id FROM graph_symbols WHERE substr(lower(qualname), -?) = ?{scope} ORDER BY id LIMIT 1",
                    (len(suffix), suffix),
                ),
                (
                    "substring",
                    f"SELECT id FROM graph_symbols WHERE (instr(lower(qualname), ?) > 0 OR instr(lower(name), ?) > 0){scope} ORDER BY length(qualname), id LIMIT 1",
                    (q_low, q_low),
                ),
            )
            for mode, sql, base_params in checks:
                hit = conn.execute(sql, base_params + sp).fetchone()
                if hit is not None:
                    sym_row = self._symbol_row_by_id(conn, int(hit["id"]))
                    if sym_row is not None:
                        return sym_row, mode

        # Semantic / lexical offline fallback (loads embeddings only when lexical lookups miss)
        symbols = self._load_symbols(project)
        if not symbols:
            return None, "none"

        try:
            q_vec = _normalize_vector(self.embed_fn([f"search_query: {q}"])[0])
            dim = q_vec.shape[0]
            valid_syms: list[dict[str, Any]] = []
            vecs: list[np.ndarray] = []
            for sym in symbols:
                arr = np.frombuffer(sym["embedding"], dtype=np.float32)
                if arr.shape[0] == dim and dim > 0:
                    valid_syms.append(sym)
                    vecs.append(arr)
            if valid_syms:
                scores = np.vstack(vecs) @ q_vec
                best_idx = int(np.argmax(scores))
                return valid_syms[best_idx], "semantic"
        except Exception:
            pass

        # Offline lexical token-overlap fallback when LM Studio embedder is unavailable
        q_tokens = set(re.findall(r"[A-Za-z0-9_]+", q_low))
        best_sym: dict[str, Any] | None = None
        best_score = 0
        for sym in symbols:
            hay_tokens = set(
                re.findall(
                    r"[A-Za-z0-9_]+",
                    f"{sym['qualname']} {sym['name']} {sym['signature']}".lower(),
                )
            )
            overlap = len(q_tokens & hay_tokens)
            if overlap > best_score:
                best_score = overlap
                best_sym = sym
        if best_sym is not None:
            return best_sym, "fuzzy_offline"
        return None, "none"

    def _load_project_graph(
        self, project_id: int
    ) -> tuple[dict[int, dict[str, Any]], dict[int, list[tuple[int, str, float]]], dict[int, list[tuple[int, str, float]]]]:
        with self._connect() as conn:
            sym_rows = conn.execute(
                """
                SELECT s.*, p.name AS project_name
                FROM graph_symbols s
                JOIN graph_projects p ON s.project_id = p.id
                WHERE s.project_id = ?
                """,
                (project_id,),
            ).fetchall()
            edge_rows = conn.execute(
                """
                SELECT src_symbol_id, dst_symbol_id, edge_type, weight
                FROM graph_edges
                WHERE project_id = ? AND dst_symbol_id IS NOT NULL
                """,
                (project_id,),
            ).fetchall()

        nodes = {int(r["id"]): dict(r) for r in sym_rows}
        fwd: dict[int, list[tuple[int, str, float]]] = {}
        rev: dict[int, list[tuple[int, str, float]]] = {}
        for e in edge_rows:
            src = int(e["src_symbol_id"])
            dst = int(e["dst_symbol_id"])
            etype = str(e["edge_type"])
            w = float(e["weight"])
            fwd.setdefault(src, []).append((dst, etype, w))
            rev.setdefault(dst, []).append((src, etype, w))
        return nodes, fwd, rev

    def _get_project_csr(self, project_id: int) -> dict[str, Any]:
        """Build or return cached CSR adjacency buffers for native C++ Dijkstra queries."""
        with self._connect() as conn:
            prow = conn.execute(
                "SELECT updated_at FROM graph_projects WHERE id = ?", (project_id,)
            ).fetchone()
        updated_at = float(prow["updated_at"]) if prow is not None else 0.0
        cached = self._csr_cache.get(project_id)
        if cached is not None and cached[0] == updated_at:
            return cached[1]

        nodes, fwd, rev = self._load_project_graph(project_id)
        dense_to_id = sorted(nodes.keys())
        id_to_dense = {nid: i for i, nid in enumerate(dense_to_id)}
        n = len(dense_to_id)

        def _build_csr(adj_fn: Callable[[int], list[tuple[int, str, float]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
            row_ptr = np.zeros((n + 1,), dtype=np.int32)
            cols: list[int] = []
            wts: list[float] = []
            etypes: list[str] = []
            for d_idx, nid in enumerate(dense_to_id):
                for dst_id, etype, w in adj_fn(nid):
                    dst_d = id_to_dense.get(dst_id)
                    if dst_d is not None:
                        cols.append(dst_d)
                        wts.append(float(w))
                        etypes.append(etype)
                row_ptr[d_idx + 1] = len(cols)
            return (
                row_ptr,
                np.asarray(cols, dtype=np.int32),
                np.asarray(wts, dtype=np.float32),
                etypes,
            )

        bundle = {
            "nodes": nodes,
            "fwd": fwd,
            "rev": rev,
            "dense_to_id": dense_to_id,
            "id_to_dense": id_to_dense,
            "csr_fwd": _build_csr(lambda nid: fwd.get(nid, [])),
            "csr_rev": _build_csr(lambda nid: rev.get(nid, [])),
            "csr_both": _build_csr(lambda nid: fwd.get(nid, []) + rev.get(nid, [])),
            "csr_undir": _build_csr(
                lambda nid: list(fwd.get(nid, []))
                + [(p, f"{et}(rev)", w) for p, et, w in rev.get(nid, [])]
            ),
        }
        self._csr_cache[project_id] = (updated_at, bundle)
        return bundle

    def blast_radius(
        self,
        symbol_query: str,
        project: str | None = None,
        max_depth: int = 4,
        direction: str = "callers",
        max_results: int = 25,
    ) -> dict[str, Any]:
        """Compute Dijkstra shortest-cost impact radius around a symbol."""
        target, match_mode = self._resolve_symbol(symbol_query, project)
        if target is None:
            return {"ok": False, "error": f"No indexed symbols matched '{symbol_query}'."}

        dir_norm = (direction or "callers").strip().lower()
        if dir_norm not in {"callers", "callees", "both"}:
            return {"ok": False, "error": f"Invalid direction '{direction}'. Use callers, callees, or both."}

        bundle = self._get_project_csr(int(target["project_id"]))
        nodes = bundle["nodes"]
        fwd = bundle["fwd"]
        rev = bundle["rev"]
        target_id = int(target["id"])
        max_depth = max(1, int(max_depth))
        limit = max(1, int(max_results))

        csr_key = "csr_rev" if dir_norm == "callers" else ("csr_fwd" if dir_norm == "callees" else "csr_both")
        rp, ci, wt, _ = bundle[csr_key]
        dense_to_id = bundle["dense_to_id"]
        id_to_dense = bundle["id_to_dense"]

        native_res = native_core.dijkstra_blast_radius(
            num_nodes=len(dense_to_id),
            row_ptr=rp,
            col_idx=ci,
            weights=wt,
            start_node=id_to_dense[target_id],
            max_depth=max_depth,
        )
        if native_res is not None:
            out_nodes, out_depths, out_costs, out_parents = native_res
            start_d = id_to_dense[target_id]
            raw_hits: list[tuple[float, int, str, int, list[int]]] = []
            for d_node, depth, cost in zip(out_nodes, out_depths, out_costs):
                dn = int(d_node)
                nid = dense_to_id[dn]
                chain: list[int] = []
                cur = dn
                guard = 0
                while cur != -1 and guard <= max_depth + 2:
                    chain.append(dense_to_id[cur])
                    if cur == start_d:
                        break
                    cur = int(out_parents[cur])
                    guard += 1
                chain.reverse()
                raw_hits.append((float(cost), int(depth), nodes[nid]["qualname"], nid, chain))
            raw_hits.sort(key=lambda h: (h[0], h[1], h[2]))
            total_impacted = len(raw_hits)
            impacted = [
                self._compact_blast_item(
                    nodes[nid],
                    depth,
                    cost,
                    [nodes[pid]["qualname"] for pid in path],
                )
                for cost, depth, _, nid, path in raw_hits[:limit]
            ]
            out: dict[str, Any] = {
                "ok": True,
                "project": target["project_name"],
                "direction": dir_norm,
                "match_mode": match_mode,
                "max_depth": max_depth,
                "target": self._public_symbol(target),
                "impacted_count": total_impacted,
                "impacted": impacted,
            }
            if total_impacted > limit:
                out["truncated"] = True
            return out

        def _neighbors(nid: int) -> list[tuple[int, str, float]]:
            if dir_norm == "callers":
                return rev.get(nid, [])
            if dir_norm == "callees":
                return fwd.get(nid, [])
            return fwd.get(nid, []) + rev.get(nid, [])

        heap: list[tuple[float, int, int, list[int]]] = [(0.0, 0, target_id, [target_id])]
        best_cost: dict[int, float] = {target_id: 0.0}
        discovered: dict[int, tuple[float, int, list[int]]] = {}

        while heap:
            cost, depth, nid, path = heapq.heappop(heap)
            if cost > best_cost.get(nid, float("inf")):
                continue
            if depth >= max_depth:
                continue
            for nxt, _, w in _neighbors(nid):
                if nxt not in nodes or nxt == target_id:
                    continue
                new_cost = cost + w
                if new_cost < best_cost.get(nxt, float("inf")):
                    best_cost[nxt] = new_cost
                    new_path = path + [nxt]
                    discovered[nxt] = (new_cost, depth + 1, new_path)
                    heapq.heappush(heap, (new_cost, depth + 1, nxt, new_path))

        sorted_hits = sorted(
            discovered.items(), key=lambda kv: (kv[1][0], kv[1][1], nodes[kv[0]]["qualname"])
        )
        total_impacted = len(sorted_hits)
        impacted = [
            self._compact_blast_item(
                nodes[nid],
                depth,
                cost,
                [nodes[pid]["qualname"] for pid in path],
            )
            for nid, (cost, depth, path) in sorted_hits[:limit]
        ]

        out = {
            "ok": True,
            "project": target["project_name"],
            "direction": dir_norm,
            "match_mode": match_mode,
            "max_depth": max_depth,
            "target": self._public_symbol(target),
            "impacted_count": total_impacted,
            "impacted": impacted,
        }
        if total_impacted > limit:
            out["truncated"] = True
        return out

    def shortest_path(
        self,
        source_query: str,
        target_query: str,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Find the shortest weighted call/inheritance path between two symbols using Dijkstra."""
        source, src_mode = self._resolve_symbol(source_query, project)
        if source is None:
            return {"ok": False, "error": f"Source symbol '{source_query}' not found."}

        target_proj = project or source["project_name"]
        target, dst_mode = self._resolve_symbol(target_query, target_proj)
        if target is None:
            return {"ok": False, "error": f"Target symbol '{target_query}' not found."}

        bundle = self._get_project_csr(int(source["project_id"]))
        nodes = bundle["nodes"]
        fwd = bundle["fwd"]
        rev = bundle["rev"]
        src_id = int(source["id"])
        dst_id = int(target["id"])

        if src_id == dst_id:
            return {
                "ok": True,
                "found": True,
                "mode": "directed",
                "project": source["project_name"],
                "source_match": src_mode,
                "target_match": dst_mode,
                "total_cost": 0.0,
                "hops": 0,
                "path": [self._public_symbol(source)],
            }

        dense_to_id = bundle["dense_to_id"]
        id_to_dense = bundle["id_to_dense"]
        n_nodes = len(dense_to_id)
        rp_f, ci_f, wt_f, et_f = bundle["csr_fwd"]
        native_fwd = native_core.dijkstra_shortest_path(
            n_nodes, rp_f, ci_f, wt_f, id_to_dense[src_id], id_to_dense[dst_id]
        )
        if native_fwd is not None:
            p_nodes, p_edges, p_cost = native_fwd
            mode = "directed"
            etypes_lookup = et_f
            if len(p_nodes) == 0:
                rp_u, ci_u, wt_u, et_u = bundle["csr_undir"]
                native_undir = native_core.dijkstra_shortest_path(
                    n_nodes, rp_u, ci_u, wt_u, id_to_dense[src_id], id_to_dense[dst_id]
                )
                if native_undir is not None and len(native_undir[0]) > 0:
                    p_nodes, p_edges, p_cost = native_undir
                    mode = "undirected"
                    etypes_lookup = et_u
            if len(p_nodes) == 0:
                return {
                    "ok": True,
                    "found": False,
                    "mode": "none",
                    "project": source["project_name"],
                    "source": self._public_symbol(source),
                    "target": self._public_symbol(target),
                    "path": [],
                }
            path_nodes = []
            for dn, eidx in zip(p_nodes, p_edges):
                nid = dense_to_id[int(dn)]
                item = self._public_symbol(nodes[nid])
                ei = int(eidx)
                item["via_edge"] = etypes_lookup[ei] if ei >= 0 else None
                path_nodes.append(item)
            return {
                "ok": True,
                "found": True,
                "mode": mode,
                "project": source["project_name"],
                "source_match": src_mode,
                "target_match": dst_mode,
                "total_cost": round(float(p_cost), 3),
                "hops": max(0, len(path_nodes) - 1),
                "path": path_nodes,
            }

        def _dijkstra(undirected: bool) -> tuple[float, list[tuple[int, str | None]]] | None:
            heap: list[tuple[float, int, list[tuple[int, str | None]]]] = [
                (0.0, src_id, [(src_id, None)])
            ]
            best: dict[int, float] = {src_id: 0.0}
            while heap:
                cost, nid, path = heapq.heappop(heap)
                if nid == dst_id:
                    return cost, path
                if cost > best.get(nid, float("inf")):
                    continue
                nbrs = list(fwd.get(nid, []))
                if undirected:
                    nbrs.extend((p, f"{et}(rev)", w) for p, et, w in rev.get(nid, []))
                for nxt, etype, w in nbrs:
                    if nxt not in nodes:
                        continue
                    nc = cost + w
                    if nc < best.get(nxt, float("inf")):
                        best[nxt] = nc
                        heapq.heappush(heap, (nc, nxt, path + [(nxt, etype)]))
            return None

        mode = "directed"
        res = _dijkstra(undirected=False)
        if res is None:
            res = _dijkstra(undirected=True)
            mode = "undirected" if res is not None else "none"

        if res is None:
            return {
                "ok": True,
                "found": False,
                "mode": "none",
                "project": source["project_name"],
                "source": self._public_symbol(source),
                "target": self._public_symbol(target),
                "path": [],
            }

        total_cost, raw_path = res
        path_nodes = []
        for nid, etype in raw_path:
            item = self._public_symbol(nodes[nid])
            item["via_edge"] = etype
            path_nodes.append(item)

        return {
            "ok": True,
            "found": True,
            "mode": mode,
            "project": source["project_name"],
            "source_match": src_mode,
            "target_match": dst_mode,
            "total_cost": round(total_cost, 3),
            "hops": max(0, len(path_nodes) - 1),
            "path": path_nodes,
        }

    def list_projects(self) -> list[dict[str, Any]]:
        """List all indexed code graph projects with symbol and edge counts."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    p.name,
                    p.root_path,
                    p.updated_at,
                    (SELECT COUNT(*) FROM graph_symbols s WHERE s.project_id = p.id) AS symbols_count,
                    (SELECT COUNT(*) FROM graph_edges e WHERE e.project_id = p.id) AS edges_count
                FROM graph_projects p
                ORDER BY p.updated_at DESC
                """
            ).fetchall()
        return [
            {
                "name": r["name"],
                "root_path": r["root_path"],
                "symbols_count": int(r["symbols_count"]),
                "edges_count": int(r["edges_count"]),
                "updated_at": float(r["updated_at"]),
            }
            for r in rows
        ]

    def symbols_in_line_ranges(
        self,
        project: str,
        file_line_ranges: dict[str, list[tuple[int, int]]],
    ) -> list[dict[str, Any]]:
        """Return indexed symbols whose line spans overlap changed file hunks."""
        if not project or not project.strip() or not file_line_ranges:
            return []

        with self._connect() as conn:
            proj_row = self._resolve_project_row(conn, project)
            if proj_row is None:
                return []

            sym_rows = conn.execute(
                """
                SELECT
                    s.id, s.project_id, p.name AS project_name,
                    s.qualname, s.name, s.kind, s.rel_path, s.abs_path,
                    s.start_line, s.end_line, s.signature
                FROM graph_symbols s
                JOIN graph_projects p ON s.project_id = p.id
                WHERE s.project_id = ?
                """,
                (int(proj_row["id"]),),
            ).fetchall()

        normalized_targets: list[tuple[str, list[tuple[int, int]]]] = []
        for raw_rel, ranges in file_line_ranges.items():
            norm = raw_rel.replace("\\", "/").lstrip("./")
            if norm and ranges:
                normalized_targets.append((norm, ranges))

        matched: dict[int, dict[str, Any]] = {}
        for row in sym_rows:
            sym_rel = str(row["rel_path"]).replace("\\", "/").lstrip("./")
            sym_start = int(row["start_line"])
            sym_end = int(row["end_line"])
            for ch_rel, ranges in normalized_targets:
                if (
                    sym_rel == ch_rel
                    or ch_rel.endswith("/" + sym_rel)
                    or sym_rel.endswith("/" + ch_rel)
                ):
                    if any(sym_start <= h_end and sym_end >= h_start for h_start, h_end in ranges):
                        sid = int(row["id"])
                        if sid not in matched:
                            matched[sid] = self._public_symbol(dict(row))
                        break

        return sorted(
            matched.values(),
            key=lambda s: (s["rel_path"], int(s["start_line"]), s["qualname"]),
        )

    def find_callers_by_target_names(
        self,
        project: str,
        target_names: list[str],
    ) -> list[dict[str, Any]]:
        """Return active callers whose extracted call/inherit edges reference deleted target names."""
        clean_names = sorted({n.strip() for n in target_names if n and n.strip()})
        if not project or not project.strip() or not clean_names:
            return []

        with self._connect() as conn:
            proj_row = self._resolve_project_row(conn, project)
            if proj_row is None:
                return []

            rows = conn.execute(
                """
                SELECT
                    s.id, s.project_id, p.name AS project_name,
                    s.qualname, s.name, s.kind, s.rel_path, s.abs_path,
                    s.start_line, s.end_line, s.signature,
                    e.dst_name
                FROM graph_edges e
                JOIN graph_symbols s ON e.src_symbol_id = s.id
                JOIN graph_projects p ON s.project_id = p.id
                WHERE e.project_id = ?
                """,
                (int(proj_row["id"]),),
            ).fetchall()

        target_set = set(clean_names)
        callers: dict[int, dict[str, Any]] = {}
        for row in rows:
            dst_name = str(row["dst_name"])
            tail = dst_name.rsplit(".", 1)[-1]
            if dst_name not in target_set and tail not in target_set:
                continue
            sid = int(row["id"])
            entry = callers.get(sid)
            if entry is None:
                entry = self._public_symbol(dict(row))
                entry["triggered_by"] = [dst_name]
                callers[sid] = entry
            elif dst_name not in entry["triggered_by"]:
                entry["triggered_by"].append(dst_name)

        return sorted(
            callers.values(),
            key=lambda s: (s["rel_path"], int(s["start_line"]), s["qualname"]),
        )

    def subgraph(
        self,
        project: str | None = None,
        symbol_query: str = "",
        max_depth: int = 2,
        direction: str = "both",
        max_nodes: int = 40,
    ) -> dict[str, Any]:
        """Return a bounded node-link neighborhood subgraph for interactive Dashboard visualization."""
        projects = self.list_projects()
        if not projects:
            return {"ok": False, "error": "No code graph projects indexed yet.", "nodes": [], "edges": []}

        proj_name = (project or "").strip() or projects[0]["name"]
        with self._connect() as conn:
            proj_row = self._resolve_project_row(conn, proj_name)
        if proj_row is None:
            return {"ok": False, "error": f"Project '{proj_name}' not found.", "nodes": [], "edges": []}

        pid = int(proj_row["id"])
        nodes_by_id, fwd, rev = self._load_project_graph(pid)
        if not nodes_by_id:
            return {"ok": True, "project": proj_row["name"], "target": None, "nodes": [], "edges": []}

        node_cap = max(4, min(80, int(max_nodes)))
        target_info: dict[str, Any] | None = None
        selected_ids: set[int] = set()
        depth_map: dict[int, int] = {}

        if symbol_query and symbol_query.strip():
            blast = self.blast_radius(
                symbol_query.strip(),
                project=proj_row["name"],
                max_depth=max(1, min(4, int(max_depth))),
                direction=direction,
            )
            if blast.get("ok"):
                target_info = blast["target"]
                tid = int(target_info["id"])
                selected_ids.add(tid)
                depth_map[tid] = 0
                for item in blast.get("impacted", []):
                    if len(selected_ids) >= node_cap:
                        break
                    nid = int(item["id"])
                    selected_ids.add(nid)
                    depth_map[nid] = int(item.get("depth", 1))

        if not selected_ids:
            # Hub overview: rank symbols by total resolved degree
            ranked = sorted(
                nodes_by_id.keys(),
                key=lambda nid: (len(rev.get(nid, [])) + len(fwd.get(nid, []))),
                reverse=True,
            )[:node_cap]
            selected_ids = set(ranked)
            if ranked:
                target_info = self._public_symbol(nodes_by_id[ranked[0]])
                depth_map[ranked[0]] = 0

        ui_nodes: list[dict[str, Any]] = []
        for nid in selected_ids:
            if nid not in nodes_by_id:
                continue
            pub = self._public_symbol(nodes_by_id[nid])
            pub["depth"] = depth_map.get(nid, 1)
            pub["in_degree"] = len(rev.get(nid, []))
            pub["out_degree"] = len(fwd.get(nid, []))
            ui_nodes.append(pub)
        ui_nodes.sort(key=lambda n: (n["depth"], -(n["in_degree"] + n["out_degree"]), n["qualname"]))

        ui_edges: list[dict[str, Any]] = []
        seen_e: set[tuple[int, int, str]] = set()
        for src in selected_ids:
            for dst, etype, weight in fwd.get(src, []):
                if dst in selected_ids and (src, dst, etype) not in seen_e:
                    seen_e.add((src, dst, etype))
                    ui_edges.append(
                        {"source": src, "target": dst, "type": etype, "weight": round(weight, 2)}
                    )

        return {
            "ok": True,
            "project": proj_row["name"],
            "target": target_info,
            "nodes": ui_nodes,
            "edges": ui_edges,
        }

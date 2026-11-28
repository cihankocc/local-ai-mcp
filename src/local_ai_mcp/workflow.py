"""Compound zero-overhead workflow helpers combining RAG, AST Code Graph, Memory, and Git."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path
from typing import Any

from . import runtimes, ts_ast
from .code_graph import (
    CODE_EXTS,
    PY_EXTS,
    CodeGraphIndex,
    _extract_python_symbols,
)
from .memory import EpisodicMemory
from .rag import LocalRAGIndex

_DIFF_HUNK_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,(\d+))?\s+@@")


def _compact_symbol(item: dict[str, Any]) -> dict[str, Any]:
    out = {
        "qualname": item.get("qualname"),
        "kind": item.get("kind"),
        "rel_path": item.get("rel_path"),
        "start_line": item.get("start_line"),
    }
    if "depth" in item:
        out["depth"] = item["depth"]
    if "cost" in item:
        out["cost"] = item["cost"]
    return out


def _compact_rag_hit(hit: dict[str, Any], snippet_cap: int) -> dict[str, Any]:
    raw_snippet = str(hit.get("snippet") or "")
    snippet = (
        raw_snippet[:snippet_cap].rstrip() + "..."
        if snippet_cap > 0 and len(raw_snippet) > snippet_cap
        else raw_snippet
    )
    return {
        "rel_path": hit.get("rel_path"),
        "start_line": hit.get("start_line"),
        "end_line": hit.get("end_line"),
        "score": hit.get("score"),
        "snippet": snippet,
    }


def _compact_episode(ep: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": ep.get("id"),
        "kind": ep.get("kind"),
        "title": ep.get("title"),
        "q_value": ep.get("q_value"),
        "score": ep.get("score"),
        "solution": ep.get("solution"),
    }
    rc = str(ep.get("root_cause") or "")
    if rc:
        out["root_cause"] = rc[:240].rstrip() + "..." if len(rc) > 240 else rc
    return out


def build_context_pack(
    rag_index: LocalRAGIndex,
    code_graph: CodeGraphIndex,
    memory: EpisodicMemory,
    query: str,
    project: str | None = None,
    collection: str | None = None,
    repo_path: str | None = None,
    symbol_query: str | None = None,
    top_k_rag: int = 4,
    top_k_memory: int = 2,
    max_depth: int = 2,
    max_chars_per_snippet: int = 400,
) -> dict[str, Any]:
    """Retrieve RAG snippets, code graph blast radius, and Q-memory episodes in one call."""
    if not query or not query.strip():
        return {"ok": False, "error": "query must not be empty."}

    t0 = time.perf_counter()
    q_clean = query.strip()
    notes: list[str] = []
    snippet_cap = max(80, int(max_chars_per_snippet))

    if repo_path and repo_path.strip():
        rp = Path(repo_path).expanduser().resolve()
        if rp.exists() and rp.is_dir():
            eff_name = (project or collection or rp.name).strip() or "default"
            if not project:
                project = eff_name
            col_name_init = (collection or project or eff_name).strip()
            try:
                existing_cols = {c["name"] for c in rag_index.list_collections()}
                if col_name_init and col_name_init not in existing_cols:
                    rag_index.index_directory(str(rp), collection=col_name_init)
                    notes.append(f"Auto-indexed RAG collection '{col_name_init}' from repo_path.")
            except Exception as exc:
                notes.append(f"RAG auto-index skipped: {exc}")
            try:
                existing_projs = {p["name"] for p in code_graph.list_projects()}
                if eff_name not in existing_projs:
                    code_graph.index_project(str(rp), project=eff_name)
                    notes.append(f"Auto-indexed code graph project '{eff_name}' from repo_path.")
            except Exception as exc:
                notes.append(f"Code graph auto-index skipped: {exc}")
        else:
            notes.append(f"repo_path does not exist: {rp}")

    # 1. Local semantic RAG hits (strictly collection-scoped when target specified)
    rag_hits: list[dict[str, Any]] = []
    col_target = (collection or project or "").strip() or None
    try:
        rag_res = rag_index.search(
            q_clean,
            collection=col_target,
            top_k=max(1, int(top_k_rag)),
            max_chars=snippet_cap,
        )
        if col_target and rag_res.get("count", 0) == 0:
            notes.append(f"RAG collection '{col_target}' had 0 matching hits.")
        for hit in rag_res.get("hits", []):
            rag_hits.append(_compact_rag_hit(hit, snippet_cap))
    except Exception as exc:
        notes.append(f"RAG lookup skipped: {exc}")

    # 2. Code Graph impact around symbol_query or query
    graph_impact: dict[str, Any] | None = None
    try:
        projects = code_graph.list_projects()
        if projects:
            sym_q = (symbol_query or q_clean).strip()
            blast = code_graph.blast_radius(
                sym_q,
                project=project,
                max_depth=max(1, int(max_depth)),
                direction="both",
            )
            if blast.get("ok"):
                graph_impact = {
                    "project": blast.get("project"),
                    "match_mode": blast.get("match_mode"),
                    "direction": blast.get("direction"),
                    "target": _compact_symbol(blast["target"]),
                    "impacted_count": int(blast.get("impacted_count", 0)),
                    "impacted": [_compact_symbol(x) for x in blast.get("impacted", [])[:10]],
                }
            elif blast.get("error"):
                notes.append(f"Code graph miss: {blast['error']}")
        else:
            notes.append("Code graph has no indexed projects yet.")
    except Exception as exc:
        notes.append(f"Code graph lookup skipped: {exc}")

    # 3. Episodic Q-memory recall (project-scoped first, then global fallback)
    memory_episodes: list[dict[str, Any]] = []
    try:
        mem_res = memory.recall(q_clean, project=project, top_k=max(1, int(top_k_memory)))
        if project and project.strip() and mem_res.get("count", 0) == 0:
            mem_res = memory.recall(q_clean, project=None, top_k=max(1, int(top_k_memory)))
            if mem_res.get("count", 0) > 0:
                notes.append(f"Memory had 0 hits for project '{project}'; included global episodes.")
        memory_episodes = [_compact_episode(ep) for ep in mem_res.get("episodes", [])]
    except Exception as exc:
        notes.append(f"Memory recall skipped: {exc}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": True,
        "query": q_clean,
        "project": project,
        "rag_hits": rag_hits,
        "graph_impact": graph_impact,
        "memory_episodes": memory_episodes,
        "notes": notes,
        "summary": {
            "rag_count": len(rag_hits),
            "impacted_count": int(graph_impact["impacted_count"]) if graph_impact else 0,
            "memory_count": len(memory_episodes),
            "elapsed_ms": elapsed_ms,
        },
    }


def _parse_unified_diff_hunks(diff_text: str) -> tuple[dict[str, list[tuple[int, int]]], set[str]]:
    """Parse `git diff -U0` output into `{rel_path: [(start, end), ...]}` and deleted files."""
    file_ranges: dict[str, list[tuple[int, int]]] = {}
    deleted_files: set[str] = set()
    current_file: str | None = None
    last_old_file: str | None = None

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("--- "):
            old_part = raw_line[4:].strip().strip('"')
            if old_part.startswith("a/"):
                old_part = old_part[2:]
            last_old_file = None if old_part == "/dev/null" else old_part.replace("\\", "/")
        elif raw_line.startswith("+++ "):
            path_part = raw_line[4:].strip().strip('"')
            if path_part == "/dev/null":
                if last_old_file:
                    deleted_files.add(last_old_file)
                current_file = None
                continue
            if path_part.startswith("b/"):
                path_part = path_part[2:]
            current_file = path_part.replace("\\", "/")
            file_ranges.setdefault(current_file, [])
        elif raw_line.startswith("@@ ") and current_file is not None:
            m = _DIFF_HUNK_RE.match(raw_line)
            if not m:
                continue
            start = max(1, int(m.group(1)))
            count = int(m.group(2)) if m.group(2) is not None else 1
            end = start if count == 0 else (start + count - 1)
            file_ranges[current_file].append((start, end))

    return {k: v for k, v in file_ranges.items() if v}, deleted_files


def _list_untracked_code_files(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "--others", "--exclude-standard"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        timeout=15.0,
        creationflags=runtimes._win_creationflags(),
    )
    if proc.returncode != 0:
        return []
    out: list[str] = []
    for raw in (proc.stdout or "").splitlines():
        rel = raw.strip().replace("\\", "/")
        if rel and Path(rel).suffix.lower() in CODE_EXTS:
            out.append(rel)
    return out


def _git_show_text(repo_root: Path, spec: str) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", spec],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        timeout=15.0,
        creationflags=runtimes._win_creationflags(),
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _extract_symbols_for_text(text: str, rel_path: str, abs_path: str) -> list[dict[str, Any]]:
    ext = Path(rel_path).suffix.lower()
    if ext in PY_EXTS:
        syms, _ = _extract_python_symbols(text, rel_path, abs_path)
        return syms
    ts_res = ts_ast.extract_tree_sitter_symbols(text, rel_path, abs_path, ext)
    if ts_res is not None:
        return ts_res[0]
    return []


def _run_git_diff(repo_root: Path, base_ref: str, staged: bool) -> tuple[bool, str, str]:
    base_cmd = ["git", "-C", str(repo_root), "diff"]
    if staged:
        args = base_cmd + ["--cached", "-U0"]
    else:
        args = base_cmd + ["-U0", base_ref]

    proc = subprocess.run(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        timeout=15.0,
        creationflags=runtimes._win_creationflags(),
    )
    if proc.returncode != 0 and not staged and base_ref == "HEAD":
        # Fallback for repositories with no commits yet
        fallback = subprocess.run(
            base_cmd + ["-U0"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            timeout=15.0,
            creationflags=runtimes._win_creationflags(),
        )
        if fallback.returncode == 0:
            return True, fallback.stdout or "", ""

    if proc.returncode != 0:
        return False, "", (proc.stderr or proc.stdout or f"git diff exited {proc.returncode}").strip()
    return True, proc.stdout or "", ""


def analyze_git_diff_impact(
    code_graph: CodeGraphIndex,
    memory: EpisodicMemory,
    repo_path: str,
    project: str | None = None,
    base_ref: str = "HEAD",
    staged: bool = False,
    max_depth: int = 3,
    auto_index: bool = True,
    include_memory: bool = True,
) -> dict[str, Any]:
    """Analyze changed functions/classes in `git diff` and find impacted callers via Dijkstra."""
    t0 = time.perf_counter()
    root = Path(repo_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        return {"ok": False, "error": f"Repository directory does not exist: {root}"}

    diff_ok, diff_text, diff_err = _run_git_diff(root, base_ref=base_ref or "HEAD", staged=staged)
    if not diff_ok:
        return {"ok": False, "error": f"git diff failed: {diff_err}"}

    file_line_ranges, deleted_files = _parse_unified_diff_hunks(diff_text)
    untracked_files = [] if staged else _list_untracked_code_files(root)
    untracked_set = set(untracked_files)
    for rel in untracked_files:
        file_line_ranges.setdefault(rel, [(1, 10**9)])

    changed_files = sorted(set(file_line_ranges.keys()) | deleted_files)
    proj_name = (project or root.name).strip() or "default"

    if not changed_files:
        return {
            "ok": True,
            "repo_path": str(root),
            "project": proj_name,
            "staged": bool(staged),
            "base_ref": base_ref,
            "changed_files": [],
            "changed_symbols": [],
            "removed_symbols": [],
            "impacted_callers": [],
            "broken_callers": [],
            "impacted_files": [],
            "memory_episodes": [],
            "risk_level": "none",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    notes: list[str] = []
    if auto_index:
        try:
            code_graph.index_project(str(root), project=proj_name)
        except Exception as exc:
            notes.append(f"Auto-index skipped: {exc}")

    # Detect deleted/renamed symbols by comparing base_ref version against new version
    old_ref = "HEAD" if staged else (base_ref or "HEAD")
    removed_symbols: list[dict[str, Any]] = []
    for rel in changed_files:
        if rel in untracked_set or Path(rel).suffix.lower() not in CODE_EXTS:
            continue
        old_text = _git_show_text(root, f"{old_ref}:{rel}")
        if not old_text:
            continue
        old_syms = _extract_symbols_for_text(old_text, rel, str(root / rel))
        if not old_syms:
            continue
        if rel in deleted_files:
            new_syms: list[dict[str, Any]] = []
        else:
            new_text = (
                _git_show_text(root, f":{rel}")
                if staged
                else (
                    (root / rel).read_text(encoding="utf-8", errors="replace")
                    if (root / rel).is_file()
                    else ""
                )
            )
            new_syms = _extract_symbols_for_text(new_text, rel, str(root / rel)) if new_text else []
        new_names = {s["name"] for s in new_syms}
        new_quals = {s["qualname"] for s in new_syms}
        for sym in old_syms:
            if sym["name"] not in new_names and sym["qualname"] not in new_quals:
                removed_symbols.append(
                    {
                        "name": sym["name"],
                        "qualname": sym["qualname"],
                        "kind": sym["kind"],
                        "rel_path": rel,
                        "start_line": sym["start_line"],
                    }
                )

    changed_symbols = code_graph.symbols_in_line_ranges(proj_name, file_line_ranges)
    changed_qualnames = {s["qualname"] for s in changed_symbols}

    caller_map: dict[str, dict[str, Any]] = {}
    depth_limit = max(1, int(max_depth))
    for sym in changed_symbols[:20]:
        blast = code_graph.blast_radius(
            sym["qualname"],
            project=proj_name,
            max_depth=depth_limit,
            direction="callers",
        )
        if not blast.get("ok"):
            continue
        for hit in blast.get("impacted", []):
            qual = str(hit["qualname"])
            if qual in changed_qualnames:
                continue
            existing = caller_map.get(qual)
            if existing is None:
                entry = _compact_symbol(hit)
                entry["triggered_by"] = [sym["qualname"]]
                caller_map[qual] = entry
            else:
                if int(hit["depth"]) < int(existing["depth"]):
                    existing["depth"] = hit["depth"]
                if float(hit["cost"]) < float(existing["cost"]):
                    existing["cost"] = hit["cost"]
                if sym["qualname"] not in existing["triggered_by"]:
                    existing["triggered_by"].append(sym["qualname"])

    broken_callers_raw = code_graph.find_callers_by_target_names(
        proj_name, [r["name"] for r in removed_symbols]
    )
    broken_callers: list[dict[str, Any]] = []
    for bc in broken_callers_raw:
        entry = _compact_symbol(bc)
        entry["triggered_by"] = bc.get("triggered_by", [])
        broken_callers.append(entry)

    impacted_callers = sorted(
        caller_map.values(),
        key=lambda x: (float(x.get("cost", 0.0)), int(x.get("depth", 0)), str(x.get("qualname", ""))),
    )
    impacted_files = sorted(
        {
            str(c["rel_path"])
            for c in [*impacted_callers, *broken_callers]
            if c.get("rel_path")
        }
    )

    if broken_callers or len(impacted_callers) >= 6 or len(impacted_files) >= 3:
        risk_level = "high"
    elif not impacted_callers:
        risk_level = "low"
    else:
        risk_level = "medium"

    impacted_callers_total = len(impacted_callers)
    if impacted_callers_total > 25:
        impacted_callers = impacted_callers[:25]

    memory_episodes: list[dict[str, Any]] = []
    if include_memory:
        stems = [Path(f).stem for f in changed_files[:6]]
        sym_names = [str(s["name"]) for s in changed_symbols[:8]] + [
            str(r["name"]) for r in removed_symbols[:4]
        ]
        mem_query = " ".join(stems + sym_names).strip()
        if mem_query:
            try:
                mem_res = memory.recall(mem_query, project=None, top_k=3)
                memory_episodes = [_compact_episode(ep) for ep in mem_res.get("episodes", [])]
            except Exception as exc:
                notes.append(f"Memory recall skipped: {exc}")

    out: dict[str, Any] = {
        "ok": True,
        "repo_path": str(root),
        "project": proj_name,
        "staged": bool(staged),
        "base_ref": base_ref,
        "changed_files": changed_files,
        "changed_symbols": [_compact_symbol(s) for s in changed_symbols],
        "removed_symbols": removed_symbols,
        "impacted_callers": impacted_callers,
        "broken_callers": broken_callers,
        "impacted_files": impacted_files,
        "memory_episodes": memory_episodes,
        "risk_level": risk_level,
        "notes": notes,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    if impacted_callers_total > 25:
        out["impacted_callers_total"] = impacted_callers_total
    return out

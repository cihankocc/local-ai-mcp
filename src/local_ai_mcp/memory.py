"""Q-learning episodic engineering memory backed by local embeddings and SQLite."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import config, runtimes
from .rag import _normalize_vector


def _clamp(val: float, lo: float = -2.0, hi: float = 2.0) -> float:
    return max(lo, min(hi, float(val)))


class EpisodicMemory:
    """Stores engineering errors, fixes, and decisions with Bellman Q-value reinforcement."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else config.BRAIN_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embed_fn = embed_fn or (lambda texts: runtimes.embed_texts(texts))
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
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    problem TEXT NOT NULL,
                    root_cause TEXT NOT NULL,
                    solution TEXT NOT NULL,
                    project TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    q_value REAL NOT NULL,
                    hits INTEGER NOT NULL,
                    successes INTEGER NOT NULL,
                    failures INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_used_at REAL NOT NULL,
                    embedding BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS episode_links (
                    src_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
                    dst_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
                    q_edge REAL NOT NULL,
                    PRIMARY KEY(src_id, dst_id)
                );
                CREATE TABLE IF NOT EXISTS lab_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tool TEXT NOT NULL,
                    lang TEXT NOT NULL,
                    ok INTEGER NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ep_kind ON episodes(kind);
                CREATE INDEX IF NOT EXISTS idx_ep_proj ON episodes(project);
                CREATE INDEX IF NOT EXISTS idx_lab_runs_created ON lab_runs(created_at DESC);
                CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                    title,
                    problem,
                    root_cause,
                    solution,
                    project,
                    tags_json,
                    tokenize="unicode61 tokenchars '_'"
                );
                CREATE TRIGGER IF NOT EXISTS trg_episodes_ai AFTER INSERT ON episodes BEGIN
                    INSERT INTO episodes_fts(rowid, title, problem, root_cause, solution, project, tags_json)
                    VALUES (new.id, new.title, new.problem, new.root_cause, new.solution, new.project, new.tags_json);
                END;
                CREATE TRIGGER IF NOT EXISTS trg_episodes_ad AFTER DELETE ON episodes BEGIN
                    DELETE FROM episodes_fts WHERE rowid = old.id;
                END;
                CREATE TRIGGER IF NOT EXISTS trg_episodes_au AFTER UPDATE ON episodes BEGIN
                    DELETE FROM episodes_fts WHERE rowid = old.id;
                    INSERT INTO episodes_fts(rowid, title, problem, root_cause, solution, project, tags_json)
                    VALUES (new.id, new.title, new.problem, new.root_cause, new.solution, new.project, new.tags_json);
                END;
                """
            )
            ep_cnt = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
            fts_cnt = int(conn.execute("SELECT COUNT(*) FROM episodes_fts").fetchone()[0])
            if ep_cnt != fts_cnt:
                conn.execute(
                    """
                    INSERT INTO episodes_fts(rowid, title, problem, root_cause, solution, project, tags_json)
                    SELECT id, title, problem, root_cause, solution, project, tags_json
                    FROM episodes
                    WHERE id NOT IN (SELECT rowid FROM episodes_fts)
                    """
                )

    def record(
        self,
        title: str,
        problem: str,
        solution: str,
        root_cause: str = "",
        kind: str = "error",
        project: str = "",
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Record a new engineering episode or reinforce a near-duplicate (>= 0.93 cosine)."""
        kind_clean = (kind or "error").strip() or "error"
        title_clean = title.strip()
        problem_clean = problem.strip()
        cause_clean = (root_cause or "").strip()
        solution_clean = solution.strip()
        project_clean = (project or "").strip()
        tags_list = [str(t).strip() for t in (tags or []) if str(t).strip()]
        tags_json = json.dumps(tags_list, ensure_ascii=False)

        if not title_clean or not problem_clean or not solution_clean:
            return {"ok": False, "error": "title, problem, and solution must be non-empty."}

        card = (
            f"search_document: [{kind_clean}] {title_clean}\n"
            f"Problem: {problem_clean}\n"
            f"Cause: {cause_clean}\n"
            f"Solution: {solution_clean}"
        )
        offline_mode = False
        try:
            vec = _normalize_vector(self.embed_fn([card])[0])
            dim = vec.shape[0]
            vec_bytes = vec.tobytes()
        except Exception:
            offline_mode = True
            vec = np.empty(0, dtype=np.float32)
            dim = 0
            vec_bytes = b""
        now = time.time()

        with self._connect() as conn:
            existing_rows = conn.execute(
                "SELECT id, kind, title, q_value, project, embedding FROM episodes"
            ).fetchall()

            best_dup: tuple[float, sqlite3.Row] | None = None
            link_candidates: list[tuple[int, float]] = []

            for row in existing_rows:
                if dim == 0:
                    if (
                        row["kind"] == kind_clean
                        and str(row["title"]).strip().lower() == title_clean.lower()
                    ):
                        best_dup = (1.0, row)
                        break
                    continue
                arr = np.frombuffer(row["embedding"], dtype=np.float32)
                if arr.shape[0] != dim:
                    continue
                cos = float(np.dot(arr, vec))
                if row["kind"] == kind_clean and cos >= 0.93:
                    if best_dup is None or cos > best_dup[0]:
                        best_dup = (cos, row)
                if cos >= 0.72:
                    link_candidates.append((int(row["id"]), cos))

            if best_dup is not None:
                sim, row = best_dup
                ep_id = int(row["id"])
                q_old = float(row["q_value"])
                q_new = _clamp(q_old + 0.15 * (1.0 - q_old))
                proj_final = project_clean or row["project"]
                final_emb = vec_bytes if dim > 0 else bytes(row["embedding"])
                conn.execute(
                    """
                    UPDATE episodes
                    SET title = ?, problem = ?, root_cause = ?, solution = ?,
                        project = ?, tags_json = ?, q_value = ?, updated_at = ?,
                        last_used_at = ?, embedding = ?
                    WHERE id = ?
                    """,
                    (
                        title_clean,
                        problem_clean,
                        cause_clean,
                        solution_clean,
                        proj_final,
                        tags_json,
                        q_new,
                        now,
                        now,
                        final_emb,
                        ep_id,
                    ),
                )
                return {
                    "ok": True,
                    "action": "reinforced",
                    "episode_id": ep_id,
                    "q_value": round(q_new, 4),
                    "similarity": round(sim, 4),
                    "links_created": 0,
                    "offline_mode": offline_mode,
                }

            cur = conn.execute(
                """
                INSERT INTO episodes(
                    kind, title, problem, root_cause, solution, project, tags_json,
                    q_value, hits, successes, failures, created_at, updated_at,
                    last_used_at, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?, ?, ?, ?)
                """,
                (
                    kind_clean,
                    title_clean,
                    problem_clean,
                    cause_clean,
                    solution_clean,
                    project_clean,
                    tags_json,
                    0.50,
                    now,
                    now,
                    now,
                    vec_bytes,
                ),
            )
            new_id = int(cur.lastrowid)

            links_created = 0
            for other_id, cos in link_candidates:
                if other_id == new_id:
                    continue
                conn.execute(
                    "INSERT OR REPLACE INTO episode_links(src_id, dst_id, q_edge) VALUES (?, ?, ?)",
                    (new_id, other_id, cos),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO episode_links(src_id, dst_id, q_edge) VALUES (?, ?, ?)",
                    (other_id, new_id, cos),
                )
                links_created += 1

        return {
            "ok": True,
            "action": "created",
            "episode_id": new_id,
            "q_value": 0.5,
            "links_created": links_created,
            "offline_mode": offline_mode,
        }

    @staticmethod
    def _build_fts_query(query: str) -> str:
        seen: set[str] = set()
        terms: list[str] = []
        for tok in re.findall(r"[A-Za-z0-9_]+", query):
            low = tok.lower()
            if len(low) >= 2 and low not in seen:
                seen.add(low)
                terms.append(f'"{low}"')
        return " OR ".join(terms[:20])

    def recall(
        self,
        query: str,
        kind: str | None = None,
        project: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Recall past episodes via dense semantic + FTS5 BM25 fusion (with offline BM25 fallback)."""
        if not query or not query.strip():
            return {"ok": False, "error": "query must not be empty", "episodes": []}

        q_clean = query.strip()
        q_vec: np.ndarray | None = None
        dim = 0
        fallback_note: str | None = None
        try:
            q_vec = _normalize_vector(self.embed_fn([f"search_query: {q_clean}"])[0])
            dim = q_vec.shape[0]
        except Exception as exc:
            fallback_note = f"Dense embedder unavailable ({exc}); served FTS5 BM25 memory recall."

        now = time.time()
        clauses: list[str] = []
        params: list[Any] = []
        if kind and kind.strip():
            clauses.append("kind = ?")
            params.append(kind.strip())
        if project and project.strip():
            clauses.append("project = ?")
            params.append(project.strip())

        sql = "SELECT * FROM episodes"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        fts_query = self._build_fts_query(q_clean)
        bm25_ranks: dict[int, int] = {}

        with self._connect() as conn:
            if fts_query:
                fts_sql = """
                    SELECT e.id AS ep_id, bm25(episodes_fts) AS b_raw
                    FROM episodes_fts
                    JOIN episodes e ON episodes_fts.rowid = e.id
                    WHERE episodes_fts MATCH ?
                """
                fts_params: list[Any] = [fts_query]
                if kind and kind.strip():
                    fts_sql += " AND e.kind = ?"
                    fts_params.append(kind.strip())
                if project and project.strip():
                    fts_sql += " AND e.project = ?"
                    fts_params.append(project.strip())
                fts_sql += " ORDER BY b_raw ASC LIMIT 50"
                try:
                    for rank_idx, frow in enumerate(conn.execute(fts_sql, tuple(fts_params)).fetchall(), 1):
                        bm25_ranks[int(frow["ep_id"])] = rank_idx
                except sqlite3.OperationalError:
                    pass

            rows = conn.execute(sql, tuple(params)).fetchall()
            if not rows:
                out_empty: dict[str, Any] = {
                    "ok": True,
                    "query": query,
                    "mode": "bm25_offline" if q_vec is None else "hybrid",
                    "count": 0,
                    "episodes": [],
                }
                if fallback_note:
                    out_empty["note"] = fallback_note
                return out_empty

            scored: list[tuple[float, float, sqlite3.Row]] = []
            for row in rows:
                ep_id = int(row["id"])
                b_rank = bm25_ranks.get(ep_id)
                q_sig = 1.0 / (1.0 + math.exp(-float(row["q_value"])))
                age_days = max(0.0, (now - float(row["last_used_at"])) / 86400.0)
                recency = math.exp(-age_days / 90.0)

                if q_vec is not None:
                    arr = np.frombuffer(row["embedding"], dtype=np.float32)
                    if arr.shape[0] == dim and dim > 0:
                        cos = float(np.dot(arr, q_vec))
                    elif b_rank is not None:
                        cos = 1.0 / (1.0 + 0.25 * float(b_rank))
                    else:
                        continue
                    min_cos = 0.64 if dim >= 64 else 0.20
                    if cos < min_cos and b_rank is None:
                        continue
                    bm25_bonus = (0.06 / (1.0 + float(b_rank))) if b_rank is not None else 0.0
                    score = 0.65 * cos + 0.25 * q_sig + 0.10 * recency + bm25_bonus
                else:
                    if b_rank is None:
                        continue
                    bm25_sim = 1.0 / (1.0 + 0.2 * float(b_rank - 1))
                    cos = bm25_sim
                    score = 0.65 * bm25_sim + 0.25 * q_sig + 0.10 * recency
                scored.append((score, cos, row))

            scored.sort(key=lambda item: item[0], reverse=True)
            k = max(1, int(top_k))
            top_items = scored[:k]

            episodes_out: list[dict[str, Any]] = []
            for score, cos, row in top_items:
                ep_id = int(row["id"])
                conn.execute(
                    "UPDATE episodes SET hits = hits + 1, last_used_at = ? WHERE id = ?",
                    (now, ep_id),
                )
                linked_rows = conn.execute(
                    """
                    SELECT e.id, e.kind, e.title, e.q_value, l.q_edge
                    FROM episode_links l
                    JOIN episodes e ON e.id = l.dst_id
                    WHERE l.src_id = ?
                    ORDER BY l.q_edge DESC
                    LIMIT 2
                    """,
                    (ep_id,),
                ).fetchall()
                linked = [
                    {
                        "id": int(lr["id"]),
                        "kind": lr["kind"],
                        "title": lr["title"],
                        "q_value": round(float(lr["q_value"]), 4),
                        "q_edge": round(float(lr["q_edge"]), 4),
                    }
                    for lr in linked_rows
                ]
                ep_item: dict[str, Any] = {
                    "id": ep_id,
                    "score": round(score, 4),
                    "cosine": round(cos, 4),
                    "q_value": round(float(row["q_value"]), 4),
                    "kind": row["kind"],
                    "title": row["title"],
                    "problem": row["problem"],
                    "solution": row["solution"],
                    "project": row["project"],
                    "tags": json.loads(row["tags_json"]),
                    "hits": int(row["hits"]) + 1,
                    "successes": int(row["successes"]),
                    "failures": int(row["failures"]),
                    "linked_episodes": linked,
                }
                b_rank_val = bm25_ranks.get(ep_id)
                if b_rank_val is not None:
                    ep_item["bm25_rank"] = b_rank_val
                if row["root_cause"]:
                    ep_item["root_cause"] = row["root_cause"]
                episodes_out.append(ep_item)

        res: dict[str, Any] = {
            "ok": True,
            "query": query,
            "mode": "bm25_offline" if q_vec is None else "hybrid",
            "count": len(episodes_out),
            "episodes": episodes_out,
        }
        if fallback_note:
            res["note"] = fallback_note
        return res

    def feedback(self, episode_id: int, helpful: bool = True) -> dict[str, Any]:
        """Apply Bellman Q-value update to an episode and its incident links."""
        reward = 1.0 if helpful else -1.0
        now = time.time()

        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, q_value, successes, failures FROM episodes WHERE id = ?",
                (int(episode_id),),
            ).fetchone()
            if row is None:
                return {"ok": False, "error": f"Episode {episode_id} not found."}

            q_old = float(row["q_value"])
            q_new = _clamp(q_old + 0.30 * (reward - q_old))
            succ = int(row["successes"]) + (1 if helpful else 0)
            fail = int(row["failures"]) + (0 if helpful else 1)

            conn.execute(
                """
                UPDATE episodes
                SET q_value = ?, successes = ?, failures = ?, last_used_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (q_new, succ, fail, now, now, int(episode_id)),
            )

            links = conn.execute(
                "SELECT src_id, dst_id, q_edge FROM episode_links WHERE src_id = ? OR dst_id = ?",
                (int(episode_id), int(episode_id)),
            ).fetchall()
            for lk in links:
                qe_new = _clamp(float(lk["q_edge"]) + 0.15 * (reward - float(lk["q_edge"])))
                conn.execute(
                    "UPDATE episode_links SET q_edge = ? WHERE src_id = ? AND dst_id = ?",
                    (qe_new, int(lk["src_id"]), int(lk["dst_id"])),
                )

        return {
            "ok": True,
            "episode_id": int(episode_id),
            "helpful": bool(helpful),
            "q_old": round(q_old, 4),
            "q_new": round(q_new, 4),
            "links_updated": len(links),
        }

    def stats(self) -> dict[str, Any]:
        """Return aggregate counts and average Q-value across stored episodes."""
        with self._connect() as conn:
            total_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(AVG(q_value), 0.0) AS avg_q FROM episodes"
            ).fetchone()
            kind_rows = conn.execute(
                "SELECT kind, COUNT(*) AS cnt FROM episodes GROUP BY kind ORDER BY cnt DESC"
            ).fetchall()
            link_row = conn.execute("SELECT COUNT(*) AS cnt FROM episode_links").fetchone()

        return {
            "total_episodes": int(total_row["cnt"]),
            "avg_q_value": round(float(total_row["avg_q"]), 4),
            "by_kind": {r["kind"]: int(r["cnt"]) for r in kind_rows},
            "total_links": int(link_row["cnt"]) // 2,
        }

    def list_episodes(
        self,
        kind: str | None = None,
        project: str | None = None,
        limit: int = 25,
    ) -> dict[str, Any]:
        """List compact episode metadata ordered by Q-value and recency."""
        clauses: list[str] = []
        params: list[Any] = []
        if kind and kind.strip():
            clauses.append("kind = ?")
            params.append(kind.strip())
        if project and project.strip():
            clauses.append("project = ?")
            params.append(project.strip())

        sql = (
            "SELECT id, kind, title, project, q_value, hits, successes, failures, tags_json, updated_at "
            "FROM episodes"
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        k = max(1, min(200, int(limit)))
        sql += " ORDER BY q_value DESC, updated_at DESC LIMIT ?"
        params.append(k)

        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()

        episodes = [
            {
                "id": int(r["id"]),
                "kind": r["kind"],
                "title": r["title"],
                "project": r["project"],
                "q_value": round(float(r["q_value"]), 4),
                "hits": int(r["hits"]),
                "successes": int(r["successes"]),
                "failures": int(r["failures"]),
                "tags": json.loads(r["tags_json"]),
                "updated_at": float(r["updated_at"]),
            }
            for r in rows
        ]
        return {"ok": True, "count": len(episodes), "episodes": episodes}

    def delete_episode(self, episode_id: int) -> dict[str, Any]:
        """Delete an episode by ID (cascading incident episode_links)."""
        ep_id = int(episode_id)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM episodes WHERE id = ?", (ep_id,))
            deleted = cur.rowcount > 0
        if not deleted:
            return {"ok": False, "error": f"Episode {ep_id} not found."}
        return {"ok": True, "deleted": True, "episode_id": ep_id}

    def prune_episodes(self, max_q: float = -0.3, min_failures: int = 2) -> dict[str, Any]:
        """Delete consistently harmful/stale episodes matching max_q and min_failures."""
        q_cap = float(max_q)
        fail_floor = int(min_failures)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id FROM episodes WHERE q_value <= ? AND failures >= ? ORDER BY id",
                (q_cap, fail_floor),
            ).fetchall()
            pruned_ids = [int(r["id"]) for r in rows]
            if pruned_ids:
                placeholders = ",".join("?" for _ in pruned_ids)
                conn.execute(f"DELETE FROM episodes WHERE id IN ({placeholders})", tuple(pruned_ids))
        return {
            "ok": True,
            "pruned_count": len(pruned_ids),
            "pruned_ids": pruned_ids,
            "max_q": q_cap,
            "min_failures": fail_floor,
        }

    def manage(
        self,
        action: str = "list",
        episode_id: int | None = None,
        kind: str | None = None,
        project: str | None = None,
        limit: int = 25,
        max_q: float = -0.3,
        min_failures: int = 2,
    ) -> dict[str, Any]:
        """Dispatch list/delete/prune hygiene operations on stored episodic memory."""
        act = (action or "list").strip().lower()
        if act == "list":
            return self.list_episodes(kind=kind, project=project, limit=limit)
        if act == "delete":
            if episode_id is None:
                return {"ok": False, "error": "episode_id is required when action='delete'."}
            return self.delete_episode(episode_id=episode_id)
        if act == "prune":
            return self.prune_episodes(max_q=max_q, min_failures=min_failures)
        return {
            "ok": False,
            "error": f"Invalid action '{action}'. Expected 'list', 'delete', or 'prune'.",
        }

    def record_lab_run(
        self,
        tool: str,
        lang: str,
        ok: bool,
        summary: dict[str, Any],
        keep_latest: int = 100,
    ) -> int:
        """Persist a compact verification/autotuner/GPU optimization run for the Dashboard UI."""
        now = time.time()
        payload = json.dumps(summary, ensure_ascii=False)
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO lab_runs(tool, lang, ok, summary_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (str(tool), str(lang), 1 if ok else 0, payload, now),
            )
            run_id = int(cur.lastrowid)
            conn.execute(
                """
                DELETE FROM lab_runs
                WHERE id NOT IN (
                    SELECT id FROM lab_runs ORDER BY created_at DESC, id DESC LIMIT ?
                )
                """,
                (max(10, int(keep_latest)),),
            )
        return run_id

    def list_lab_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent C++/CUDA/GPU hardware lab runs ordered newest first."""
        k = max(1, min(100, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, tool, lang, ok, summary_json, created_at FROM lab_runs ORDER BY created_at DESC, id DESC LIMIT ?",
                (k,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                summary = json.loads(r["summary_json"])
            except Exception:
                summary = {}
            out.append(
                {
                    "id": int(r["id"]),
                    "tool": r["tool"],
                    "lang": r["lang"],
                    "ok": bool(r["ok"]),
                    "created_at": float(r["created_at"]),
                    "summary": summary,
                }
            )
        return out

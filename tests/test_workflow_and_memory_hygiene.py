"""Unit tests for memory_manage hygiene, context_pack aggregation, and git_diff_impact."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_ai_mcp import runtimes, workflow
from local_ai_mcp.code_graph import CodeGraphIndex
from local_ai_mcp.memory import EpisodicMemory
from local_ai_mcp.rag import LocalRAGIndex


def _fake_embed(texts: list[str]) -> list[list[float]]:
    vocab = [
        "ollama",
        "terminal",
        "windows",
        "popup",
        "proxy",
        "score",
        "formula",
        "weight",
        "prune",
        "cache",
        "compute",
        "handle",
    ]
    vecs: list[list[float]] = []
    for text in texts:
        low = text.lower()
        vecs.append([float(low.count(tok)) for tok in vocab])
    return vecs


def test_memory_manage_list_delete_prune(tmp_path: Path) -> None:
    mem = EpisodicMemory(db_path=tmp_path / "brain.sqlite", embed_fn=_fake_embed)

    ep1 = mem.record(
        title="Ollama terminal popup fix",
        problem="ollama terminal windows popup issue",
        root_cause="console detach",
        solution="CREATE_NO_WINDOW",
        kind="error",
        project="proj-a",
        tags=["ollama"],
    )
    ep2 = mem.record(
        title="Ollama proxy and terminal popup note",
        problem="ollama terminal windows popup proxy error",
        root_cause="proxy intercept",
        solution="trust_env=False",
        kind="error",
        project="proj-a",
        tags=["proxy"],
    )
    ep3 = mem.record(
        title="Stale cache tip",
        problem="stale prune cache mismatch",
        root_cause="outdated assumption",
        solution="ignore stale cache",
        kind="decision",
        project="proj-b",
    )

    assert ep1["ok"] and ep2["ok"] and ep3["ok"]
    assert ep2["links_created"] >= 1
    assert mem.stats()["total_episodes"] == 3
    assert mem.stats()["total_links"] >= 1

    # Penalize ep3 three times so q_value drops below -0.3 and failures >= 2
    for _ in range(3):
        fb = mem.feedback(ep3["episode_id"], helpful=False)
        assert fb["ok"] is True

    listed = mem.manage(action="list", limit=10)
    assert listed["ok"] is True
    assert listed["count"] == 3
    ids = [e["id"] for e in listed["episodes"]]
    assert ep1["episode_id"] in ids and ep3["episode_id"] in ids

    # Delete ep1 and verify cascading cleanup of episode_links
    deleted = mem.manage(action="delete", episode_id=ep1["episode_id"])
    assert deleted == {"ok": True, "deleted": True, "episode_id": ep1["episode_id"]}
    assert mem.stats()["total_links"] == 0

    missing_del = mem.manage(action="delete", episode_id=999999)
    assert missing_del["ok"] is False

    # Prune consistently negative ep3
    pruned = mem.manage(action="prune", max_q=-0.3, min_failures=2)
    assert pruned["ok"] is True
    assert ep3["episode_id"] in pruned["pruned_ids"]
    assert mem.stats()["total_episodes"] == 1


def test_context_pack_combines_rag_graph_memory(tmp_path: Path) -> None:
    repo = tmp_path / "demo"
    repo.mkdir()
    (repo / "core.py").write_text(
        "def compute_score(x: float) -> float:\n"
        '    """Compute weighted score formula."""\n'
        "    return x * 0.65 + 0.35\n",
        encoding="utf-8",
    )
    (repo / "api.py").write_text(
        "from core import compute_score\n\n"
        "def handle_request(x: float) -> float:\n"
        "    return compute_score(x) * 2.0\n",
        encoding="utf-8",
    )

    rag_idx = LocalRAGIndex(db_path=tmp_path / "rag.sqlite", embed_fn=_fake_embed)
    cg = CodeGraphIndex(db_path=tmp_path / "brain.sqlite", embed_fn=_fake_embed)
    mem = EpisodicMemory(db_path=tmp_path / "brain.sqlite", embed_fn=_fake_embed)

    rag_idx.index_directory(str(repo), collection="demo")
    cg.index_project(str(repo), project="demo")
    mem.record(
        title="Score formula float drift pitfall",
        problem="score formula weight rounding error",
        solution="Clamp inputs before applying weight",
        project="",
    )

    pack = workflow.build_context_pack(
        rag_index=rag_idx,
        code_graph=cg,
        memory=mem,
        query="score formula weight",
        project="demo",
        symbol_query="compute_score",
        top_k_rag=3,
        top_k_memory=2,
        max_depth=2,
        max_chars_per_snippet=100,
    )

    assert pack["ok"] is True
    assert pack["summary"]["rag_count"] >= 1
    assert pack["graph_impact"] is not None
    assert pack["graph_impact"]["target"]["qualname"] == "core.compute_score"
    assert pack["summary"]["impacted_count"] >= 1
    assert pack["summary"]["memory_count"] >= 1
    assert all(len(h["snippet"]) <= 103 for h in pack["rag_hits"])


def test_git_diff_impact_detects_changed_symbols_and_callers(tmp_path: Path) -> None:
    repo = tmp_path / "git_repo"
    repo.mkdir()

    def _git(*args: str) -> None:
        proc = subprocess.run(
            ["git", "-C", str(repo), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=runtimes._win_creationflags(),
        )
        assert proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr or proc.stdout}"

    core_py = repo / "core.py"
    api_py = repo / "api.py"
    core_py.write_text(
        "def helper_noop() -> int:\n"
        "    return 1\n\n"
        "def compute_score(x: float) -> float:\n"
        "    return x * 0.5\n",
        encoding="utf-8",
    )
    api_py.write_text(
        "from core import compute_score\n\n"
        "def handle_request(x: float) -> float:\n"
        "    return compute_score(x) + 1.0\n",
        encoding="utf-8",
    )

    _git("init")
    _git("config", "user.name", "Test User")
    _git("config", "user.email", "test@example.com")
    _git("add", ".")
    _git("commit", "-m", "initial")

    # Modify only compute_score in working tree
    core_py.write_text(
        "def helper_noop() -> int:\n"
        "    return 1\n\n"
        "def compute_score(x: float) -> float:\n"
        "    return x * 0.75 + 0.1\n",
        encoding="utf-8",
    )

    cg = CodeGraphIndex(db_path=tmp_path / "brain.sqlite", embed_fn=_fake_embed)
    mem = EpisodicMemory(db_path=tmp_path / "brain.sqlite", embed_fn=_fake_embed)
    mem.record(
        title="compute_score NaN guard",
        problem="compute_score formula fails on negative weight",
        solution="Sanitize x before compute_score",
        project="git_repo",
    )

    impact = workflow.analyze_git_diff_impact(
        code_graph=cg,
        memory=mem,
        repo_path=str(repo),
        project="git_repo",
        base_ref="HEAD",
        staged=False,
        max_depth=3,
        auto_index=True,
        include_memory=True,
    )

    assert impact["ok"] is True, impact
    assert impact["changed_files"] == ["core.py"]
    changed_quals = {s["qualname"] for s in impact["changed_symbols"]}
    assert "core.compute_score" in changed_quals
    assert "core.helper_noop" not in changed_quals
    caller_quals = {c["qualname"] for c in impact["impacted_callers"]}
    assert "api.handle_request" in caller_quals
    assert "api.py" in impact["impacted_files"]
    assert impact["risk_level"] == "medium"
    assert len(impact["memory_episodes"]) >= 1

    # Add an untracked code file and remove compute_score -> removed_symbols + broken_callers + high risk
    (repo / "extra.py").write_text(
        "def new_untracked_helper() -> int:\n"
        "    return 42\n",
        encoding="utf-8",
    )
    core_py.write_text(
        "def helper_noop() -> int:\n"
        "    return 1\n",
        encoding="utf-8",
    )

    broken_impact = workflow.analyze_git_diff_impact(
        code_graph=cg,
        memory=mem,
        repo_path=str(repo),
        project="git_repo",
        base_ref="HEAD",
        staged=False,
        max_depth=3,
        auto_index=True,
        include_memory=False,
    )
    assert broken_impact["ok"] is True, broken_impact
    assert "extra.py" in broken_impact["changed_files"]
    assert any(s["qualname"] == "extra.new_untracked_helper" for s in broken_impact["changed_symbols"])
    assert any(r["name"] == "compute_score" for r in broken_impact["removed_symbols"])
    assert any(c["qualname"] == "api.handle_request" for c in broken_impact["broken_callers"])
    assert broken_impact["risk_level"] == "high"


def test_context_pack_scoped_no_leak_and_repo_path_auto_index(tmp_path: Path) -> None:
    other_repo = tmp_path / "other_project"
    fresh_repo = tmp_path / "fresh_project"
    other_repo.mkdir()
    fresh_repo.mkdir()

    (other_repo / "secret.py").write_text(
        "def compute_score(x: float) -> float:\n"
        "    return x * 99.0\n",
        encoding="utf-8",
    )
    (fresh_repo / "app.py").write_text(
        "def ollama_popup_fix() -> str:\n"
        "    return 'CREATE_NO_WINDOW'\n",
        encoding="utf-8",
    )

    rag_idx = LocalRAGIndex(db_path=tmp_path / "rag_scoped.sqlite", embed_fn=_fake_embed)
    cg = CodeGraphIndex(db_path=tmp_path / "brain_scoped.sqlite", embed_fn=_fake_embed)
    mem = EpisodicMemory(db_path=tmp_path / "brain_scoped.sqlite", embed_fn=_fake_embed)

    rag_idx.index_directory(str(other_repo), collection="other_col")

    pack = workflow.build_context_pack(
        rag_index=rag_idx,
        code_graph=cg,
        memory=mem,
        query="score formula weight",
        project="fresh_project",
        collection="fresh_project",
        repo_path=str(fresh_repo),
        top_k_rag=4,
    )
    assert pack["ok"] is True, pack
    # Must NEVER leak snippets from 'other_col' into 'fresh_project'
    assert all("secret.py" not in h.get("rel_path", "") for h in pack["rag_hits"])
    assert any(p["name"] == "fresh_project" for p in cg.list_projects())
    assert any(c["name"] == "fresh_project" for c in rag_idx.list_collections())

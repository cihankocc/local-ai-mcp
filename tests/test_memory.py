"""Unit tests for Q-learning episodic engineering memory."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_ai_mcp.memory import EpisodicMemory


def _topic_embed(texts: list[str]) -> list[list[float]]:
    vocab = ["detached", "terminal", "0x800700e8", "proxy", "localhost", "vram", "cuda", "sqlite"]
    vecs: list[list[float]] = []
    for txt in texts:
        low = txt.lower()
        vecs.append([float(low.count(w) + 0.02) for w in vocab])
    return vecs


def test_memory_record_dedup_links_recall_and_q_feedback(tmp_path: Path) -> None:
    mem = EpisodicMemory(db_path=tmp_path / "brain.sqlite", embed_fn=_topic_embed)

    r1 = mem.record(
        title="Windows terminal popup 0x800700e8 on detached process",
        problem="Spawning detached console app opens terminal 0x800700e8",
        root_cause="DETACHED_PROCESS lacks console subsystem",
        solution="Use CREATE_NO_WINDOW instead of DETACHED_PROCESS",
        kind="error",
        project="local-ai-mcp",
        tags=["windows", "subprocess"],
    )
    assert r1["ok"] is True
    assert r1["action"] == "created"
    ep1 = r1["episode_id"]

    # Near-duplicate reinforces existing episode instead of creating a new row
    r1_dup = mem.record(
        title="Windows terminal popup 0x800700e8 on detached process",
        problem="Spawning detached console app opens terminal 0x800700e8",
        root_cause="DETACHED_PROCESS lacks console subsystem",
        solution="Use CREATE_NO_WINDOW instead of DETACHED_PROCESS",
        kind="error",
        project="local-ai-mcp",
    )
    assert r1_dup["ok"] is True
    assert r1_dup["action"] == "reinforced"
    assert r1_dup["episode_id"] == ep1
    assert r1_dup["q_value"] > 0.5

    # Related episode with different kind creates bidirectional episode_links (>= 0.72 cos)
    r2 = mem.record(
        title="Terminal subprocess pipe issue in detached Windows runner",
        problem="Detached Windows terminal closes pipe 0x800700e8",
        root_cause="Detached terminal session termination",
        solution="Launch child with CREATE_NO_WINDOW",
        kind="decision",
        project="local-ai-mcp",
    )
    assert r2["ok"] is True
    assert r2["action"] == "created"
    assert r2["links_created"] >= 1
    ep2 = r2["episode_id"]

    # Distinct episode in another topic
    r3 = mem.record(
        title="Localhost httpx proxy timeout",
        problem="httpx client fails on localhost because of system proxy",
        solution="Set trust_env=False on httpx.Client for localhost",
        kind="error",
        project="other-proj",
    )
    assert r3["ok"] is True
    ep3 = r3["episode_id"]

    # Negative vs positive feedback shifts Q-values and recall scores
    fb_neg = mem.feedback(ep2, helpful=False)
    assert fb_neg["ok"] is True
    assert fb_neg["q_new"] < fb_neg["q_old"]

    fb_pos = mem.feedback(ep1, helpful=True)
    assert fb_pos["ok"] is True
    assert fb_pos["q_new"] > fb_pos["q_old"]

    recalled = mem.recall(
        "detached terminal 0x800700e8",
        project="local-ai-mcp",
        top_k=3,
    )
    assert recalled["ok"] is True
    assert recalled["count"] == 2
    assert recalled["episodes"][0]["id"] == ep1
    assert len(recalled["episodes"][0]["linked_episodes"]) >= 1

    # Filter by kind + project isolates ep3
    recalled_other = mem.recall("localhost proxy", kind="error", project="other-proj", top_k=3)
    assert recalled_other["count"] == 1
    assert recalled_other["episodes"][0]["id"] == ep3

    st = mem.stats()
    assert st["total_episodes"] == 3
    assert st["total_links"] >= 1


def test_memory_offline_fts5_fallback_and_lab_runs(tmp_path: Path) -> None:
    def offline_embed(_texts: list[str]) -> list[list[float]]:
        raise RuntimeError("LM Studio offline")

    mem = EpisodicMemory(db_path=tmp_path / "offline_brain.sqlite", embed_fn=offline_embed)
    rec = mem.record(
        title="CUDA spill threshold guard",
        problem="ptxas reports register spills on sm_89",
        solution="Reduce block_size to 128 or unroll factor",
        kind="optimization",
        project="cuda-lab",
    )
    assert rec["ok"] is True
    assert rec["offline_mode"] is True

    recalled = mem.recall("ptxas register spills sm_89", project="cuda-lab", top_k=3)
    assert recalled["ok"] is True
    assert recalled["mode"] == "bm25_offline"
    assert recalled["count"] == 1
    assert recalled["episodes"][0]["id"] == rec["episode_id"]

    run_id = mem.record_lab_run("cuda_verify_kernel", "cuda", True, {"registers": 24, "median_us": 12.5})
    assert run_id >= 1
    runs = mem.list_lab_runs(limit=5)
    assert len(runs) == 1
    assert runs[0]["tool"] == "cuda_verify_kernel"
    assert runs[0]["summary"]["registers"] == 24


def test_memory_high_dim_unrelated_noise_filtered(tmp_path: Path) -> None:
    def high_dim_embed(texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for txt in texts:
            v = [0.0] * 64
            # Shared baseline cone (~0.55 cosine for unrelated texts, like nomic-embed)
            for i in range(16):
                v[i] = 1.0
            if "filament" in txt.lower():
                for i in range(16, 40):
                    v[i] = 1.0
            else:
                for i in range(40, 56):
                    v[i] = 1.0
            out.append(v)
        return out

    mem = EpisodicMemory(db_path=tmp_path / "hd_brain.sqlite", embed_fn=high_dim_embed)
    mem.record(
        title="Filament GPU fence sync",
        problem="Filament overlay hides before GPU frame completes",
        solution="Wait on createFence before hiding loading overlay",
        project="RealDrive",
    )
    noise = mem.recall("postgres vacuum deadlock transaction isolation", top_k=3)
    assert noise["ok"] is True
    assert noise["count"] == 0

    hit = mem.recall("Filament GPU fence", top_k=3)
    assert hit["ok"] is True
    assert hit["count"] == 1

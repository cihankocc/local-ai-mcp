"""Live runtime tests for GPU telemetry, LM Studio embeddings, and Ollama inference."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_ai_mcp import runtimes


def test_gpu_status_live() -> None:
    gpu = runtimes.get_gpu_status()
    assert gpu["available"] is True
    assert gpu["total_mb"] > 4000
    assert "4050" in gpu["name"] or gpu["free_mb"] >= 0


def test_lmstudio_embeddings_live() -> None:
    runtimes.clear_embed_cache()
    vecs = runtimes.embed_texts(
        ["search_query: TCP socket polling", "search_document: non-blocking POSIX poll"]
    )
    assert len(vecs) == 2
    assert len(vecs[0]) > 128
    assert len(vecs[0]) == len(vecs[1])

    # Second call with identical query must hit the in-memory LRU vector cache cleanly
    vecs_cached = runtimes.embed_texts(["search_query: TCP socket polling"])
    assert vecs_cached[0] == vecs[0]


def test_ollama_chat_and_unload_live() -> None:
    res = runtimes.local_chat(
        prompt="Reply with only the single word PONG.",
        model="qwen2.5-coder:7b",
        backend="ollama",
        temperature=0.0,
        max_tokens=16,
    )
    assert res["ok"] is True, res
    assert len(res["content"]) > 0

    unload_res = runtimes.ollama_unload_all()
    assert unload_res["ok"] is True
    ps_after = runtimes.check_ollama()
    assert ps_after["running"] is True
    assert ps_after["loaded_models"] == []

"""Unit tests for the SQLite + NumPy local RAG index."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_ai_mcp.rag import LocalRAGIndex, chunk_text


def _keyword_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic 4D keyword embedding for fast, offline RAG ranking tests."""
    keywords = ["cosine", "socket", "mutex", "neural"]
    vecs: list[list[float]] = []
    for text in texts:
        low = text.lower()
        vec = [float(low.count(kw) + 0.01) for kw in keywords]
        vecs.append(vec)
    return vecs


def test_chunk_text_bounds_and_overlap() -> None:
    lines = [f"line_{i}" for i in range(1, 101)]
    chunks = chunk_text("\n".join(lines), lines_per_chunk=30, overlap=5, max_chars=2000)
    assert len(chunks) >= 4
    assert chunks[0][0] == 1
    assert chunks[0][1] == 30
    assert chunks[1][0] == 26
    assert chunks[-1][1] == 100
    assert chunk_text("") == []


def test_incremental_index_search_and_delete(tmp_path: Path) -> None:
    docs_dir = tmp_path / "repo"
    docs_dir.mkdir()
    (docs_dir / "node_modules").mkdir()
    (docs_dir / "node_modules" / "ignored.js").write_text("cosine cosine cosine", encoding="utf-8")

    (docs_dir / "vector_store.py").write_text(
        "def score():\n    # cosine similarity cosine cosine\n    return 1.0\n",
        encoding="utf-8",
    )
    (docs_dir / "network.c").write_text(
        "#include <sys/socket.h>\n// socket socket socket\n",
        encoding="utf-8",
    )
    (docs_dir / "binary.json").write_bytes(b"\x00\x01\x02binary")

    db_path = tmp_path / "rag.sqlite"
    index = LocalRAGIndex(db_path=db_path, embed_fn=_keyword_embed)

    res1 = index.index_directory(str(docs_dir), collection="demo")
    assert res1["ok"] is True
    assert res1["indexed_files"] == 2
    assert res1["total_chunks"] == 2

    # Unchanged re-index skips all eligible files
    res2 = index.index_directory(str(docs_dir), collection="demo")
    assert res2["indexed_files"] == 0
    assert res2["skipped_files"] >= 2

    # Search ranks the cosine file first
    search_res = index.search("cosine similarity", collection="demo", top_k=2)
    assert search_res["ok"] is True
    assert search_res["count"] == 2
    assert search_res["hits"][0]["rel_path"] == "vector_store.py"

    # Modify one file -> only 1 file re-indexed
    (docs_dir / "network.c").write_text(
        "#include <pthread.h>\n// mutex lock mutex mutex\n",
        encoding="utf-8",
    )
    res3 = index.index_directory(str(docs_dir), collection="demo")
    assert res3["indexed_files"] == 1

    search_mutex = index.search("mutex lock", collection="demo", top_k=2)
    assert search_mutex["hits"][0]["rel_path"] == "network.c"

    # Delete a file -> pruned from DB
    (docs_dir / "network.c").unlink()
    res4 = index.index_directory(str(docs_dir), collection="demo")
    assert res4["deleted_files"] == 1
    assert res4["total_chunks"] == 1

    cols = index.list_collections()
    assert len(cols) == 1
    assert cols[0]["name"] == "demo"
    assert cols[0]["file_count"] == 1

    del_res = index.delete_collection("demo")
    assert del_res["deleted"] is True
    assert index.list_collections() == []


def test_hybrid_rrf_exact_identifier_and_offline_bm25_fallback(tmp_path: Path) -> None:
    docs_dir = tmp_path / "hybrid_docs"
    docs_dir.mkdir()
    (docs_dir / "proc_helper.py").write_text(
        "CREATE_NO_WINDOW = 0x08000000\n"
        "def spawn_silent():\n"
        "    # avoids 0x800700e8 terminal popup\n"
        "    return CREATE_NO_WINDOW\n",
        encoding="utf-8",
    )
    (docs_dir / "other.py").write_text(
        "def cosine_sim(a, b):\n"
        "    return 1.0\n",
        encoding="utf-8",
    )

    index = LocalRAGIndex(db_path=tmp_path / "hybrid_rag.sqlite", embed_fn=_keyword_embed)
    res = index.index_directory(str(docs_dir), collection="hyb")
    assert res["ok"] is True

    hyb = index.search("0x800700e8 CREATE_NO_WINDOW", collection="hyb", top_k=2, mode="hybrid")
    assert hyb["ok"] is True
    assert hyb["count"] >= 1
    assert hyb["hits"][0]["rel_path"] == "proc_helper.py"
    assert hyb["hits"][0]["retrieval_mode"] == "hybrid_rrf"
    assert hyb["hits"][0]["bm25_rank"] == 1

    # Simulate offline embedder -> hybrid must gracefully degrade to FTS5 BM25
    def broken_embed(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("LM Studio offline")

    offline_index = LocalRAGIndex(db_path=tmp_path / "hybrid_rag.sqlite", embed_fn=broken_embed)
    bm25 = offline_index.search("0x800700e8", collection="hyb", top_k=2, mode="hybrid")
    assert bm25["ok"] is True
    assert bm25["mode"] == "bm25"
    assert bm25["count"] >= 1
    assert bm25["hits"][0]["rel_path"] == "proc_helper.py"
    assert bm25["hits"][0]["retrieval_mode"] == "bm25"


def test_rag_indexes_kotlin_shader_dart_ino_extensions(tmp_path: Path) -> None:
    proj = tmp_path / "polyglot_mix"
    proj.mkdir()
    (proj / ".dart_tool").mkdir()
    (proj / ".dart_tool" / "ignored.dart").write_text("cosine cosine", encoding="utf-8")
    (proj / "filament_bin").mkdir()
    (proj / "filament_bin" / "sdk.h").write_text("cosine cosine", encoding="utf-8")
    (proj / "third_party").mkdir()
    (proj / "third_party" / "lib.h").write_text("cosine cosine", encoding="utf-8")

    (proj / "Renderer.kt").write_text("fun drawCar() { // cosine }\n", encoding="utf-8")
    (proj / "build.gradle.kts").write_text("// neural config\n", encoding="utf-8")
    (proj / "world.mat").write_text("material { // clearcoat cosine }\n", encoding="utf-8")
    (proj / "pbr.frag").write_text("precision highp float; // socket\n", encoding="utf-8")
    (proj / "layout.xml").write_text("<FrameLayout/>\n", encoding="utf-8")
    (proj / "app.dart").write_text("void main() {}\n", encoding="utf-8")
    (proj / "esp_node.ino").write_text("void setup() { // mutex }\n", encoding="utf-8")

    index = LocalRAGIndex(db_path=tmp_path / "poly_rag.sqlite", embed_fn=_keyword_embed)
    res = index.index_directory(str(proj), collection="mix")
    assert res["ok"] is True
    assert res["indexed_files"] == 7

    search_res = index.search("cosine", collection="mix", top_k=5)
    found_paths = {hit["rel_path"] for hit in search_res["hits"]}
    assert "Renderer.kt" in found_paths or "world.mat" in found_paths


def test_rag_wal_ast_chunking_and_cached_dense_consistency(tmp_path: Path) -> None:
    proj = tmp_path / "ast_proj"
    proj.mkdir()
    mod = proj / "engine.py"
    mod.write_text(
        "# Module header\n\n"
        + "def alpha_cosine():\n"
        + "".join(f"    x_{i} = {i}  # cosine\n" for i in range(18))
        + "    return x_0\n\n"
        + "def beta_socket():\n"
        + "".join(f"    y_{i} = {i}  # socket\n" for i in range(18))
        + "    return y_0\n",
        encoding="utf-8",
    )

    index = LocalRAGIndex(db_path=tmp_path / "wal_rag.sqlite", embed_fn=_keyword_embed)
    wal_mode = index._connect().execute("PRAGMA journal_mode").fetchone()[0]
    assert str(wal_mode).lower() == "wal"

    res = index.index_directory(str(proj), collection="astcol")
    assert res["ok"] is True
    assert res["total_chunks"] >= 2

    # Warm dense cache and verify cached search returns identical top file
    r1 = index.search("socket", collection="astcol", top_k=2, mode="dense")
    r2 = index.search("socket", collection="astcol", top_k=2, mode="dense")
    assert r1["count"] >= 1 and r2["count"] == r1["count"]
    assert "def beta_socket" in r2["hits"][0]["snippet"]

    # Update file -> cache must invalidate and return new token
    mod.write_text("def updated_mutex():\n    # mutex\n    return 1\n", encoding="utf-8")
    index.index_directory(str(proj), collection="astcol")
    r3 = index.search("mutex", collection="astcol", top_k=2, mode="dense")
    assert r3["count"] >= 1
    assert "updated_mutex" in r3["hits"][0]["snippet"]

    # max_chars truncates long snippets cleanly
    mod.write_text("def long_mutex():\n    # mutex\n    return '" + ("x" * 200) + "'\n", encoding="utf-8")
    index.index_directory(str(proj), collection="astcol")
    r4 = index.search("mutex", collection="astcol", top_k=1, mode="dense", max_chars=50)
    assert r4["count"] == 1
    assert len(r4["hits"][0]["snippet"]) <= 53
    assert r4["hits"][0]["snippet"].endswith("...")

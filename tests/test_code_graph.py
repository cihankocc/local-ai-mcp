"""Unit tests for AST/regex code call graph extraction and Dijkstra queries."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_ai_mcp.code_graph import CodeGraphIndex


def _symbol_embed(texts: list[str]) -> list[list[float]]:
    vocab = ["auth", "token", "socket", "buffer", "engine", "base", "leaf", "route", "signature", "validate"]
    out: list[list[float]] = []
    for txt in texts:
        low = txt.lower()
        out.append([float(low.count(w)) for w in vocab])
    return out


def test_python_ast_and_c_regex_dijkstra(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    repo.mkdir()

    (repo / "db.py").write_text(
        'class BaseStore:\n'
        '    pass\n\n'
        'class AuthStore(BaseStore):\n'
        '    def verify_token(self, token):\n'
        '        """Validate auth token signature."""\n'
        '        return len(token) > 0\n',
        encoding="utf-8",
    )
    (repo / "api.py").write_text(
        'import db\n\n'
        'def handle_login(store, tok):\n'
        '    return store.verify_token(tok)\n\n'
        'def route_request(store, tok):\n'
        '    return handle_login(store, tok)\n',
        encoding="utf-8",
    )
    (repo / "native_net.c").write_text(
        'int low_socket_send(int fd) {\n'
        '    return fd;\n'
        '}\n\n'
        'int dispatch_packet(int fd) {\n'
        '    return low_socket_send(fd);\n'
        '}\n',
        encoding="utf-8",
    )

    graph = CodeGraphIndex(db_path=tmp_path / "brain.sqlite", embed_fn=_symbol_embed)
    idx = graph.index_project(str(repo), project="sample")
    assert idx["ok"] is True
    assert idx["parsed_files"] == 3
    assert idx["symbols_count"] >= 7
    assert idx["resolved_edges_count"] >= 4

    # Directed blast radius (callers of verify_token -> handle_login -> route_request)
    blast_callers = graph.blast_radius("verify_token", project="sample", direction="callers")
    assert blast_callers["ok"] is True
    caller_names = {item["name"] for item in blast_callers["impacted"]}
    assert "handle_login" in caller_names
    assert "route_request" in caller_names

    # Callees of dispatch_packet in C regex extractor
    blast_c = graph.blast_radius("dispatch_packet", project="sample", direction="callees")
    assert blast_c["ok"] is True
    assert any(item["name"] == "low_socket_send" for item in blast_c["impacted"])

    # Directed shortest path across Python files
    directed = graph.shortest_path("route_request", "verify_token", project="sample")
    assert directed["ok"] is True
    assert directed["found"] is True
    assert directed["mode"] == "directed"
    assert directed["hops"] == 2
    assert [n["name"] for n in directed["path"]] == [
        "route_request",
        "handle_login",
        "verify_token",
    ]

    # Undirected fallback between sibling callers or reverse pair
    undir = graph.shortest_path("verify_token", "route_request", project="sample")
    assert undir["ok"] is True
    assert undir["found"] is True
    assert undir["mode"] == "undirected"
    assert undir["hops"] == 2

    # Semantic fallback resolution when symbol name isn't typed verbatim
    sem = graph.blast_radius("validate signature", project="sample", direction="callers")
    assert sem["ok"] is True
    assert sem["match_mode"] == "semantic"
    assert sem["target"]["name"] == "verify_token"


def test_kotlin_csharp_dart_ino_graph_extraction(tmp_path: Path) -> None:
    repo = tmp_path / "polyglot_repo"
    repo.mkdir()

    (repo / "WorldBuilder.kt").write_text(
        "package com.demo\n\n"
        "open class BaseWorld\n\n"
        "object FilamentWorldBuilder : BaseWorld() {\n"
        "    fun buildTrackMesh(seed: Int): Int {\n"
        "        return computeElevation(seed)\n"
        "    }\n\n"
        "    private fun computeElevation(seed: Int): Int = seed * 2\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "MainScreen.kt").write_text(
        "package com.demo\n\n"
        "class MainScreen {\n"
        "    fun renderScene(seed: Int): Int {\n"
        "        return FilamentWorldBuilder.buildTrackMesh(seed)\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "Telemetry.cs").write_text(
        "public class TelemetryService {\n"
        "    public int ComputeChecksum(int v) {\n"
        "        return v ^ 0xFF;\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "Widget.dart").write_text(
        "class HudWidget {\n"
        "    Future<void> refreshHud() async {\n"
        "        drawNeedle();\n"
        "    }\n"
        "    void drawNeedle() {}\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "sensor.ino").write_text(
        "int readSensor() { return 1; }\n"
        "void setup() { readSensor(); }\n",
        encoding="utf-8",
    )

    graph = CodeGraphIndex(db_path=tmp_path / "poly_brain.sqlite", embed_fn=_symbol_embed)
    idx = graph.index_project(str(repo), project="poly")
    assert idx["ok"] is True
    assert idx["parsed_files"] == 5

    blast = graph.blast_radius("computeElevation", project="poly", direction="callers")
    assert blast["ok"] is True, blast
    caller_names = {item["name"] for item in blast["impacted"]}
    assert "buildTrackMesh" in caller_names
    assert "renderScene" in caller_names

    blast_dart = graph.blast_radius("drawNeedle", project="poly", direction="callers")
    assert blast_dart["ok"] is True
    assert any(item["name"] == "refreshHud" for item in blast_dart["impacted"])

    blast_ino = graph.blast_radius("readSensor", project="poly", direction="callers")
    assert blast_ino["ok"] is True
    assert any(item["name"] == "setup" for item in blast_ino["impacted"])


def test_incremental_embedding_cache_reuses_unchanged_symbols(tmp_path: Path) -> None:
    repo = tmp_path / "cache_repo"
    repo.mkdir()
    mod_a = repo / "mod_a.py"
    mod_b = repo / "mod_b.py"
    mod_a.write_text("def alpha() -> int:\n    return 1\n", encoding="utf-8")
    mod_b.write_text("def beta() -> int:\n    return 2\n", encoding="utf-8")

    embed_calls: list[int] = []

    def counting_embed(texts: list[str]) -> list[list[float]]:
        embed_calls.append(len(texts))
        return _symbol_embed(texts)

    graph = CodeGraphIndex(db_path=tmp_path / "cache_brain.sqlite", embed_fn=counting_embed)
    first = graph.index_project(str(repo), project="cache_proj")
    assert first["ok"] is True
    assert first["embedded_symbols"] == 2
    assert first["reused_embeddings"] == 0
    assert len(embed_calls) == 1

    # Second run with no file changes must embed 0 symbols
    second = graph.index_project(str(repo), project="cache_proj")
    assert second["ok"] is True
    assert second["reused_embeddings"] == 2
    assert second["embedded_symbols"] == 0
    assert len(embed_calls) == 1

    # Change only mod_b signature -> only beta should be re-embedded
    mod_b.write_text("def beta(scale: int = 2) -> int:\n    return 2 * scale\n", encoding="utf-8")
    third = graph.index_project(str(repo), project="cache_proj")
    assert third["ok"] is True
    assert third["reused_embeddings"] == 1
    assert third["embedded_symbols"] == 1
    assert len(embed_calls) == 2


def test_tree_sitter_ast_ignores_comments_and_extracts_polyglot(tmp_path: Path) -> None:
    repo = tmp_path / "ts_polyglot"
    repo.mkdir()

    (repo / "kernel.cpp").write_text(
        "void helper_impl() {}\n"
        "class BaseEngine {};\n"
        "class FastEngine : public BaseEngine {\n"
        "public:\n"
        "    void ghost_call() {}\n"
        "    void step() {\n"
        "        // ghost_call();\n"
        "        const char* msg = \"ghost_call()\";\n"
        "        (void)msg;\n"
        "        helper_impl();\n"
        "    }\n"
        "};\n",
        encoding="utf-8",
    )
    (repo / "service.ts").write_text(
        "class BaseSvc {}\n"
        "class ApiSvc extends BaseSvc {\n"
        "    handle(x: number) { return formatOut(x); }\n"
        "}\n"
        "const formatOut = (n: number) => `${n}`;\n",
        encoding="utf-8",
    )
    (repo / "worker.rs").write_text(
        "struct Worker {}\n"
        "impl Worker {\n"
        "    fn run(&self) { dispatch_job(); }\n"
        "}\n"
        "fn dispatch_job() {}\n",
        encoding="utf-8",
    )
    (repo / "server.go").write_text(
        "package main\n"
        "type Hub struct{}\n"
        "func (h *Hub) Start() { bootCore() }\n"
        "func bootCore() {}\n",
        encoding="utf-8",
    )
    (repo / "View.kt").write_text(
        "open class BaseScreen\n"
        "class HomeScreen : BaseScreen() {\n"
        "    fun render() { drawFrame() }\n"
        "    fun drawFrame() {}\n"
        "}\n",
        encoding="utf-8",
    )

    graph = CodeGraphIndex(db_path=tmp_path / "ts_brain.sqlite", embed_fn=_symbol_embed)
    idx = graph.index_project(str(repo), project="ts_poly")
    assert idx["ok"] is True
    assert idx["parser_breakdown"]["tree_sitter"] >= 5

    # Real callers extracted across C++, TypeScript, Rust, Go, Kotlin
    b_cpp = graph.blast_radius("helper_impl", project="ts_poly", direction="callers")
    assert any(item["name"] == "step" for item in b_cpp["impacted"])

    # Commented-out and string-literal `ghost_call()` must NOT link to FastEngine.step
    b_ghost = graph.blast_radius("ghost_call", project="ts_poly", direction="callers")
    assert not any(item["name"] == "step" for item in b_ghost["impacted"])

    b_rs = graph.blast_radius("dispatch_job", project="ts_poly", direction="callers")
    assert any(item["name"] == "run" for item in b_rs["impacted"])

    b_go = graph.blast_radius("bootCore", project="ts_poly", direction="callers")
    assert any(item["name"] == "Start" for item in b_go["impacted"])

    b_ts = graph.blast_radius("formatOut", project="ts_poly", direction="callers")
    assert any(item["name"] == "handle" for item in b_ts["impacted"])

    b_kt = graph.blast_radius("drawFrame", project="ts_poly", direction="callers")
    assert any(item["name"] == "render" for item in b_kt["impacted"])


def test_graph_incremental_sha_disambiguation_and_subgraph(tmp_path: Path) -> None:
    repo = tmp_path / "disambig"
    repo.mkdir()
    (repo / "alpha.cpp").write_text(
        "class CarPhysics {\n"
        "public:\n"
        "    void update() {}\n"
        "    void step() { this->update(); }\n"
        "};\n",
        encoding="utf-8",
    )
    (repo / "beta.cpp").write_text(
        "class HudRenderer {\n"
        "public:\n"
        "    void update() {}\n"
        "    void draw() { update(); }\n"
        "};\n",
        encoding="utf-8",
    )
    (repo / "esp.ino").write_text(
        "void pollHardware() {}\n"
        "void loop() { pollHardware(); }\n",
        encoding="utf-8",
    )

    graph = CodeGraphIndex(db_path=tmp_path / "disambig.sqlite", embed_fn=_symbol_embed)
    r1 = graph.index_project(str(repo), project="dis")
    assert r1["ok"] is True
    assert r1["reparsed_files"] == 3
    assert r1["parser_breakdown"]["tree_sitter"] == 3

    # Repeat index with zero edits must short-circuit with reparsed_files == 0
    r2 = graph.index_project(str(repo), project="dis")
    assert r2["reparsed_files"] == 0
    assert r2["cached_files"] == 3
    assert r2["embedded_symbols"] == 0

    # Methods inside classes must be classified as 'method'
    syms = graph._load_symbols("dis")
    by_q = {s["qualname"]: s for s in syms}
    assert any(q.endswith("CarPhysics.update") and s["kind"] == "method" for q, s in by_q.items())

    # HudRenderer.draw must NOT cross-link into CarPhysics.update
    car_blast = graph.blast_radius("CarPhysics.update", project="dis", direction="callers")
    callers = {c["qualname"] for c in car_blast["impacted"]}
    assert any(c.endswith("CarPhysics.step") for c in callers)
    assert not any(c.endswith("HudRenderer.draw") for c in callers)

    # Subgraph returns bounded nodes + edges
    sub = graph.subgraph(project="dis", symbol_query="CarPhysics.update", max_depth=2)
    assert sub["ok"] is True
    assert len(sub["nodes"]) >= 2
    assert len(sub["edges"]) >= 1


def test_import_aware_cross_file_disambiguation(tmp_path: Path) -> None:
    repo = tmp_path / "imp_repo"
    repo.mkdir()
    (repo / "mod_a.py").write_text("def update():\n    return 1\n", encoding="utf-8")
    (repo / "mod_b.py").write_text("def update():\n    return 2\n", encoding="utf-8")
    (repo / "caller.py").write_text(
        "from mod_b import update\n\n"
        "def run_caller():\n"
        "    return update()\n",
        encoding="utf-8",
    )

    graph = CodeGraphIndex(db_path=tmp_path / "imp.sqlite", embed_fn=_symbol_embed)
    idx = graph.index_project(str(repo), project="imp")
    assert idx["ok"] is True

    blast_b = graph.blast_radius("mod_b.update", project="imp", direction="callers")
    assert any(c["name"] == "run_caller" for c in blast_b["impacted"])

    blast_a = graph.blast_radius("mod_a.update", project="imp", direction="callers")
    assert not any(c["name"] == "run_caller" for c in blast_a["impacted"])

    # max_results caps returned items while preserving full impacted_count
    (repo / "caller2.py").write_text(
        "from mod_b import update\n\ndef run_caller2():\n    return update()\n",
        encoding="utf-8",
    )
    graph.index_project(str(repo), project="imp")
    capped = graph.blast_radius("mod_b.update", project="imp", direction="callers", max_results=1)
    assert capped["impacted_count"] >= 2
    assert len(capped["impacted"]) == 1
    assert capped.get("truncated") is True


def test_receiver_disambiguation_ignores_package_dir_name(tmp_path: Path) -> None:
    repo = tmp_path / "pkg_disambig"
    pkg = repo / "physics"
    pkg.mkdir(parents=True)
    (pkg / "TireThermalModel.kt").write_text(
        "class TireThermalModel {\n    fun reset() {}\n}\n",
        encoding="utf-8",
    )
    (pkg / "VehiclePhysics.kt").write_text(
        "class VehiclePhysics {\n    fun reset() {}\n}\n",
        encoding="utf-8",
    )
    (pkg / "PhysicsBenchmark.kt").write_text(
        "class PhysicsBenchmark {\n"
        "    fun runBench(physics: VehiclePhysics) {\n"
        "        physics.reset()\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )

    graph = CodeGraphIndex(db_path=tmp_path / "pkg_dis.sqlite", embed_fn=_symbol_embed)
    idx = graph.index_project(str(repo), project="pkg_dis")
    assert idx["ok"] is True

    vp_callers = {c["name"] for c in graph.blast_radius("VehiclePhysics.reset", project="pkg_dis")["impacted"]}
    tt_callers = {c["name"] for c in graph.blast_radius("TireThermalModel.reset", project="pkg_dis")["impacted"]}
    assert "runBench" in vp_callers
    assert "runBench" not in tt_callers

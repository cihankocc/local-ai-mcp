"""End-to-end stdio MCP client/server verification test."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_SERVER = PROJECT_ROOT / "run_server.py"
NEUROGRAPH_DIR = Path(
    os.environ.get("LOCAL_AI_NEUROGRAPH_DIR", str(Path.home() / "Desktop" / "models"))
)
ADAPTER_FILE = NEUROGRAPH_DIR / "trained_model_lora" / "adapter_model.safetensors"
DATASET_FILE = NEUROGRAPH_DIR / "train_master_dataset.jsonl"

EXPECTED_TOOLS = {
    "local_ai_status",
    "rag_index_directory",
    "rag_search",
    "rag_list_collections",
    "rag_delete_collection",
    "local_llm_chat",
    "local_llm_batch",
    "local_llm_unload",
    "neurograph_verify_cpp",
    "neurograph_route",
    "neurograph_distill",
    "neurograph_consolidate",
    "code_graph_index",
    "code_graph_blast_radius",
    "code_graph_path",
    "memory_record",
    "memory_recall",
    "memory_feedback",
    "memory_manage",
    "context_pack",
    "git_diff_impact",
    "gpu_meta_optimize",
    "cpp_autotune",
    "cuda_verify_kernel",
    "cuda_autotune",
    "local_ai_dashboard",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_payload(result: Any) -> dict[str, Any]:
    assert not getattr(result, "is_error", False), f"Tool returned error: {result}"
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    for block in getattr(result, "content", []):
        text = getattr(block, "text", None)
        if text:
            return json.loads(text)
    raise AssertionError(f"Empty MCP tool result: {result}")


async def _run_e2e_checks(temp_rag_db: Path, temp_brain_db: Path) -> None:
    env = dict(os.environ)
    env["LOCAL_AI_RAG_DB"] = str(temp_rag_db)
    env["LOCAL_AI_BRAIN_DB"] = str(temp_brain_db)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(RUN_SERVER)],
        env=env,
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_res = await session.initialize()
            server_info = getattr(init_res, "server_info", None) or getattr(init_res, "serverInfo", None)
            assert server_info is not None
            assert server_info.name == "local-ai"

            tools_res = await session.list_tools()
            tool_names = {t.name for t in tools_res.tools}
            assert EXPECTED_TOOLS.issubset(tool_names), f"Missing tools: {EXPECTED_TOOLS - tool_names}"

            # 1. Status check
            status_data = _extract_payload(await session.call_tool("local_ai_status", {}))
            assert status_data["gpu"]["available"] is True
            assert status_data["neurograph"]["available"] is True
            assert "brain" in status_data

            # 2. Live RAG indexing + semantic search on our own src/ directory
            idx_data = _extract_payload(
                await session.call_tool(
                    "rag_index_directory",
                    {"path": str(PROJECT_ROOT / "src"), "collection": "self-src"},
                )
            )
            assert idx_data["ok"] is True
            assert idx_data["indexed_files"] >= 5
            assert idx_data["total_chunks"] >= 5

            search_data = _extract_payload(
                await session.call_tool(
                    "rag_search",
                    {
                        "query": "cosine similarity sqlite embedding",
                        "collection": "self-src",
                        "top_k": 5,
                    },
                )
            )
            assert search_data["ok"] is True
            assert search_data["count"] >= 1
            assert search_data["mode"] == "hybrid"
            assert search_data["hits"][0]["retrieval_mode"] == "hybrid_rrf"
            top_paths = [hit["rel_path"] for hit in search_data["hits"]]
            assert any("rag.py" in p for p in top_paths), f"rag.py missing in {top_paths}"

            # 3. NeuroGraph C/C++ compiler + ASM verification
            c_code = (
                "#include <stdio.h>\n"
                "int main(void) {\n"
                "    int acc = 0;\n"
                "    for (int i = 1; i <= 16; ++i) { acc += i * 2; }\n"
                "    printf(\"%d\\n\", acc);\n"
                "    return 0;\n"
                "}\n"
            )
            verify_data = _extract_payload(
                await session.call_tool(
                    "neurograph_verify_cpp",
                    {"code": c_code, "lang": "c", "execute_if_main": True},
                )
            )
            assert verify_data["success"] is True, verify_data
            assert verify_data["pipeline"] == "two_stage_wsl_gcc"
            assert verify_data["stage1_safety"]["passed"] is True
            assert verify_data["assembly"]["total_instructions"] > 0

            # 4. Live AST Code Graph + Dijkstra Blast Radius & Path
            cg_idx = _extract_payload(
                await session.call_tool(
                    "code_graph_index",
                    {"path": str(PROJECT_ROOT / "src"), "project": "self-src"},
                )
            )
            assert cg_idx["ok"] is True, cg_idx
            assert cg_idx["symbols_count"] >= 20
            assert cg_idx["resolved_edges_count"] >= 10

            blast = _extract_payload(
                await session.call_tool(
                    "code_graph_blast_radius",
                    {"symbol_query": "_http_client", "project": "self-src", "direction": "callers"},
                )
            )
            assert blast["ok"] is True, blast
            caller_names = {item["name"] for item in blast["impacted"]}
            assert "check_lmstudio" in caller_names
            assert "check_ollama" in caller_names

            cg_path = _extract_payload(
                await session.call_tool(
                    "code_graph_path",
                    {
                        "source_query": "local_llm_chat",
                        "target_query": "_http_client",
                        "project": "self-src",
                    },
                )
            )
            assert cg_path["ok"] is True and cg_path["found"] is True, cg_path
            assert cg_path["hops"] >= 2

            # 5. Live Q-Learning Episodic Memory with nomic-embed vectors
            rec = _extract_payload(
                await session.call_tool(
                    "memory_record",
                    {
                        "title": "Windows DETACHED_PROCESS terminal popup 0x800700e8",
                        "problem": "Launching ollama serve with DETACHED_PROCESS opens WindowsTerminal 0x800700e8",
                        "root_cause": "Console subsystem detachment triggers terminal host intercept",
                        "solution": "Use CREATE_NO_WINDOW instead of DETACHED_PROCESS",
                        "kind": "error",
                        "project": "local-ai-mcp",
                        "tags": ["windows", "ollama"],
                    },
                )
            )
            assert rec["ok"] is True, rec
            ep_id = rec["episode_id"]

            recalled = _extract_payload(
                await session.call_tool(
                    "memory_recall",
                    {"query": "ollama llama-server 0x800700e8 terminal window", "top_k": 3},
                )
            )
            assert recalled["ok"] is True and recalled["count"] >= 1, recalled
            assert recalled["episodes"][0]["id"] == ep_id

            fb = _extract_payload(
                await session.call_tool(
                    "memory_feedback",
                    {"episode_id": ep_id, "helpful": True},
                )
            )
            assert fb["ok"] is True and fb["q_new"] > fb["q_old"], fb

            # 5b. Compound context_pack (RAG + AST graph + episodic memory in 1 call)
            cp = _extract_payload(
                await session.call_tool(
                    "context_pack",
                    {
                        "query": "ollama serve DETACHED_PROCESS windows terminal",
                        "project": "self-src",
                        "symbol_query": "_http_client",
                    },
                )
            )
            assert cp["ok"] is True, cp
            assert cp["summary"]["rag_count"] >= 1
            assert cp["summary"]["memory_count"] >= 1

            # 5c. Memory hygiene (list & delete temp E2E episode)
            listed = _extract_payload(
                await session.call_tool("memory_manage", {"action": "list", "limit": 10})
            )
            assert listed["ok"] is True
            assert any(ep["id"] == ep_id for ep in listed["episodes"])

            deleted = _extract_payload(
                await session.call_tool("memory_manage", {"action": "delete", "episode_id": ep_id})
            )
            assert deleted["ok"] is True and deleted["deleted"] is True

            listed_after = _extract_payload(
                await session.call_tool("memory_manage", {"action": "list", "limit": 10})
            )
            assert not any(ep["id"] == ep_id for ep in listed_after["episodes"])

            # 6. GPU Meta-Optimizer (RTX 4050 CUDA warp selection)
            gpu_opt = _extract_payload(
                await session.call_tool(
                    "gpu_meta_optimize",
                    {
                        "algorithm": "woa",
                        "objective": "sphere",
                        "dim": 10,
                        "population": 256,
                        "iterations": 120,
                    },
                )
            )
            assert gpu_opt["ok"] is True, gpu_opt
            assert gpu_opt["selection_backend"] == "cuda_warp_dll"
            assert gpu_opt["best_value"] < 1e-2

            # 7. NeuroGraph concept routing + Dijkstra-Q sleep consolidation dry-run
            routed = _extract_payload(
                await session.call_tool(
                    "neurograph_route",
                    {"query": "branchless SIMD float threshold loop"},
                )
            )
            assert routed["ok"] is True, routed
            assert len(routed["concept_chain"]) == 3

            consolidate_data = _extract_payload(
                await session.call_tool(
                    "neurograph_consolidate",
                    {"steps": 1, "dry_run": True},
                )
            )
            assert consolidate_data["ok"] is True, consolidate_data
            assert consolidate_data["exit_code"] == 0
            assert consolidate_data["peak_vram_gb"] is not None
            assert consolidate_data["peak_vram_gb"] < 6.0

            # 8. CUDA Kernel Verifier + Dashboard MCP App Resource & Tools
            cuda_src = (
                "__global__ void vadd(const float* a, float* b, int n) {\n"
                "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
                "    if (i < n) b[i] = a[i] + 1.0f;\n"
                "}\n"
            )
            cuda_res = _extract_payload(
                await session.call_tool(
                    "cuda_verify_kernel",
                    {"code": cuda_src, "block_size_hint": 256, "benchmark": False},
                )
            )
            assert cuda_res["success"] is True, cuda_res
            assert cuda_res["max_registers"] > 0

            resources_res = await session.list_resources()
            res_uris = {str(r.uri): r for r in resources_res.resources}
            assert "ui://local-ai/dashboard.html" in res_uris
            dash_res_meta = res_uris["ui://local-ai/dashboard.html"]
            assert dash_res_meta.mime_type == "text/html;profile=mcp-app"

            dash_read = await session.read_resource("ui://local-ai/dashboard.html")
            html_blob = dash_read.contents[0].text
            assert "<!doctype html>" in html_blob.lower()
            assert "local ai lab" in html_blob.lower()

            dash_data = _extract_payload(await session.call_tool("local_ai_dashboard", {}))
            assert dash_data["ok"] is True
            assert "status" in dash_data
            assert dash_data["subgraph"] is None
            assert len(dash_data["lab_runs"]) >= 1

            dash_graph = _extract_payload(
                await session.call_tool(
                    "local_ai_dashboard",
                    {"tab": "graph", "project": "self-src", "symbol_query": "_http_client"},
                )
            )
            assert dash_graph["ok"] is True
            assert dash_graph["subgraph"] is not None
            assert len(dash_graph["subgraph"]["nodes"]) >= 2

            sub_data = _extract_payload(
                await session.call_tool(
                    "app_get_graph_neighborhood",
                    {"project": "self-src", "symbol_query": "_http_client", "max_depth": 2},
                )
            )
            assert sub_data["ok"] is True
            assert len(sub_data["nodes"]) >= 2

            # 9. RAG collection deletion hygiene
            del_col = _extract_payload(
                await session.call_tool("rag_delete_collection", {"collection": "self-src"})
            )
            assert del_col["ok"] is True and del_col["deleted"] is True


def test_mcp_stdio_end_to_end(tmp_path: Path) -> None:
    adapter_sha_before = _sha256(ADAPTER_FILE)
    dataset_sha_before = _sha256(DATASET_FILE)

    asyncio.run(_run_e2e_checks(tmp_path / "e2e_rag.sqlite", tmp_path / "e2e_brain.sqlite"))

    assert _sha256(ADAPTER_FILE) == adapter_sha_before
    assert _sha256(DATASET_FILE) == dataset_sha_before

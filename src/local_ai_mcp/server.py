"""MCP stdio server exposing local embeddings, local LLMs, and NeuroGraph-DQ tools."""

from __future__ import annotations

import logging
import sys
from typing import Any

logging.basicConfig(stream=sys.stderr, level=logging.WARNING)

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - fallback for mcp < 2.0
    from mcp.server.fastmcp import FastMCP as MCPServer

from . import (
    code_graph,
    config,
    cpp_autotuner,
    gpu_optimizer,
    memory,
    neurograph,
    rag,
    runtimes,
    workflow,
)

mcp = MCPServer("local-ai", log_level="WARNING")
_rag_index: rag.LocalRAGIndex | None = None
_code_graph: code_graph.CodeGraphIndex | None = None
_memory: memory.EpisodicMemory | None = None


def _get_rag() -> rag.LocalRAGIndex:
    global _rag_index
    if _rag_index is None:
        _rag_index = rag.LocalRAGIndex()
    return _rag_index


def _get_graph() -> code_graph.CodeGraphIndex:
    global _code_graph
    if _code_graph is None:
        _code_graph = code_graph.CodeGraphIndex()
    return _code_graph


def _get_memory() -> memory.EpisodicMemory:
    global _memory
    if _memory is None:
        _memory = memory.EpisodicMemory()
    return _memory


@mcp.tool()
def local_ai_status() -> dict[str, Any]:
    """Return GPU VRAM telemetry, LM Studio status, Ollama status, RAG/brain stats, and NeuroGraph status."""
    return {
        "gpu": runtimes.get_gpu_status(),
        "lmstudio": runtimes.check_lmstudio(),
        "ollama": runtimes.check_ollama(),
        "rag": {
            "db_path": str(_get_rag().db_path),
            "collections": _get_rag().list_collections(),
        },
        "brain": {
            "db_path": str(_get_memory().db_path),
            "code_graph_projects": _get_graph().list_projects(),
            "memory": _get_memory().stats(),
        },
        "gpu_optimizer": gpu_optimizer.get_gpu_optimizer_status(),
        "neurograph": neurograph.get_neurograph_status(),
    }


@mcp.tool()
def rag_index_directory(
    path: str,
    collection: str | None = None,
    max_files: int = 500,
) -> dict[str, Any]:
    """Incrementally index code and documentation files in a directory for local semantic search."""
    return _get_rag().index_directory(path=path, collection=collection, max_files=max_files)


@mcp.tool()
def rag_search(
    query: str,
    collection: str | None = None,
    top_k: int = 6,
    mode: str = "hybrid",
) -> dict[str, Any]:
    """Search indexed local files using SQLite FTS5 BM25 + nomic-embed hybrid RRF."""
    return _get_rag().search(query=query, collection=collection, top_k=top_k, mode=mode)


@mcp.tool()
def rag_list_collections() -> dict[str, Any]:
    """List all locally indexed RAG collections with file and chunk counts."""
    cols = _get_rag().list_collections()
    return {"db_path": str(_get_rag().db_path), "collections": cols}


@mcp.tool()
def rag_delete_collection(collection: str) -> dict[str, Any]:
    """Delete a locally indexed RAG collection and its stored file/chunk vectors."""
    return _get_rag().delete_collection(collection=collection)


@mcp.tool()
def local_llm_chat(
    prompt: str,
    system: str = "",
    model: str = config.DEFAULT_CHAT_MODEL,
    backend: str = "ollama",
    temperature: float = 0.2,
    max_tokens: int = 1024,
    num_ctx: int | None = None,
) -> dict[str, Any]:
    """Run inference on a local LLM (default: Ollama qwen2.5-coder:7b)."""
    return runtimes.local_chat(
        prompt=prompt,
        system=system,
        model=model,
        backend=backend,
        temperature=temperature,
        max_tokens=max_tokens,
        num_ctx=num_ctx,
    )


@mcp.tool()
def local_llm_batch(
    items: list[str],
    instruction: str,
    model: str = config.DEFAULT_CHAT_MODEL,
    max_tokens_per_item: int = 256,
) -> dict[str, Any]:
    """Apply a repeated instruction over a list of text/code items using the local LLM."""
    return runtimes.local_batch_process(
        items=items,
        instruction=instruction,
        model=model,
        backend="ollama",
        max_tokens_per_item=max_tokens_per_item,
    )


@mcp.tool()
def local_llm_unload() -> dict[str, Any]:
    """Unload Ollama models from GPU VRAM to free memory."""
    return runtimes.ollama_unload_all()


@mcp.tool()
def neurograph_verify_cpp(
    code: str,
    lang: str = "c",
    execute_if_main: bool = True,
    strict_warnings: bool = False,
    benchmark: bool = False,
    bench_repeats: int = 7,
    pin_cpu_core: int = 2,
    baseline_code: str | None = None,
    harness_code: str | None = None,
) -> dict[str, Any]:
    """Verify C/C++ code in a 2-stage WSL GCC 15.2 sandbox: ASan/UBSan safety gate + clean -O3 ASM/benchmark."""
    return neurograph.verify_c_cpp_code(
        code=code,
        lang=lang,
        execute_if_main=execute_if_main,
        strict_warnings=strict_warnings,
        benchmark=benchmark,
        bench_repeats=bench_repeats,
        pin_cpu_core=pin_cpu_core,
        baseline_code=baseline_code,
        harness_code=harness_code,
    )


@mcp.tool()
def neurograph_distill(
    user_query: str,
    verified_response: str,
    verify_code_first: bool = True,
) -> dict[str, Any]:
    """Verify (optional) and distill a solved C/C++ example into NeuroGraph-DQ's knowledge graph."""
    return neurograph.distill_solution(
        user_query=user_query,
        verified_response=verified_response,
        verify_code_first=verify_code_first,
    )


@mcp.tool()
def neurograph_route(query: str) -> dict[str, Any]:
    """Route a systems/C/C++ query through NeuroGraph-DQ's 3-hop concept graph and Dijkstra."""
    return neurograph.route_concept_query(query=query)


@mcp.tool()
def neurograph_consolidate(
    steps: int = 3,
    dry_run: bool = True,
    target_concept: int | None = None,
) -> dict[str, Any]:
    """Unloads Ollama VRAM and runs NeuroGraph-DQ Dijkstra-Q sparse LoRA sleep consolidation."""
    return neurograph.run_sleep_consolidation(
        steps=steps,
        dry_run=dry_run,
        target_concept=target_concept,
    )


@mcp.tool()
def code_graph_index(
    path: str,
    project: str | None = None,
    max_files: int = 400,
) -> dict[str, Any]:
    """Build an AST/regex call & inheritance graph with semantic embeddings for a codebase."""
    return _get_graph().index_project(path=path, project=project, max_files=max_files)


@mcp.tool()
def code_graph_blast_radius(
    symbol_query: str,
    project: str | None = None,
    max_depth: int = 4,
    direction: str = "callers",
) -> dict[str, Any]:
    """Run Dijkstra impact analysis to find callers/callees affected by changing a symbol."""
    return _get_graph().blast_radius(
        symbol_query=symbol_query,
        project=project,
        max_depth=max_depth,
        direction=direction,
    )


@mcp.tool()
def code_graph_path(
    source_query: str,
    target_query: str,
    project: str | None = None,
) -> dict[str, Any]:
    """Find the shortest call/inheritance chain between two symbols via Dijkstra."""
    return _get_graph().shortest_path(
        source_query=source_query,
        target_query=target_query,
        project=project,
    )


@mcp.tool()
def memory_record(
    title: str,
    problem: str,
    solution: str,
    root_cause: str = "",
    kind: str = "error",
    project: str = "",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Store an engineering error, fix, or decision in the Q-learning episodic memory."""
    return _get_memory().record(
        title=title,
        problem=problem,
        solution=solution,
        root_cause=root_cause,
        kind=kind,
        project=project,
        tags=tags,
    )


@mcp.tool()
def memory_recall(
    query: str,
    kind: str | None = None,
    project: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Recall past engineering episodes ranked by semantic similarity, Q-value, and recency."""
    return _get_memory().recall(
        query=query,
        kind=kind,
        project=project,
        top_k=top_k,
    )


@mcp.tool()
def memory_feedback(
    episode_id: int,
    helpful: bool = True,
) -> dict[str, Any]:
    """Reinforce or penalize a recalled episode and its linked neighbors via Bellman Q-update."""
    return _get_memory().feedback(episode_id=episode_id, helpful=helpful)


@mcp.tool()
def memory_manage(
    action: str = "list",
    episode_id: int | None = None,
    kind: str | None = None,
    project: str | None = None,
    limit: int = 25,
    max_q: float = -0.3,
    min_failures: int = 2,
) -> dict[str, Any]:
    """List, delete, or prune stale episodes in the Q-learning episodic memory."""
    return _get_memory().manage(
        action=action,
        episode_id=episode_id,
        kind=kind,
        project=project,
        limit=limit,
        max_q=max_q,
        min_failures=min_failures,
    )


@mcp.tool()
def context_pack(
    query: str,
    project: str | None = None,
    collection: str | None = None,
    repo_path: str | None = None,
    symbol_query: str | None = None,
    top_k_rag: int = 4,
    top_k_memory: int = 3,
    max_depth: int = 2,
    max_chars_per_snippet: int = 600,
) -> dict[str, Any]:
    """Bundle local RAG snippets, AST code graph impact, and Q-memory episodes in one call."""
    return workflow.build_context_pack(
        rag_index=_get_rag(),
        code_graph=_get_graph(),
        memory=_get_memory(),
        query=query,
        project=project,
        collection=collection,
        repo_path=repo_path,
        symbol_query=symbol_query,
        top_k_rag=top_k_rag,
        top_k_memory=top_k_memory,
        max_depth=max_depth,
        max_chars_per_snippet=max_chars_per_snippet,
    )


@mcp.tool()
def git_diff_impact(
    repo_path: str,
    project: str | None = None,
    base_ref: str = "HEAD",
    staged: bool = False,
    max_depth: int = 3,
    auto_index: bool = True,
    include_memory: bool = True,
) -> dict[str, Any]:
    """Analyze changed symbols in git diff, find impacted callers via Dijkstra, and check past pitfalls."""
    return workflow.analyze_git_diff_impact(
        code_graph=_get_graph(),
        memory=_get_memory(),
        repo_path=repo_path,
        project=project,
        base_ref=base_ref,
        staged=staged,
        max_depth=max_depth,
        auto_index=auto_index,
        include_memory=include_memory,
    )


@mcp.tool()
def gpu_meta_optimize(
    algorithm: str = "woa",
    selection: str = "auto",
    objective: str = "rastrigin",
    dim: int = 30,
    lower: float = -5.12,
    upper: float = 5.12,
    bounds: list[list[float]] | None = None,
    population: int = 1024,
    iterations: int = 300,
    migration_rate: float | None = None,
    objective_file: str | None = None,
    objective_fn: str = "evaluate",
    seed: int = 42,
) -> dict[str, Any]:
    """Run GPU-accelerated ABC, WOA, or HHO optimization with CUDA warp-level selection."""
    return gpu_optimizer.run_meta_optimization(
        algorithm=algorithm,
        selection=selection,
        objective=objective,
        dim=dim,
        lower=lower,
        upper=upper,
        bounds=bounds,
        population=population,
        iterations=iterations,
        migration_rate=migration_rate,
        objective_file=objective_file,
        objective_fn=objective_fn,
        seed=seed,
    )


@mcp.tool()
def cpp_autotune(
    code: str,
    harness_code: str,
    param_space: dict[str, list[int]],
    lang: str = "cpp",
    max_evals: int = 12,
    bench_repeats: int = 5,
    pin_cpu_core: int = 2,
    strict_warnings: bool = False,
    seed: int = 42,
    record_to_memory: bool = False,
    project: str = "",
) -> dict[str, Any]:
    """Closed-loop RTX 4050 CUDA surrogate + ASan/UBSan two-stage C/C++ `#define` autotuner."""
    return cpp_autotuner.autotune_cpp_kernel(
        code=code,
        harness_code=harness_code,
        param_space=param_space,
        lang=lang,
        max_evals=max_evals,
        bench_repeats=bench_repeats,
        pin_cpu_core=pin_cpu_core,
        strict_warnings=strict_warnings,
        seed=seed,
        record_to_memory=record_to_memory,
        project=project,
        memory=_get_memory() if record_to_memory else None,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

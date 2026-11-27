"""Local runtime management for LM Studio, Ollama, and NVIDIA GPU telemetry."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import httpx

from .config import DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL, DEFAULT_NUM_CTX, LM_STUDIO_URL, OLLAMA_URL


_EMBED_MODEL_CACHE: dict[str, tuple[float, str]] = {}
_EMBED_CACHE_TTL_S = 30.0
_EMBED_LOCK = threading.Lock()
_EMBED_HTTP_CLIENT: httpx.Client | None = None
_EMBED_VEC_CACHE: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
_EMBED_VEC_CACHE_MAX = 512


def _get_embed_client(reset: bool = False) -> httpx.Client:
    """Return a persistent keep-alive HTTP client for low-latency localhost embeddings."""
    global _EMBED_HTTP_CLIENT
    with _EMBED_LOCK:
        if reset and _EMBED_HTTP_CLIENT is not None:
            try:
                _EMBED_HTTP_CLIENT.close()
            except Exception:
                pass
            _EMBED_HTTP_CLIENT = None
        if _EMBED_HTTP_CLIENT is None or _EMBED_HTTP_CLIENT.is_closed:
            _EMBED_HTTP_CLIENT = httpx.Client(
                trust_env=False,
                timeout=60.0,
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
            )
        return _EMBED_HTTP_CLIENT


def clear_embed_cache() -> None:
    """Clear in-memory embedding query cache (useful in isolated tests)."""
    with _EMBED_LOCK:
        _EMBED_VEC_CACHE.clear()
        _EMBED_MODEL_CACHE.clear()


def _http_client(timeout_s: float) -> httpx.Client:
    """Create an HTTP client that bypasses system proxy settings for localhost."""
    return httpx.Client(trust_env=False, timeout=timeout_s)


def _win_creationflags(new_group: bool = False) -> int:
    """Return Windows creation flags that hide console windows without detaching from the console subsystem."""
    if os.name != "nt":
        return 0
    flags = subprocess.CREATE_NO_WINDOW
    if new_group:
        flags |= subprocess.CREATE_NEW_PROCESS_GROUP
    return flags


def _find_lms_exe() -> str | None:
    found = shutil.which("lms")
    if found:
        return found
    candidate = Path.home() / ".lmstudio" / "bin" / "lms.exe"
    return str(candidate) if candidate.exists() else None


def _find_ollama_exe() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    candidate = Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
    return str(candidate) if candidate.exists() else None


def _match_model_id(requested: str, available: list[str]) -> str | None:
    if requested in available:
        return requested
    req_lower = requested.lower()
    for mid in available:
        if req_lower in mid.lower():
            return mid
    if "nomic-embed" in req_lower:
        for mid in available:
            if "nomic-embed" in mid.lower():
                return mid
    return None


def _parse_optional_int(raw: str) -> int | None:
    txt = raw.strip()
    if not txt or "N/A" in txt or "not supported" in txt.lower():
        return None
    try:
        return int(float(txt))
    except ValueError:
        return None


def get_gpu_status() -> dict[str, Any]:
    """Query nvidia-smi for GPU memory, compute capability, temperature, and utilization telemetry."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,temperature.gpu,utilization.gpu,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            creationflags=_win_creationflags(),
        )
        if proc.returncode != 0:
            return {"available": False, "gpus": [], "error": proc.stderr.strip() or f"exit {proc.returncode}"}

        gpus: list[dict[str, Any]] = []
        for raw_line in proc.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7:
                cap = parts[1].strip()
                cap_clean = cap if cap and "N/A" not in cap else ""
                sm_arch = f"sm_{cap_clean.replace('.', '')}" if cap_clean else None
                gpus.append(
                    {
                        "name": parts[0],
                        "compute_cap": cap_clean or None,
                        "sm_arch": sm_arch,
                        "temperature_c": _parse_optional_int(parts[2]),
                        "utilization_pct": _parse_optional_int(parts[3]),
                        "total_mb": int(float(parts[4])),
                        "used_mb": int(float(parts[5])),
                        "free_mb": int(float(parts[6])),
                    }
                )
        if not gpus:
            return {"available": False, "gpus": [], "error": "No GPUs reported by nvidia-smi"}
        first = gpus[0]
        return {
            "available": True,
            "name": first["name"],
            "compute_cap": first["compute_cap"],
            "sm_arch": first["sm_arch"],
            "temperature_c": first["temperature_c"],
            "utilization_pct": first["utilization_pct"],
            "total_mb": first["total_mb"],
            "used_mb": first["used_mb"],
            "free_mb": first["free_mb"],
            "gpus": gpus,
        }
    except Exception as exc:
        return {"available": False, "gpus": [], "error": str(exc)}


def check_lmstudio() -> dict[str, Any]:
    """Check whether the LM Studio local server is reachable and list loaded models."""
    try:
        with _http_client(2.5) as client:
            resp = client.get(f"{LM_STUDIO_URL}/v1/models")
            resp.raise_for_status()
            payload = resp.json()
        models = [
            item["id"]
            for item in payload.get("data", [])
            if isinstance(item, dict) and item.get("id")
        ]
        return {"running": True, "url": LM_STUDIO_URL, "models": models, "error": None}
    except Exception as exc:
        return {"running": False, "url": LM_STUDIO_URL, "models": [], "error": str(exc)}


def ensure_lmstudio_running(timeout_s: float = 20.0) -> dict[str, Any]:
    """Ensure the LM Studio HTTP server is listening, starting it via `lms` if needed."""
    status = check_lmstudio()
    if status["running"]:
        return status

    lms_exe = _find_lms_exe()
    if not lms_exe:
        return {
            "running": False,
            "url": LM_STUDIO_URL,
            "models": [],
            "error": "LM Studio server is not running and `lms` CLI was not found.",
        }

    try:
        proc = subprocess.run(
            [lms_exe, "server", "start"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            timeout=15.0,
            creationflags=_win_creationflags(),
        )
    except Exception as exc:
        return {
            "running": False,
            "url": LM_STUDIO_URL,
            "models": [],
            "error": f"Failed to run `lms server start`: {exc}",
        }

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = check_lmstudio()
        if status["running"]:
            return status
        time.sleep(0.4)

    detail = (proc.stderr or proc.stdout or "").strip()
    return {
        "running": False,
        "url": LM_STUDIO_URL,
        "models": [],
        "error": f"LM Studio server did not respond within {timeout_s:.1f}s. {detail}".strip(),
    }


def ensure_embed_model_loaded(model: str = DEFAULT_EMBED_MODEL) -> dict[str, Any]:
    """Ensure LM Studio is running and the embedding model is loaded."""
    status = ensure_lmstudio_running()
    if not status["running"]:
        raise RuntimeError(status.get("error") or "LM Studio server is unavailable.")

    matched = _match_model_id(model, status["models"])
    if matched:
        return {"ok": True, "model": matched, "models": status["models"], "already_loaded": True}

    lms_exe = _find_lms_exe()
    if not lms_exe:
        raise RuntimeError(
            f"Model '{model}' is not loaded in LM Studio and `lms` CLI was not found."
        )

    proc = subprocess.run(
        [lms_exe, "load", model, "--yes", "--ttl", "1800"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        timeout=45.0,
        creationflags=_win_creationflags(),
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"`lms load {model}` failed (exit {proc.returncode}): {detail}")

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        status = check_lmstudio()
        matched = _match_model_id(model, status["models"])
        if matched:
            return {"ok": True, "model": matched, "models": status["models"], "already_loaded": False}
        time.sleep(0.35)

    raise RuntimeError(f"Model '{model}' was loaded via `lms` but did not appear in /v1/models.")


def _resolve_cached_embed_model(model: str) -> str:
    now = time.monotonic()
    with _EMBED_LOCK:
        cached = _EMBED_MODEL_CACHE.get(model)
        if cached is not None and (now - cached[0]) < _EMBED_CACHE_TTL_S:
            return cached[1]
    loaded = ensure_embed_model_loaded(model)
    resolved = str(loaded["model"])
    with _EMBED_LOCK:
        _EMBED_MODEL_CACHE[model] = (time.monotonic(), resolved)
    return resolved


def embed_texts(
    texts: list[str],
    model: str = DEFAULT_EMBED_MODEL,
    batch_size: int = 16,
) -> list[list[float]]:
    """Compute embeddings via keep-alive LM Studio HTTP client with short-string LRU vector cache."""
    if not texts:
        return []

    resolved_model = _resolve_cached_embed_model(model)
    sanitized = [(t[:6000] if t and t.strip() else " ") for t in texts]
    vectors: list[list[float] | None] = [None] * len(sanitized)
    miss_indices: list[int] = []
    miss_texts: list[str] = []

    with _EMBED_LOCK:
        for idx, s_txt in enumerate(sanitized):
            if len(s_txt) <= 1000:
                key = (resolved_model, s_txt)
                hit = _EMBED_VEC_CACHE.get(key)
                if hit is not None:
                    _EMBED_VEC_CACHE.move_to_end(key)
                    vectors[idx] = list(hit)
                    continue
            miss_indices.append(idx)
            miss_texts.append(s_txt)

    if not miss_texts:
        return [v for v in vectors if v is not None]

    fetched_vecs: list[list[float]] = []
    client = _get_embed_client()
    step = max(1, batch_size)
    for i in range(0, len(miss_texts), step):
        batch = miss_texts[i : i + step]
        try:
            resp = client.post(
                f"{LM_STUDIO_URL}/v1/embeddings",
                json={"model": resolved_model, "input": batch},
            )
            resp.raise_for_status()
        except Exception:
            with _EMBED_LOCK:
                _EMBED_MODEL_CACHE.pop(model, None)
            loaded = ensure_embed_model_loaded(model)
            resolved_model = str(loaded["model"])
            with _EMBED_LOCK:
                _EMBED_MODEL_CACHE[model] = (time.monotonic(), resolved_model)
            client = _get_embed_client(reset=True)
            resp = client.post(
                f"{LM_STUDIO_URL}/v1/embeddings",
                json={"model": resolved_model, "input": batch},
            )
            resp.raise_for_status()

        data = resp.json().get("data", [])
        data.sort(key=lambda item: item.get("index", 0))
        for item in data:
            fetched_vecs.append([float(x) for x in item["embedding"]])

    if len(fetched_vecs) != len(miss_texts):
        raise RuntimeError(
            f"Embedding count mismatch: requested {len(miss_texts)}, received {len(fetched_vecs)}."
        )

    with _EMBED_LOCK:
        for orig_idx, s_txt, vec in zip(miss_indices, miss_texts, fetched_vecs):
            vectors[orig_idx] = vec
            if len(s_txt) <= 1000:
                key = (resolved_model, s_txt)
                _EMBED_VEC_CACHE[key] = list(vec)
                _EMBED_VEC_CACHE.move_to_end(key)
                while len(_EMBED_VEC_CACHE) > _EMBED_VEC_CACHE_MAX:
                    _EMBED_VEC_CACHE.popitem(last=False)

    return [v if v is not None else [] for v in vectors]


def check_ollama() -> dict[str, Any]:
    """Check whether Ollama is serving and list installed and currently loaded models."""
    try:
        with _http_client(2.5) as client:
            tags_resp = client.get(f"{OLLAMA_URL}/api/tags")
            tags_resp.raise_for_status()
            tags_data = tags_resp.json()

            ps_resp = client.get(f"{OLLAMA_URL}/api/ps")
            ps_resp.raise_for_status()
            ps_data = ps_resp.json()

        installed = [
            m["name"]
            for m in tags_data.get("models", [])
            if isinstance(m, dict) and m.get("name")
        ]
        loaded = [
            {
                "name": m.get("name"),
                "size_vram_mb": round(float(m.get("size_vram", 0)) / (1024 * 1024), 1),
                "size_mb": round(float(m.get("size", 0)) / (1024 * 1024), 1),
            }
            for m in ps_data.get("models", [])
            if isinstance(m, dict) and m.get("name")
        ]
        return {
            "running": True,
            "url": OLLAMA_URL,
            "installed_models": installed,
            "loaded_models": loaded,
            "error": None,
        }
    except Exception as exc:
        return {
            "running": False,
            "url": OLLAMA_URL,
            "installed_models": [],
            "loaded_models": [],
            "error": str(exc),
        }


def ensure_ollama_running(timeout_s: float = 20.0) -> dict[str, Any]:
    """Ensure headless `ollama serve` is running without invoking the desktop GUI launcher."""
    status = check_ollama()
    if status["running"]:
        return status

    ollama_exe = _find_ollama_exe()
    if not ollama_exe:
        return {
            "running": False,
            "url": OLLAMA_URL,
            "installed_models": [],
            "loaded_models": [],
            "error": "Ollama server is not running and `ollama.exe` was not found.",
        }

    ollama_env = dict(os.environ)
    ollama_env.setdefault("OLLAMA_FLASH_ATTENTION", "1")
    ollama_env.setdefault("OLLAMA_KV_CACHE_TYPE", "q8_0")
    ollama_env.setdefault("OLLAMA_NUM_PARALLEL", "1")
    ollama_env.setdefault("OLLAMA_MAX_LOADED_MODELS", "1")

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": ollama_env,
    }
    flags = _win_creationflags(new_group=True)
    if flags:
        popen_kwargs["creationflags"] = flags

    try:
        subprocess.Popen([ollama_exe, "serve"], **popen_kwargs)
    except Exception as exc:
        return {
            "running": False,
            "url": OLLAMA_URL,
            "installed_models": [],
            "loaded_models": [],
            "error": f"Failed to spawn `ollama serve`: {exc}",
        }

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = check_ollama()
        if status["running"]:
            return status
        time.sleep(0.4)

    return {
        "running": False,
        "url": OLLAMA_URL,
        "installed_models": [],
        "loaded_models": [],
        "error": f"Ollama server did not respond within {timeout_s:.1f}s.",
    }


def ollama_unload_all() -> dict[str, Any]:
    """Unload any models currently held in Ollama VRAM."""
    status = check_ollama()
    if not status["running"]:
        return {"ok": True, "unloaded": [], "note": "Ollama server not running"}

    loaded_names = [m["name"] for m in status["loaded_models"] if m.get("name")]
    if not loaded_names:
        return {"ok": True, "unloaded": [], "note": "No Ollama models loaded in memory"}

    unloaded: list[str] = []
    errors: list[str] = []
    with _http_client(15.0) as client:
        for name in loaded_names:
            try:
                resp = client.post(
                    f"{OLLAMA_URL}/api/generate",
                    json={"model": name, "keep_alive": 0},
                )
                resp.raise_for_status()
                unloaded.append(name)
            except Exception as exc:
                errors.append(f"{name}: {exc}")

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        after = check_ollama()
        if not after.get("loaded_models"):
            break
        time.sleep(0.25)

    return {"ok": len(errors) == 0, "unloaded": unloaded, "errors": errors}


def _chat_with_client(
    client: httpx.Client,
    prompt: str,
    system: str,
    model: str,
    backend_norm: str,
    temperature: float,
    max_tokens: int,
    keep_alive: str,
    num_ctx: int | None,
) -> dict[str, Any]:
    messages: list[dict[str, str]] = []
    if system and system.strip():
        messages.append({"role": "system", "content": system.strip()})
    messages.append({"role": "user", "content": prompt})

    t0 = time.perf_counter()
    if backend_norm == "ollama":
        try:
            resp = client.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "keep_alive": keep_alive,
                    "options": {
                        "temperature": float(temperature),
                        "num_predict": int(max_tokens),
                        "num_ctx": int(num_ctx or DEFAULT_NUM_CTX),
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            msg = data.get("message") or {}
            return {
                "ok": True,
                "backend": "ollama",
                "model": data.get("model", model),
                "content": (msg.get("content") or "").strip(),
                "latency_ms": latency_ms,
                "prompt_eval_count": data.get("prompt_eval_count"),
                "eval_count": data.get("eval_count"),
            }
        except Exception as exc:
            return {"ok": False, "backend": "ollama", "model": model, "error": str(exc)}

    if backend_norm == "lmstudio":
        try:
            resp = client.post(
                f"{LM_STUDIO_URL}/v1/chat/completions",
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": float(temperature),
                    "max_tokens": int(max_tokens),
                },
            )
            resp.raise_for_status()
            data = resp.json()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            choices = data.get("choices") or []
            content = ""
            if choices and isinstance(choices[0], dict):
                content = ((choices[0].get("message") or {}).get("content") or "").strip()
            usage = data.get("usage") or {}
            return {
                "ok": True,
                "backend": "lmstudio",
                "model": model,
                "content": content,
                "latency_ms": latency_ms,
                "prompt_eval_count": usage.get("prompt_tokens"),
                "eval_count": usage.get("completion_tokens"),
            }
        except Exception as exc:
            return {"ok": False, "backend": "lmstudio", "model": model, "error": str(exc)}

    return {
        "ok": False,
        "backend": backend_norm,
        "model": model,
        "error": f"Unsupported backend '{backend_norm}'. Expected 'ollama' or 'lmstudio'.",
    }


def local_chat(
    prompt: str,
    system: str = "",
    model: str = DEFAULT_CHAT_MODEL,
    backend: str = "ollama",
    temperature: float = 0.2,
    max_tokens: int = 1024,
    keep_alive: str = "5m",
    num_ctx: int | None = None,
) -> dict[str, Any]:
    """Run a chat completion against Ollama (default) or an already-loaded LM Studio model."""
    backend_norm = (backend or "ollama").strip().lower()
    resolved_model = model

    if backend_norm == "ollama":
        status = ensure_ollama_running()
        if not status["running"]:
            return {"ok": False, "backend": "ollama", "model": model, "error": status.get("error")}
    elif backend_norm == "lmstudio":
        status = ensure_lmstudio_running()
        if not status["running"]:
            return {"ok": False, "backend": "lmstudio", "model": model, "error": status.get("error")}
        matched = _match_model_id(model, status["models"])
        if not matched:
            return {
                "ok": False,
                "backend": "lmstudio",
                "model": model,
                "loaded_models": status["models"],
                "error": (
                    f"Model '{model}' is not loaded in LM Studio. Load it explicitly first "
                    f"(auto-loading large models onto 6 GB VRAM is disabled by default), or use "
                    f"backend='ollama' with '{DEFAULT_CHAT_MODEL}'."
                ),
            }
        resolved_model = matched
    else:
        return {
            "ok": False,
            "backend": backend_norm,
            "model": model,
            "error": f"Unsupported backend '{backend}'. Expected 'ollama' or 'lmstudio'.",
        }

    with _http_client(180.0) as client:
        return _chat_with_client(
            client=client,
            prompt=prompt,
            system=system,
            model=resolved_model,
            backend_norm=backend_norm,
            temperature=temperature,
            max_tokens=max_tokens,
            keep_alive=keep_alive,
            num_ctx=num_ctx,
        )


def local_batch_process(
    items: list[str],
    instruction: str,
    model: str = DEFAULT_CHAT_MODEL,
    backend: str = "ollama",
    max_tokens_per_item: int = 256,
) -> dict[str, Any]:
    """Process a batch of text items sequentially using a single keep-alive HTTP client."""
    if not items:
        return {"ok": False, "error": "items must be a non-empty list of strings."}

    backend_norm = (backend or "ollama").strip().lower()
    resolved_model = model
    if backend_norm == "ollama":
        status = ensure_ollama_running()
        if not status["running"]:
            return {"ok": False, "backend": "ollama", "model": model, "error": status.get("error")}
    elif backend_norm == "lmstudio":
        status = ensure_lmstudio_running()
        if not status["running"]:
            return {"ok": False, "backend": "lmstudio", "model": model, "error": status.get("error")}
        matched = _match_model_id(model, status["models"])
        if not matched:
            return {
                "ok": False,
                "backend": "lmstudio",
                "model": model,
                "loaded_models": status["models"],
                "error": f"Model '{model}' is not loaded in LM Studio.",
            }
        resolved_model = matched
    else:
        return {
            "ok": False,
            "backend": backend_norm,
            "model": model,
            "error": f"Unsupported backend '{backend}'. Expected 'ollama' or 'lmstudio'.",
        }

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    succeeded = 0
    instr_clean = instruction.strip()

    with _http_client(180.0) as client:
        for idx, item in enumerate(items):
            prompt = f"{instr_clean}\n\n---\n{item}"
            res = _chat_with_client(
                client=client,
                prompt=prompt,
                system="",
                model=resolved_model,
                backend_norm=backend_norm,
                temperature=0.1,
                max_tokens=max_tokens_per_item,
                keep_alive="5m",
                num_ctx=None,
            )
            if res.get("ok"):
                succeeded += 1
            results.append(
                {
                    "index": idx,
                    "ok": bool(res.get("ok")),
                    "input_preview": item[:120],
                    "output": res.get("content", ""),
                    "latency_ms": res.get("latency_ms"),
                    "error": res.get("error"),
                }
            )

    return {
        "ok": succeeded == len(items),
        "backend": backend_norm,
        "model": resolved_model,
        "total_items": len(items),
        "succeeded": succeeded,
        "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "results": results,
    }

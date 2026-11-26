"""Configuration paths and runtime defaults for local-ai-mcp."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

RAG_DB_PATH = Path(os.environ.get("LOCAL_AI_RAG_DB", str(DATA_DIR / "rag_index.sqlite")))
BRAIN_DB_PATH = Path(os.environ.get("LOCAL_AI_BRAIN_DB", str(DATA_DIR / "brain.sqlite")))
LM_STUDIO_URL = os.environ.get("LOCAL_AI_LMSTUDIO_URL", "http://127.0.0.1:1234").rstrip("/")
OLLAMA_URL = os.environ.get("LOCAL_AI_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")

DEFAULT_EMBED_MODEL = os.environ.get(
    "LOCAL_AI_EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5"
)
DEFAULT_CHAT_MODEL = os.environ.get("LOCAL_AI_CHAT_MODEL", "qwen2.5-coder:7b")
DEFAULT_NUM_CTX = max(512, int(os.environ.get("LOCAL_AI_NUM_CTX", "2048")))

NEUROGRAPH_DIR = Path(
    os.environ.get("LOCAL_AI_NEUROGRAPH_DIR", str(Path.home() / "Desktop" / "models"))
)
PYTHON_EXE = sys.executable

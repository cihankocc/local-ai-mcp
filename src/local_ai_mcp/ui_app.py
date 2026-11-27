"""Self-contained HTML loader for the Local AI Lab MCP App (`ui://local-ai/dashboard.html`)."""

from __future__ import annotations

import os
from pathlib import Path

DASHBOARD_URI = "ui://local-ai/dashboard.html"
DEFAULT_HTML_PATH = Path(__file__).resolve().parent / "assets" / "dashboard.html"


def load_dashboard_html() -> str:
    """Return the bundled MCP App HTML document (supports env override for fast UI iteration)."""
    override = os.environ.get("LOCAL_AI_DASHBOARD_HTML", "").strip()
    target = Path(override).expanduser() if override else DEFAULT_HTML_PATH
    if not target.exists():
        return (
            "<!doctype html><html><body style='font-family:system-ui;padding:24px'>"
            "<h2>Local AI Lab</h2>"
            f"<p>Dashboard bundle missing at <code>{target}</code>. Run <code>npm run build</code> in <code>ui/</code>.</p>"
            "</body></html>"
        )
    return target.read_text(encoding="utf-8", errors="replace")

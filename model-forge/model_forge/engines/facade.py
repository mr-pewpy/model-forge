"""First-class engine detector for a Model Forge OpenAI-compatible facade.

Probes ``GET <root>/health`` for the ``facade.identity == "model-forge-facade"``
marker and reads ``/v1/models`` via ``openai_compat.served_models``.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .base import EngineStatus, root_url
from .openai_compat import served_models

DEFAULT_ROOT = "http://127.0.0.1:8080"


def fetch_facade_health(base_url: str | None = None,
                        timeout: float = 2.0) -> dict | None:
    """GET ``<root>/health`` and return the ``facade`` telemetry dict iff
    ``facade.identity == "model-forge-facade"``, else ``None``."""
    root = root_url(base_url or "") or DEFAULT_ROOT
    try:
        with urllib.request.urlopen(f"{root}/health", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    facade = data.get("facade")
    if isinstance(facade, dict) and facade.get("identity") == "model-forge-facade":
        return facade
    return None


def fetch_facade_storage(base_url: str | None = None,
                         timeout: float = 3.0) -> tuple[dict | None, str]:
    """GET ``<root>/storage`` on a Model Forge facade.

    Returns ``(payload, "")`` on HTTP 200 with a JSON dict carrying
    ``ok: True``, or ``(None, reason)`` fail-soft on 404/network/parse errors.
    """
    root = root_url(base_url or "") or DEFAULT_ROOT
    try:
        with urllib.request.urlopen(f"{root}/storage", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None, f"facade at {root} does not expose GET /storage (HTTP 404)"
        return None, f"facade /storage returned HTTP {exc.code} at {root}"
    except Exception as exc:
        return None, f"could not reach facade /storage at {root}: {exc}"
    if not isinstance(data, dict) or not data.get("ok"):
        return None, f"unexpected /storage payload from {root}"
    return data, ""


def detect(base_url: str | None = None) -> EngineStatus:
    """Probe ``base_url`` (default ``http://127.0.0.1:8080``) for a Model Forge
    facade."""
    root = root_url(base_url) or DEFAULT_ROOT
    info = fetch_facade_health(root)
    if not info:
        return EngineStatus(
            id="model-forge-facade",
            display_name="Model Forge Facade",
            available=False,
            endpoint=root,
            detail=f"no Model Forge facade answering at {root}",
        )
    models = served_models(root)
    raw_caps = info.get("capabilities")
    if isinstance(raw_caps, (list, tuple)) and raw_caps:
        caps = tuple(str(c) for c in raw_caps if c)
    else:
        caps = ("chat",)
    ver = str(info.get("version") or "").strip()
    chat_model = str(info.get("chat_model") or "").strip()
    parts = ["model-forge-facade"]
    if ver:
        parts.append(ver)
    if chat_model:
        parts.append(f"({chat_model})")
    return EngineStatus(
        id="model-forge-facade",
        display_name="Model Forge Facade",
        available=True,
        endpoint=root,
        modalities=caps,
        models_loaded=tuple(models),
        detail=" ".join(parts),
    )

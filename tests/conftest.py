"""Pytest configuration — ensure hermes_sdk is importable from the local
Hermes checkout without hardcoding user-specific paths, and isolate each test
from the real user's ~/.hermes directory."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


def _ensure_hermes_sdk_on_path() -> None:
    env_root = os.environ.get("HERMES_AGENT_ROOT", "").strip()
    candidates = []
    if env_root:
        candidates.append(Path(env_root).expanduser())
    candidates.append(Path.home() / ".hermes" / "hermes-agent")
    for root in candidates:
        if (root / "hermes_sdk" / "__init__.py").is_file():
            root_str = str(root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            return


_ensure_hermes_sdk_on_path()

try:
    import hermes_sdk.providers as _sdk_providers
    for _attr in (
        "ImageGenProvider", "VideoGenProvider", "ProviderProfile",
        "DEFAULT_ASPECT_RATIO", "error_response", "image_result",
        "resolve_aspect_ratio", "save_b64_image", "video_error", "video_result",
    ):
        getattr(_sdk_providers, _attr, None)
except Exception:
    pass


@pytest.fixture(autouse=True)
def _isolate_sdk_runtime(monkeypatch, tmp_path):
    """Isolate HERMES_HOME per test and honor legacy sys.modules test fakes
    when no hermes_sdk Services instance is bound."""
    from model_forge import sdk_runtime

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "_hermes_home"))
    sdk_runtime.unbind_services()

    orig_data_dir = sdk_runtime.get_data_dir
    orig_secret = sdk_runtime.get_secret
    orig_load_ro = sdk_runtime.load_config_readonly
    orig_load = sdk_runtime.load_config
    orig_save = sdk_runtime.save_config
    orig_persist = sdk_runtime.persist_model_selection
    orig_read_blocked = sdk_runtime.raise_if_read_blocked
    orig_url_safe = sdk_runtime.check_url_safe

    def _data_dir(plugin_name: str = "model-forge") -> Path:
        if sdk_runtime.get_services() is None:
            mod = sys.modules.get("plugins.plugin_storage")
            if mod is not None and hasattr(mod, "plugin_data_dir"):
                return Path(mod.plugin_data_dir(plugin_name))
        return orig_data_dir(plugin_name)

    def _secret(name: str, default: str = "") -> str:
        if sdk_runtime.get_services() is None:
            mod = sys.modules.get("agent.secret_scope")
            if mod is not None and hasattr(mod, "get_secret_str"):
                return str(mod.get_secret_str(name, default))
        return orig_secret(name, default)

    def _load_ro() -> dict:
        if sdk_runtime.get_services() is None:
            mod = sys.modules.get("hermes_cli.config")
            if mod is not None and hasattr(mod, "load_config_readonly"):
                return mod.load_config_readonly() or {}
        return orig_load_ro()

    def _load() -> dict:
        if sdk_runtime.get_services() is None:
            mod = sys.modules.get("hermes_cli.config")
            if mod is not None and hasattr(mod, "load_config"):
                return mod.load_config() or {}
        return orig_load()

    def _save(cfg: dict) -> None:
        if sdk_runtime.get_services() is None:
            mod = sys.modules.get("hermes_cli.config")
            if mod is not None and hasattr(mod, "save_config"):
                mod.save_config(cfg)
                return
        orig_save(cfg)

    def _persist(model_id: str, provider: str, base_url: str = "", *, api_mode: str = "") -> dict:
        if sdk_runtime.get_services() is None:
            mod = sys.modules.get("hermes_cli.model_setup")
            if mod is not None and hasattr(mod, "persist_model_selection"):
                return mod.persist_model_selection(
                    model_id, provider, base_url=base_url, api_mode=api_mode
                )
        return orig_persist(model_id, provider, base_url=base_url, api_mode=api_mode)

    def _read_blocked(path) -> None:
        if sdk_runtime.get_services() is None:
            mod = sys.modules.get("agent.file_safety")
            if mod is not None and hasattr(mod, "raise_if_read_blocked"):
                mod.raise_if_read_blocked(path)
                return
        orig_read_blocked(path)

    def _url_safe(url: str) -> bool:
        if sdk_runtime.get_services() is None:
            mod = sys.modules.get("tools.url_safety")
            if mod is not None and hasattr(mod, "is_safe_url"):
                return bool(mod.is_safe_url(url))
        return orig_url_safe(url)

    monkeypatch.setattr(sdk_runtime, "get_data_dir", _data_dir)
    monkeypatch.setattr(sdk_runtime, "get_secret", _secret)
    monkeypatch.setattr(sdk_runtime, "load_config_readonly", _load_ro)
    monkeypatch.setattr(sdk_runtime, "load_config", _load)
    monkeypatch.setattr(sdk_runtime, "save_config", _save)
    monkeypatch.setattr(sdk_runtime, "persist_model_selection", _persist)
    monkeypatch.setattr(sdk_runtime, "raise_if_read_blocked", _read_blocked)
    monkeypatch.setattr(sdk_runtime, "check_url_safe", _url_safe)
    yield
    sdk_runtime.unbind_services()

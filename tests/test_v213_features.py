"""Unit tests for v2.1.3 features:
- Curated catalog additions (muse-glimmer-1.5-30b, mistral-5-nano-95b-a7b)
- Chat-only facade (gen_container=""), llamacpp chat_engine, multi-GPU telemetry
- Read-only GET /storage route on facade + remote model_forge_storage(action="list", target=...)
- Live facade telemetry in model_forge_status
- Custom provider naming ("Local" -> slug "custom:local")
"""

from __future__ import annotations

import json
import sys
import types
import urllib.request
import threading
from pathlib import Path

import pytest


def _install_fake_hermes(monkeypatch, tmp_path):
    """Minimal fake Hermes runtime so tools.py handlers run without Hermes core."""
    data_dir = tmp_path / "plugin_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    plugins_pkg = types.ModuleType("plugins")
    plugin_storage = types.ModuleType("plugins.plugin_storage")
    plugin_storage.plugin_data_dir = lambda name="model-forge": data_dir
    plugins_pkg.plugin_storage = plugin_storage
    monkeypatch.setitem(sys.modules, "plugins", plugins_pkg)
    monkeypatch.setitem(sys.modules, "plugins.plugin_storage", plugin_storage)

    hermes_cli = types.ModuleType("hermes_cli")
    cfg_mod = types.ModuleType("hermes_cli.config")
    cfg_mod.load_config = lambda: {}
    cfg_mod.save_config = lambda cfg: None
    hermes_cli.config = cfg_mod
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", cfg_mod)

    agent_pkg = types.ModuleType("agent")
    secret_scope = types.ModuleType("agent.secret_scope")
    secret_scope.get_secret = lambda *a, **kw: ""
    agent_pkg.secret_scope = secret_scope
    monkeypatch.setitem(sys.modules, "agent", agent_pkg)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", secret_scope)


# ---------------------------------------------------------------------------
# 1. Curated catalog: muse-glimmer-1.5-30b & mistral-5-nano-95b-a7b
# ---------------------------------------------------------------------------

def test_catalog_has_muse_glimmer_and_mistral_5_nano():
    from model_forge.registry import MODELS, HardwareProfile, fit_report

    by_id = {m.id: m for m in MODELS}
    assert "muse-glimmer-1.5-30b" in by_id
    assert "mistral-5-nano-95b-a7b" in by_id

    muse = by_id["muse-glimmer-1.5-30b"]
    assert muse.modality == "chat"
    assert muse.vram_gb_min == 18.0
    assert muse.source == "meta-models/Muse-Glimmer-1.5-30B-GGUF"
    assert "llamacpp" in muse.engines and "vllm" in muse.engines
    assert "Apache 2.0" in muse.note
    assert "vision" in muse.note

    mistral = by_id["mistral-5-nano-95b-a7b"]
    assert mistral.modality == "chat"
    assert mistral.vram_gb_min == 44.0
    assert mistral.ram_gb_min == 64.0
    assert "llamacpp" in mistral.engines

    # Single 24 GB GPU fits Muse Glimmer 1.5 INT4, dual 48 GB fits Mistral 5 Nano
    single_24 = HardwareProfile(total_vram_gb=24.0, ram_gb=64.0, platform="linux")
    dual_48 = HardwareProfile(total_vram_gb=48.0, ram_gb=128.0, platform="linux")
    assert fit_report(muse, single_24, ["llamacpp"])["verdict"] == "fits_gpu"
    assert fit_report(mistral, dual_48, ["llamacpp"])["verdict"] == "fits_gpu"


# ---------------------------------------------------------------------------
# 2. Chat-only facade, llamacpp chat_engine, multi-GPU telemetry
# ---------------------------------------------------------------------------

def test_chat_only_facade_health_and_catalog_no_gen_lanes():
    from model_forge.facade import FacadeConfig, FacadeService

    fake_hw = {
        "gpu_count": 2,
        "vram_total_gb": 48.0,
        "vram_used_gb": 16.5,
        "vram_free_gb": 31.5,
        "ram_total_gb": 128.0,
        "ram_available_gb": 96.0,
        "gpus": [
            {"index": 0, "name": "GPU-A", "vram_total_gb": 24.0, "vram_used_gb": 15.0, "vram_free_gb": 9.0,
             "total_gb": 24.0, "used_gb": 15.0, "free_gb": 9.0},
            {"index": 1, "name": "GPU-B", "vram_total_gb": 24.0, "vram_used_gb": 1.5, "vram_free_gb": 22.5,
             "total_gb": 24.0, "used_gb": 1.5, "free_gb": 22.5},
        ],
        "source": "nvidia-smi",
    }
    cfg = FacadeConfig(
        llm_canonical_id="muse-glimmer-1.5-30b",
        llm_served_id="muse-glimmer-1.5-30b",
        chat_engine="llamacpp",
        gen_container="",
        chat_gpu_count=2,
        machine_vram_gb=48.0,
        advertise_legacy_aliases=False,
    )
    svc = FacadeService(
        cfg,
        probes={"llm": lambda: True, "comfy": lambda: True},
        hardware_probe=lambda: fake_hw,
        llm_meta_probe=lambda: {"max_model_len": 131072, "input_modalities": ["text", "image"]},
    )

    h = svc.health()
    assert h["ok"] is True
    assert h["llm"] is True
    assert h["comfy"] is False
    assert h["gen_enabled"] is False
    assert h["mode"] == "chat"
    assert h["comfy_args"] == "disabled"
    assert h["gpu_count"] == 2
    assert len(h["gpus"]) == 2
    assert h["gpus"][0] == {"index": 0, "name": "GPU-A", "used_gb": 15.0, "total_gb": 24.0, "free_gb": 9.0}
    assert h["facade"]["gen_enabled"] is False
    assert h["facade"]["gen_engine"] is None
    assert h["facade"]["chat_engine"] == "llamacpp"
    assert "image" not in h["facade"]["capabilities"]
    assert "video" not in h["facade"]["capabilities"]

    cat = svc.catalog()
    ids = [row["id"] for row in cat["data"]]
    assert ids == ["muse-glimmer-1.5-30b"]
    assert not any(mid.startswith("gen/") for mid in ids)
    assert cat["data"][0]["owned_by"] == "llamacpp"


def test_serve_topology_chat_only_llamacpp_container_and_systemd():
    from model_forge.facade import FacadeConfig
    from model_forge.serve import resolve_settings, topology_bookings, topology_entries

    cfg_container, _, _ = resolve_settings(env={
        "GEN_CONTAINER": "",
        "CHAT_ENGINE": "llamacpp",
        "CHAT_GPU_COUNT": "1",
        "MACHINE_VRAM_GB": "24",
        "LLM_CANONICAL_ID": "muse-glimmer-1.5-30b",
    })
    assert cfg_container.gen_enabled is False
    assert cfg_container.chat_engine == "llamacpp"
    assert cfg_container.chat_gpu_count == 1
    assert cfg_container.machine_vram_gb == 24.0

    entries = topology_entries(cfg_container)
    assert len(entries) == 1
    assert entries[0].engines == ("llamacpp",)
    assert entries[0].runtime["kind"] == "container"
    assert entries[0].runtime["gpu_count"] == 1

    bookings = topology_bookings(cfg_container)
    assert list(bookings.keys()) == ["muse-glimmer-1.5-30b"]

    cfg_systemd = FacadeConfig(
        llm_canonical_id="mistral-5-nano-95b-a7b",
        chat_engine="llamacpp",
        chat_systemd_unit="llamacpp-chat.service",
        gen_container="",
        chat_gpu_count=2,
        machine_vram_gb=48.0,
    )
    sys_entries = topology_entries(cfg_systemd)
    assert len(sys_entries) == 1
    assert sys_entries[0].runtime["kind"] == "systemd"
    assert sys_entries[0].runtime["name"] == "llamacpp-chat.service"
    assert sys_entries[0].runtime["gpu_count"] == 2


# ---------------------------------------------------------------------------
# 3. Facade GET /storage + OpenAPI registration
# ---------------------------------------------------------------------------

def test_facade_storage_route_and_openapi(tmp_path):
    from model_forge.facade import FacadeConfig, build_server
    from model_forge.serve import resolve_settings

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    gguf = models_dir / "muse-glimmer-1.5-30b.gguf"
    gguf.write_bytes(b"0" * 1024)

    cfg, _, _ = resolve_settings(env={
        "GEN_CONTAINER": "",
        "STORAGE_DIRS": str(models_dir),
    })
    assert cfg.storage_dirs == (str(models_dir),)

    server = build_server(cfg, host="127.0.0.1", port=0, probes={"llm": lambda: True})
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/openapi.json", timeout=3) as resp:
            spec = json.loads(resp.read().decode())
        assert "/storage" in spec["paths"]

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/storage", timeout=3) as resp:
            body = json.loads(resp.read().decode())
        assert body["ok"] is True
        assert len(body["entries"]) == 1
        entry = body["entries"][0]
        assert entry["name"] == "muse-glimmer-1.5-30b.gguf"
        assert entry["size_bytes"] == 1024
        assert entry["type"] == "file"
        assert entry["root"] == "storage-0"
        assert entry["root_label"] == "models"
        assert "last_modified" in entry
    finally:
        server.shutdown()
        server.server_close()


def test_facade_storage_empty_when_unconfigured():
    from model_forge.facade import FacadeConfig, FacadeService

    svc = FacadeService(FacadeConfig(storage_dirs=()))
    out = svc.handle_storage()
    assert out["ok"] is True
    assert out["entries"] == []
    assert out["roots"] == []


# ---------------------------------------------------------------------------
# 4. model_forge_storage(action="list", target=...) + model_forge_status telemetry
# ---------------------------------------------------------------------------

def test_model_forge_storage_remote_target_and_fail_soft(monkeypatch, tmp_path):
    _install_fake_hermes(monkeypatch, tmp_path)
    from model_forge import tools
    from model_forge.targets import ComputeTarget

    remote = ComputeTarget(
        id="gpu-box",
        label="GPU Box",
        base_url="http://192.0.2.10:8080",
        kind="lan",
        vram_gb=48.0,
        ram_gb=128.0,
    )
    monkeypatch.setattr(tools, "get_target", lambda tid=None: remote if tid == "gpu-box" else None)

    monkeypatch.setattr(
        tools,
        "_fetch_facade_storage",
        lambda url: ({
            "ok": True,
            "roots": [{"root": "storage-0", "label": "models", "path": "/srv/models"}],
            "entries": [{
                "id": "storage-0:muse.gguf",
                "name": "muse.gguf",
                "path": "/srv/models/muse.gguf",
                "root": "storage-0",
                "root_label": "models",
                "type": "file",
                "size_bytes": 15000000000,
                "last_modified": "2026-12-20T00:00:00+00:00",
            }],
            "note": "remote facade storage",
        }, ""),
    )
    res = json.loads(tools.model_forge_storage({"action": "list", "target": "gpu-box"}))
    assert res["ok"] is True
    assert res["target"] == "gpu-box"
    assert len(res["entries"]) == 1
    assert res["entries"][0]["name"] == "muse.gguf"

    # Fail-soft when remote has no /storage route
    monkeypatch.setattr(
        tools,
        "_fetch_facade_storage",
        lambda url: (None, "facade at http://192.0.2.10:8080 does not expose GET /storage (HTTP 404)"),
    )
    res_fail = json.loads(tools.model_forge_storage({"action": "list", "target": "gpu-box"}))
    assert res_fail["ok"] is False
    assert "404" in res_fail["error"]


def test_model_forge_status_surfaces_live_facade_telemetry(monkeypatch, tmp_path):
    _install_fake_hermes(monkeypatch, tmp_path)
    from model_forge import tools
    from model_forge.engines.base import EngineStatus
    from model_forge.targets import ComputeTarget

    remote = ComputeTarget(
        id="gpu-box",
        label="GPU Box",
        base_url="http://192.0.2.10:8080",
        kind="lan",
        vram_gb=48.0,
        ram_gb=128.0,
    )
    monkeypatch.setattr(tools, "load_targets", lambda: [remote])
    monkeypatch.setattr(tools, "_settings_engines", lambda: [])
    monkeypatch.setattr(tools, "_storage_listing", lambda: {"ok": True, "entries": [], "roots": []})
    monkeypatch.setattr(
        tools,
        "_detect",
        lambda base="": [
            EngineStatus(
                id="model-forge-facade",
                display_name="Model Forge Facade",
                available=True,
                endpoint="http://192.0.2.10:8080",
                modalities=("chat",),
                models_loaded=("muse-glimmer-1.5-30b",),
            )
        ],
    )
    monkeypatch.setattr(
        tools,
        "_fetch_facade_health",
        lambda url: {
            "identity": "model-forge-facade",
            "chat_engine": "llamacpp",
            "chat_model": "muse-glimmer-1.5-30b",
            "gen_enabled": False,
            "gen_engine": None,
            "hardware": {
                "gpu_count": 2,
                "vram_total_gb": 48.0,
                "gpus": [
                    {"index": 0, "name": "GPU-A", "used_gb": 15.0, "total_gb": 24.0, "free_gb": 9.0},
                    {"index": 1, "name": "GPU-B", "used_gb": 0.5, "total_gb": 24.0, "free_gb": 23.5},
                ],
            },
        },
    )

    out = json.loads(tools.model_forge_status({}))
    t_row = out["targets"][0]
    tel = t_row["facade_telemetry"]
    assert tel["gpu_count"] == 2
    assert tel["live_vram_gb"] == 48.0
    assert tel["gen_enabled"] is False
    assert len(tel["gpus"]) == 2
    assert tel["gpus"][0]["used_gb"] == 15.0


# ---------------------------------------------------------------------------
# 5. Provider naming ("Local" -> slug "custom:local")
# ---------------------------------------------------------------------------

def test_provider_naming_local_support():
    from model_forge.registry import MODELS
    from model_forge.targets import ComputeTarget
    from model_forge.tools import activation_plan, merge_custom_provider_entry

    muse = next(m for m in MODELS if m.id == "muse-glimmer-1.5-30b")
    target = ComputeTarget(
        id="gpu-box",
        label="GPU Box",
        base_url="http://gpu-box.example.com:8080",
        kind="lan",
        vram_gb=48.0,
    )
    plan = activation_plan(muse, target, ["llamacpp"], provider_name="Local")
    assert plan["ok"] is True
    assert plan["custom_provider"]["slug"] == "custom:local"
    assert plan["custom_provider"]["entry"]["name"] == "Local"

    # Case-insensitive slug merge avoids duplicating "Local" vs "local"
    existing = [{
        "name": "Local",
        "base_url": "http://gpu-box.example.com:8080/v1",
        "api_mode": "chat_completions",
        "models": {"old-model": {}},
    }]
    rows, merged = merge_custom_provider_entry(
        plan["custom_provider"]["entry"],
        existing,
        prune_models=True,
        default_model="muse-glimmer-1.5-30b",
    )
    assert len(rows) == 1
    assert merged["name"] == "Local"
    assert "muse-glimmer-1.5-30b" in merged["models"]
    assert "old-model" not in merged["models"]

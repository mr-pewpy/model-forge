"""Integration tests for P0.1 client telemetry glue in tools.py.

Covers:
  (a) model_forge_storage(action="resources") live VRAM/RAM + residents from facade /health
  (b) model_forge_broker(action="status") live resident + budget + facade_mode from facade /health
  (c) model_forge_browse(target=...) facade engine expansion + live hardware budget
  (d) model_forge_activate (chat / image / video / facade=True) & model_forge_generate_media
      working cleanly when model-forge-facade suppresses openai-compatible.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from model_forge import tools
from model_forge.engines.base import EngineStatus
from model_forge.targets import ComputeTarget


def _sample_facade_health() -> dict:
    return {
        "identity": "model-forge-facade",
        "version": "2.1.0",
        "chat_engine": "strata",
        "chat_model": "SC117/Qwen4-35B-A3B-abliterated",
        "gen_engine": "comfyui",
        "capabilities": ["chat", "image", "video"],
        "hardware": {
            "gpu_count": 1,
            "vram_total_gb": 24.0,
            "vram_used_gb": 21.5,
            "vram_free_gb": 2.5,
            "ram_total_gb": 64.0,
            "ram_available_gb": 40.0,
            "gpus": [
                {
                    "index": 0,
                    "name": "NVIDIA GeForce RTX 3090",
                    "vram_total_gb": 24.0,
                    "vram_used_gb": 21.5,
                    "vram_free_gb": 2.5,
                }
            ],
            "source": "nvidia-smi",
        },
        "residency": {
            "active_lane": "chat",
            "resident": ["SC117/Qwen4-35B-A3B-abliterated"],
            "booked_now_gb": 20.0,
            "machine_vram_gb": 24.0,
            "comfy_args": "",
        },
        "warnings": {"reasoning_truncated_count": 0, "last_warning": None},
    }


def _remote_target() -> ComputeTarget:
    return ComputeTarget(
        id="ai-box",
        label="AI Box",
        base_url="http://10.0.0.50:8080",
        kind="remote",
        vram_gb=48.0,  # intentionally stale declared value
        ram_gb=128.0,
    )


def _facade_engine_status() -> EngineStatus:
    return EngineStatus(
        id="model-forge-facade",
        display_name="Model Forge Facade",
        available=True,
        endpoint="http://10.0.0.50:8080",
        modalities=("chat", "image", "video"),
        models_loaded=(
            "SC117/Qwen4-35B-A3B-abliterated",
            "gen/image",
            "gen/video",
        ),
        detail="model-forge-facade 2.1.0 (SC117/Qwen4-35B-A3B-abliterated)",
    )


def test_storage_resources_uses_live_facade_telemetry(monkeypatch):
    target = _remote_target()
    monkeypatch.setattr(tools, "get_target", lambda tid=None: target)
    monkeypatch.setattr(tools, "_fetch_facade_health", lambda url: _sample_facade_health())

    raw = tools.model_forge_storage({"action": "resources", "target": "ai-box"})
    data = json.loads(raw)
    assert data["ok"] is True
    assert len(data["targets"]) == 1
    row = data["targets"][0]
    assert row["telemetry_source"] == "model-forge-facade"
    mem = {m["kind"]: m for m in row["memory"]}
    assert mem["vram"]["status"] == "ok"
    assert mem["vram"]["total_gb"] == 24.0
    assert mem["vram"]["used_gb"] == 21.5
    assert mem["vram"]["booked_now_gb"] == 20.0
    assert mem["ram"]["status"] == "ok"
    assert mem["ram"]["total_gb"] == 64.0
    assert mem["ram"]["used_gb"] == 24.0
    assert len(row["residents"]) == 1
    assert row["residents"][0]["model_id"] == "SC117/Qwen4-35B-A3B-abliterated"
    assert row["residents"][0]["engine"] == "strata"
    assert row["residents"][0]["lane"] == "chat"


def test_storage_resources_fail_soft_when_facade_unreachable(monkeypatch):
    target = _remote_target()
    monkeypatch.setattr(tools, "get_target", lambda tid=None: target)
    monkeypatch.setattr(tools, "_fetch_facade_health", lambda url: None)

    raw = tools.model_forge_storage({"action": "resources", "target": "ai-box"})
    data = json.loads(raw)
    assert data["ok"] is True
    row = data["targets"][0]
    assert "telemetry_source" not in row
    mem = {m["kind"]: m for m in row["memory"]}
    assert mem["vram"]["status"] == "unavailable"


def test_broker_status_uses_live_facade_telemetry(monkeypatch):
    target = _remote_target()
    monkeypatch.setattr(tools, "get_target", lambda tid=None: target)
    monkeypatch.setattr(tools, "_fetch_facade_health", lambda url: _sample_facade_health())
    monkeypatch.setattr(tools, "_seed_local_pulls", lambda stack, t: None)
    monkeypatch.setattr(tools, "_seed_remote_pulls", lambda stack, t: None)

    raw = tools.model_forge_broker({"action": "status", "target": "ai-box"})
    data = json.loads(raw)
    assert data["ok"] is True
    assert data["facade_mode"] == "chat"
    assert data["budget"]["nominal_gb"] == 24.0
    assert data["budget"]["booked_now_gb"] == 20.0
    assert data["budget"]["headroom_gb"] == 4.0
    assert len(data["resident"]) == 1
    assert data["resident"][0]["model_id"] == "SC117/Qwen4-35B-A3B-abliterated"
    assert data["resident"][0]["engine"] == "strata"


def test_browse_expands_facade_engines_and_live_budget(monkeypatch):
    target = _remote_target()
    monkeypatch.setattr(tools, "get_target", lambda tid=None: target)
    monkeypatch.setattr(tools, "load_targets", lambda: [target])
    monkeypatch.setattr(tools, "_detect", lambda base="": [_facade_engine_status()])
    monkeypatch.setattr(tools, "_fetch_facade_health", lambda url: _sample_facade_health())

    # Image modality (comfyui is gen_engine on facade)
    img_raw = tools.model_forge_browse(
        {"modality": "image", "fresh": False, "target": "ai-box"}
    )
    img_data = json.loads(img_raw)
    # 24 GB VRAM + (64 - 8) GB RAM = 80.0 GB budget
    assert img_data["hardware_budget_gb"] == 80.0
    assert img_data["models"]
    assert any(m["fit"]["engine_available"] is True for m in img_data["models"])

    # Chat modality (strata is chat_engine on facade)
    chat_raw = tools.model_forge_browse(
        {"modality": "chat", "fresh": False, "target": "ai-box"}
    )
    chat_data = json.loads(chat_raw)
    assert any(
        m["fit"]["engine_available"] is True
        for m in chat_data["models"]
        if "strata" in m["engines"]
    )


def test_activate_works_with_model_forge_facade_for_chat_image_video(monkeypatch):
    target = _remote_target()
    monkeypatch.setattr(tools, "get_target", lambda tid=None: target)
    monkeypatch.setattr(tools, "_detect", lambda base="": [_facade_engine_status()])
    monkeypatch.setattr(
        tools,
        "_fetch_facade_models",
        lambda base_v1: ["SC117/Qwen4-35B-A3B-abliterated", "gen/image", "gen/video"],
    )
    monkeypatch.setattr(tools, "route_exists", lambda root, route: True)

    # Chat surface with facade=True
    chat_res = json.loads(
        tools.model_forge_activate(
            {
                "model_id": "SC117/Qwen4-35B-A3B-abliterated",
                "target": "ai-box",
                "facade": True,
                "apply": False,
            }
        )
    )
    assert chat_res["ok"] is True
    assert chat_res["surface"] == "chat"
    assert chat_res["model"] == "SC117/Qwen4-35B-A3B-abliterated"

    # Image surface with facade=True
    img_res = json.loads(
        tools.model_forge_activate(
            {
                "model_id": "gen/image",
                "surface": "image",
                "target": "ai-box",
                "facade": True,
                "apply": False,
            }
        )
    )
    assert img_res["ok"] is True
    assert img_res["surface"] == "image"
    assert img_res["engine"] == "model-forge-facade"
    assert img_res["base_url"] == "http://10.0.0.50:8080/v1"

    # Video surface with facade=True
    vid_res = json.loads(
        tools.model_forge_activate(
            {
                "model_id": "gen/video",
                "surface": "video",
                "target": "ai-box",
                "facade": True,
                "apply": False,
            }
        )
    )
    assert vid_res["ok"] is True
    assert vid_res["surface"] == "video"
    assert vid_res["engine"] == "model-forge-facade"
    assert vid_res["base_url"] == "http://10.0.0.50:8080/v1"


def test_generate_media_remote_facade_routes_via_http(monkeypatch):
    from model_forge import media
    target = _remote_target()
    monkeypatch.setattr(tools, "get_target", lambda tid=None: target)
    monkeypatch.setattr(tools, "_local_workflow_runner", lambda t, **k: None)
    monkeypatch.setattr(media, "route_exists", lambda root, route: True)

    # Verify media_plan for image returns ok and points at /v1/images/generations
    plan = tools.media_plan("image", target.base_url)
    assert plan["ok"] is True
    assert plan["submit"] == "http://10.0.0.50:8080/v1/images/generations"

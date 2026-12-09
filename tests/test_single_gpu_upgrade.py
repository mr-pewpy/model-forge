"""Tests for single-GPU Strata + uncensored ComfyUI upgrade:
- SystemdUnitLifecycle + runtime_lifecycle_for(kind='systemd')
- Configurable single-GPU topology & canonical chat model ID
- Bundled uncensored ComfyUI 0.44.0 workflows & catalog entries
- Remote video generation in model_forge_generate_media
- Remote-target guard in model_forge_install(action='engine_install') + Strata v0.2.29 pin
"""

from __future__ import annotations

import io
import json
import sys
import types
import urllib.request

import pytest

from model_forge import broker, facade, media_providers, registry, serve, tools
from model_forge.targets import ComputeTarget
from model_forge.workflows import WORKFLOWS, load_template_json, load_templates


class _FakeProc:
    def __init__(self, stdout: str = ""):
        self._stdout = stdout.encode("utf-8")

    def communicate(self, timeout=None):
        return self._stdout, b""

    def wait(self, timeout=None):
        return 0

    def poll(self):
        return 0


# ---------------------------------------------------------------------------
# 1. SystemdUnitLifecycle + runtime_lifecycle_for
# ---------------------------------------------------------------------------

def test_systemd_unit_lifecycle_start_probe_stop(monkeypatch):
    calls: list[list[str]] = []
    state = {"active": False}

    def runner(args):
        calls.append(list(args))
        if args[0] == "is-active":
            return _FakeProc("active\n" if state["active"] else "inactive\n")
        if args[0] == "start":
            state["active"] = True
            return _FakeProc("")
        if args[0] == "stop":
            state["active"] = False
            return _FakeProc("")
        return _FakeProc("")

    monkeypatch.setattr(broker, "_http_healthy", lambda url: state["active"])
    lc = broker.SystemdUnitLifecycle(
        "strata",
        unit="strata.service",
        health_url="http://127.0.0.1:8000/health",
        boot_budget_s=10.0,
        gpu_count=1,
        runner=runner,
        sleep=lambda s: None,
        clock=lambda: 0.0,
    )

    p0 = lc.probe()
    assert p0["ok"] is True and p0["state"] == "stopped" and p0["unit"] == "strata.service"

    loaded = lc.ensure_loaded("Qwen/Qwen4-35B-A3B")
    assert loaded["ok"] is True and loaded["state"] == "ready"
    assert loaded["gpu_count"] == 1
    assert ["start", "strata.service"] in calls
    assert lc.stops_externally_started() is False

    p1 = lc.probe()
    assert p1["ok"] is True and p1["state"] == "running"

    rel = lc.release("Qwen/Qwen4-35B-A3B")
    assert rel["ok"] is True and rel["state"] == "released"
    assert ["stop", "strata.service"] in calls

    p2 = lc.probe()
    assert p2["ok"] is True and p2["state"] == "stopped"


def test_runtime_lifecycle_for_systemd():
    entry = registry.ModelEntry(
        id="Qwen/Qwen4-35B-A3B",
        name="Strata chat lane",
        modality="chat",
        engines=("strata",),
        source="Qwen/Qwen4-35B-A3B",
        runtime={
            "kind": "systemd",
            "name": "strata.service",
            "health_url": "http://127.0.0.1:8000/health",
            "boot_budget_s": 120.0,
            "gpu_count": 1,
        },
    )
    lc = broker.runtime_lifecycle_for(entry, runner=lambda a: _FakeProc("inactive\n"))
    assert isinstance(lc, broker.SystemdUnitLifecycle)
    assert lc.engine_id == "strata"
    assert lc._unit == "strata.service"
    assert lc._gpu_count == 1


# ---------------------------------------------------------------------------
# 2. Configurable single-GPU topology & canonical chat model ID
# ---------------------------------------------------------------------------

def test_single_gpu_systemd_topology_and_canonical_id(tmp_path):
    cfg_path = tmp_path / "facade-real.json"
    cfg_path.write_text(json.dumps({
        "FACADE_HOST": "0.0.0.0",
        "FACADE_PORT": 8080,
        "LLM_BASE_URL": "http://127.0.0.1:8000/v1",
        "LLM_CANONICAL_ID": "Qwen/Qwen4-35B-A3B",
        "LLM_SERVED_ID": "qwen4-35b-a3b",
        "CHAT_SYSTEMD_UNIT": "strata.service",
        "CHAT_HEALTH_URL": "http://127.0.0.1:8000/health",
        "CHAT_ENGINE": "strata",
        "CHAT_GPU_COUNT": 1,
        "MACHINE_VRAM_GB": 24.0,
        "CHAT_BOOKED_GB": 22.0,
        "GEN_CONTAINER": "comfyui-gen",
        "GEN_HEALTH_URL": "http://127.0.0.1:18188/",
    }), encoding="utf-8")

    cfg, host, port = serve.resolve_settings(env={}, config_file=str(cfg_path))
    assert host == "0.0.0.0" and port == 8080
    assert cfg.chat_systemd_unit == "strata.service"
    assert cfg.machine_vram_gb == 24.0
    assert cfg.chat_booked_gb == 22.0
    assert cfg.chat_gpu_count == 1
    assert cfg.chat_engine == "strata"
    assert cfg.llm_canonical_id == "Qwen/Qwen4-35B-A3B"
    assert cfg.llm_served_id == "qwen4-35b-a3b"

    stack = serve.build_stack(
        cfg,
        docker_runner=lambda a: _FakeProc("false\n"),
        systemd_runner=lambda a: _FakeProc("inactive\n"),
        health=lambda u: True,
        sleep=lambda s: None,
    )
    assert isinstance(stack["adapters"]["strata"], broker.SystemdUnitLifecycle)
    assert isinstance(stack["adapters"]["comfyui"], broker.DockerContainerLifecycle)
    assert stack["ledger"].budget_gb(cfg.gen_target_id) == 24.0

    # /v1/models advertises the configured canonical chat id owned by strata
    cat = stack["service"].catalog()
    chat_rows = [m for m in cat["data"] if m["id"] == "Qwen/Qwen4-35B-A3B"]
    assert len(chat_rows) == 1
    assert chat_rows[0]["owned_by"] == "strata"

    # Empty api key must not send Authorization header
    seen_headers: dict = {}

    def fake_upstream(raw_body, headers):
        seen_headers.update(headers)
        return 200, b'{"id":"ok","choices":[]}'

    svc = facade.FacadeService(
        facade.FacadeConfig(
            llm_canonical_id="Qwen/Qwen4-35B-A3B",
            llm_served_id="qwen4-35b-a3b",
            llm_api_key="   ",
            chat_engine="strata",
        ),
        upstream=fake_upstream,
        gate=lambda m: {"ok": True},
    )
    status, _ = svc.handle_chat(json.dumps({
        "model": "Qwen/Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": "hi"}],
    }).encode())
    assert status == 200
    assert "Authorization" not in seen_headers


# ---------------------------------------------------------------------------
# 3. Bundled uncensored ComfyUI workflows & catalog entries
# ---------------------------------------------------------------------------

def test_bundled_uncensored_workflows_valid_and_registered():
    templates = load_templates()
    expected = {
        "qwen-image-2.1-uncensored": "image",
        "z-image-turbo": "image",
        "wan22-t2v": "video",
        "wan22-i2v": "video",
    }
    for wid, kind in expected.items():
        assert wid in WORKFLOWS
        cfg = templates[wid]
        assert cfg.output_kind == kind
        graph = load_template_json(cfg)
        assert isinstance(graph, dict) and graph
        for param, spec in cfg.param_map.items():
            node_id = spec["node"]
            field = spec["field"]
            assert node_id in graph, f"{wid}: missing node {node_id}"
            assert field in graph[node_id]["inputs"], f"{wid}: missing field {field} on {node_id}"
        assert f"gen/{wid}" in facade.GEN_MODELS
        assert f"gen/{wid}" in facade.MODELS_ADVERTISED

    # Ensure PE-free Qwen-Image-2.1 has NO TextGenerate node
    qwen_graph = load_template_json(templates["qwen-image-2.1-uncensored"])
    assert all(n["class_type"] != "TextGenerate" for n in qwen_graph.values())

    # Catalog & media_providers entries
    reg_ids = {m.id for m in registry.MODELS}
    for cid in ("qwen4-35b-a3b", "qwen-image-2.1-uncensored", "z-image-turbo", "wan-2.2-rapid-aio"):
        assert cid in reg_ids
    assert media_providers._CATALOG_TO_LANE["z-image-turbo"] == "z-image-turbo"
    assert media_providers._CATALOG_TO_LANE["wan-2.2-rapid-aio"] == "wan22-t2v"
    assert media_providers._CATALOG_TO_LANE["qwen-image-2.1-uncensored"] == "qwen-image-2.1-uncensored"


# ---------------------------------------------------------------------------
# 4. Remote video generation in model_forge_generate_media
# ---------------------------------------------------------------------------

def test_generate_media_remote_video_submit_and_poll(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tools, "get_target", lambda tid: ComputeTarget(
        id="ct104", label="CT104", kind="lan",
        base_url="http://192.168.1.62:8080"))

    class _FakeResp:
        def __init__(self, data: bytes):
            self._data = data

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        method = req.get_method() if hasattr(req, "get_method") else "GET"
        if method == "POST" and url.endswith("/v1/videos"):
            return _FakeResp(json.dumps({
                "id": "vid-123", "status": "queued", "model": "gen/wan22-t2v",
            }).encode())
        if method == "GET" and url.endswith("/v1/videos/vid-123"):
            return _FakeResp(json.dumps({
                "id": "vid-123", "status": "completed", "model": "gen/wan22-t2v",
            }).encode())
        if method == "GET" and url.endswith("/v1/videos/vid-123/content"):
            return _FakeResp(b"\x00\x00\x00\x18ftypmp42FAKEVIDEO")
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    sub = json.loads(tools.model_forge_generate_media({
        "modality": "video", "target": "ct104",
        "model": "gen/wan22-t2v", "prompt": "a red panda surfing",
    }))
    assert sub["ok"] is True
    assert sub["job_id"] == "vid-123"
    assert sub["status"] == "queued"
    assert "vid-123" in sub["poll_hint"]

    polled = json.loads(tools.model_forge_generate_media({
        "modality": "video", "target": "ct104", "job_id": "vid-123",
    }))
    assert polled["ok"] is True
    assert polled["status"] == "completed"
    assert polled["path"].endswith("vid-123.mp4")
    assert polled["bytes"] > 0


# ---------------------------------------------------------------------------
# 5. Remote-target guard in engine_install + Strata v0.2.29 pin
# ---------------------------------------------------------------------------

def test_engine_install_remote_target_guard(monkeypatch):
    monkeypatch.setattr(tools, "get_target", lambda tid: ComputeTarget(
        id="ct104", label="CT104", kind="lan",
        base_url="http://192.168.1.62:8080"))
    out = json.loads(tools.model_forge_install({
        "action": "engine_install", "engine": "strata", "target": "ct104",
    }))
    assert out["ok"] is True
    assert out["action"] == "run_on_target"
    assert out["executed"] is False
    assert out["executes"] is False
    assert "command" not in out
    assert "v0.2.29" in out["url"]
    assert out["sha256"] == "d67f9fb21904dad2f19909452e67b9ba7f0fc93454b9447c3a02b91fc0002e4"
    assert out["target"] == "ct104"


# ---------------------------------------------------------------------------
# 6. Phase 3 dogfooding regressions (Bugs A, B, C)
# ---------------------------------------------------------------------------

def test_comfy_submit_retries_transient_urlerror_then_succeeds():
    from model_forge.engines.comfyui import ComfyWorkflowRunner

    calls: list[str] = []
    sleeps: list[float] = []
    script = [
        ("err", urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))),
        ("err", ConnectionResetError(104, "Connection reset by peer")),
        ("ok", {"prompt_id": "p-recovered"}),
    ]

    def fake_http(method, url, body=None, *, files=None, raw=False, timeout=10.0):
        calls.append(url)
        if url.endswith("/free"):
            return {}
        if url.endswith("/prompt"):
            kind, val = script.pop(0)
            if kind == "err":
                raise val
            return val
        if "/history/" in url:
            return {"p-recovered": {"outputs": {"9": {"images": [{"filename": "ok.png"}]}}}}
        return {}

    runner = ComfyWorkflowRunner(
        "http://127.0.0.1:18188",
        http=fake_http,
        sleep=lambda s: sleeps.append(s),
        connect_retries=5,
        connect_retry_sleep_s=2.0,
    )
    res = runner.run("z-image-turbo", {"prompt": "test"}, assets_dir="/tmp", job_id="j1")
    assert res["ok"] is True
    assert sleeps[:2] == [2.0, 2.0]
    assert sum(1 for u in calls if u.endswith("/prompt")) == 3


def test_facade_catalog_replaces_default_chat_id_in_aliases():
    cfg = facade.FacadeConfig(
        llm_canonical_id="SC117/Qwen4-35B-A3B-abliterated",
        llm_served_id="SC117/Qwen4-35B-A3B-abliterated",
        chat_engine="strata",
    )
    svc = facade.FacadeService(config=cfg)
    cat = svc.catalog()
    raw = json.dumps(cat)
    assert "SC117/Qwen4-35B-A3B-abliterated" in raw
    assert "Qwen/Qwen3.8-27B-FP8" not in raw
    by_id = {m["id"]: m for m in cat["data"]}
    assert by_id["research/qwen38-uncensored"]["alias_of"] == "SC117/Qwen4-35B-A3B-abliterated"
    assert by_id["research/qwen38-uncensored"]["owned_by"] == "strata"


def test_openai_compat_returns_all_models_without_8_item_cap(monkeypatch):
    from model_forge.engines import openai_compat

    ids = [f"model-{i}" for i in range(14)]
    payload = json.dumps({"object": "list", "data": [{"id": m} for m in ids]}).encode()

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=2.0: _Resp(payload))
    monkeypatch.setattr(openai_compat, "route_exists", lambda root, path: True)
    st = openai_compat.detect("http://192.168.1.62:8080")
    assert st.available is True
    assert list(st.models_loaded) == ids
    assert "(+6 more)" in st.detail


def test_facade_openapi_json_and_route_exists():
    import threading
    from model_forge.engines.base import route_exists

    srv = facade.build_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        root = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{root}/openapi.json", timeout=2.0) as resp:
            assert resp.status == 200
            spec = json.loads(resp.read().decode("utf-8"))
        assert spec["openapi"] == "3.1.0"
        assert "/v1/images/generations" in spec["paths"]
        assert "/v1/videos" in spec["paths"]
        assert "/v1/videos/generations" in spec["paths"]
        assert route_exists(root, "/v1/images/generations") is True
        assert route_exists(root, "/v1/videos") is True
        assert route_exists(root, "/v1/videos/generations") is True
        assert route_exists(root, "/v1/nonexistent") is False
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)

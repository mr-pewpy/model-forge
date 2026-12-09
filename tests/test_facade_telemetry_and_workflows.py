"""Unit tests for P0.1 (/health telemetry + model-forge-facade detector),
P0.2 (dynamic workflow registry), P2.1 (per-workflow comfy_args overrides),
P2.2 (Strata reasoning-token max_tokens awareness), and P2.3 (ComfyUI ai-dock
environment.sh GPU-pin defense).
"""

from __future__ import annotations

import io
import json
import subprocess
import urllib.error

import pytest

from model_forge.broker import DockerContainerLifecycle
from model_forge.engines import detect_engines, facade as facade_engine
from model_forge.facade import (
    FacadeConfig,
    FacadeService,
    comfy_args_state,
    flip_comfy_args,
    probe_local_hardware,
)
from model_forge.serve import build_stack, resolve_settings, topology_entries
from model_forge.workflows import WorkflowCfg, load_template, load_workflows


class _Resp(io.BytesIO):
    def __init__(self, data: bytes, status: int = 200):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _install_urlopen(monkeypatch, routes: dict):
    def _fake(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        for suffix, resp in routes.items():
            if url.endswith(suffix):
                if isinstance(resp, Exception):
                    raise resp
                if isinstance(resp, int):
                    raise urllib.error.HTTPError(url, resp, "e", {}, None)
                return _Resp(resp)
        raise urllib.error.URLError("no route in test")

    monkeypatch.setattr("urllib.request.urlopen", _fake)


# ---------------------------------------------------------------------------
# P0.1 — /health telemetry + model-forge-facade detector
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "llm,comfy,expected_mode",
    [
        (True, False, "chat"),
        (False, True, "gen"),
        (True, True, "both"),
        (False, False, "idle"),
    ],
)
def test_health_mode_derived_accurately(llm, comfy, expected_mode):
    svc = FacadeService(
        FacadeConfig(),
        probes={"llm": lambda: llm, "comfy": lambda: comfy},
        hardware_probe=lambda: {"gpu_count": 2, "source": "stub"},
    )
    h = svc.health()
    assert h["mode"] == expected_mode
    assert h["llm"] is llm
    assert h["comfy"] is comfy
    assert h["ok"] is llm


def test_health_comfy_args_empty_and_missing(tmp_path):
    empty_file = tmp_path / "comfy_args.conf"
    empty_file.write_text("", encoding="utf-8")
    assert comfy_args_state(str(empty_file)) == ""

    svc_empty = FacadeService(
        FacadeConfig(comfy_args_file=str(empty_file)),
        probes={"llm": lambda: True, "comfy": lambda: False},
        hardware_probe=lambda: {"gpu_count": 1, "source": "stub"},
    )
    assert svc_empty.health()["comfy_args"] == ""

    missing_file = tmp_path / "does_not_exist.conf"
    svc_missing = FacadeService(
        FacadeConfig(comfy_args_file=str(missing_file)),
        probes={"llm": lambda: True, "comfy": lambda: False},
        hardware_probe=lambda: {"gpu_count": 1, "source": "stub"},
    )
    assert svc_missing.health()["comfy_args"] == "missing"


def test_health_facade_telemetry_and_hardware_cache():
    calls = []
    now = [100.0]

    def hw_probe():
        calls.append(1)
        return {
            "gpu_count": 2,
            "vram_total_gb": 48.0,
            "vram_used_gb": 10.0,
            "vram_free_gb": 38.0,
            "ram_total_gb": 128.0,
            "ram_available_gb": 96.0,
            "gpus": [{"index": 0, "name": "GPU0", "vram_total_gb": 24.0,
                      "vram_used_gb": 5.0, "vram_free_gb": 19.0}],
            "source": "nvidia-smi",
        }

    svc = FacadeService(
        FacadeConfig(),
        probes={"llm": lambda: True, "comfy": lambda: False},
        clock=lambda: now[0],
        hardware_probe=hw_probe,
    )
    h1 = svc.health()
    fac = h1["facade"]
    assert fac["identity"] == "model-forge-facade"
    assert fac["chat_engine"] == "vllm"
    assert fac["gen_engine"] == "comfyui"
    assert "chat" in fac["capabilities"]
    assert "image" in fac["capabilities"]
    assert "video" in fac["capabilities"]
    assert fac["hardware"]["source"] == "nvidia-smi"
    assert fac["residency"]["active_lane"] == "chat"
    assert fac["warnings"]["reasoning_truncated_count"] == 0
    assert len(calls) == 1

    # Within 10s cache window -> not re-probed
    now[0] = 105.0
    svc.health()
    assert len(calls) == 1

    # Past 10s cache window -> re-probed
    now[0] = 111.0
    svc.health()
    assert len(calls) == 2


def test_probe_local_hardware_nvidia_smi_and_fallback(monkeypatch):
    def _fake_run(argv, **kwargs):
        assert kwargs.get("shell") is False
        assert argv[0] == "nvidia-smi"
        return subprocess.CompletedProcess(
            argv, 0,
            stdout="0, NVIDIA RTX 3090, 24576, 1024, 23552\n1, NVIDIA RTX 3090, 24576, 2048, 22528\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)
    hw = probe_local_hardware(FacadeConfig())
    assert hw["source"] == "nvidia-smi"
    assert hw["gpu_count"] == 2
    assert hw["vram_total_gb"] == 48.0
    assert len(hw["gpus"]) == 2

    def _boom(*a, **kw):
        raise FileNotFoundError("nvidia-smi missing")

    monkeypatch.setattr(subprocess, "run", _boom)
    fb = probe_local_hardware(FacadeConfig(machine_vram_gb=32.0, chat_gpu_count=1))
    assert fb["source"] == "configured"
    assert fb["gpu_count"] == 1
    assert fb["vram_total_gb"] == 32.0
    assert fb["gpus"] == []


def test_facade_engine_detector_and_generic_suppression(monkeypatch):
    health_payload = {
        "llm": True,
        "comfy": False,
        "mode": "chat",
        "ok": True,
        "facade": {
            "identity": "model-forge-facade",
            "version": "2.1.0",
            "chat_model": "Qwen/Qwen3.8-27B-FP8",
            "capabilities": ["chat", "vision", "image", "video"],
        },
    }
    _install_urlopen(monkeypatch, {
        "/health": json.dumps(health_payload).encode(),
        "/v1/models": json.dumps({"data": [{"id": "Qwen/Qwen3.8-27B-FP8"}, {"id": "gen/h3-t2v"}]}).encode(),
    })
    info = facade_engine.fetch_facade_health("http://facade-box:8080/v1")
    assert info is not None and info["identity"] == "model-forge-facade"

    st = facade_engine.detect("http://facade-box:8080/v1")
    assert st.id == "model-forge-facade"
    assert st.available is True
    assert st.endpoint == "http://facade-box:8080"
    assert "video" in st.modalities
    assert "Qwen/Qwen3.8-27B-FP8" in st.models_loaded

    # detect_engines should suppress generic openai-compatible for same endpoint
    rows = detect_engines("http://facade-box:8080")
    assert any(r.id == "model-forge-facade" and r.available for r in rows)
    assert not any(
        r.id == "openai-compatible" and r.available and r.endpoint == "http://facade-box:8080"
        for r in rows
    )


def test_facade_engine_detector_ignores_non_facade_health(monkeypatch):
    _install_urlopen(monkeypatch, {
        "/health": json.dumps({"status": "ok"}).encode(),
    })
    assert facade_engine.fetch_facade_health("http://other:8000") is None
    st = facade_engine.detect("http://other:8000")
    assert st.available is False


# ---------------------------------------------------------------------------
# P0.2 — Dynamic / Config-Driven Workflow Registry
# ---------------------------------------------------------------------------

def test_load_workflows_add_override_disable_and_reject_traversal(tmp_path):
    tpl = tmp_path / "custom_t2i.json"
    tpl.write_text(json.dumps({"1": {"inputs": {"prompt": ""}}}), encoding="utf-8")

    manifest = tmp_path / "workflows.json"
    manifest.write_text(json.dumps({
        "moss-image": {"disabled": True},
        "custom-flux": {
            "kind": "image",
            "template_file": "custom_t2i.json",
            "prompt_node": "1",
            "prompt_key": "prompt",
            "comfy_args": "--lowvram",
            "aliases": ["flux-fast"],
            "default_width": 1024,
            "default_height": 1024,
        },
    }), encoding="utf-8")

    wfs = load_workflows(extra_dir=str(tmp_path))
    assert "moss-image" not in wfs
    assert "custom-flux" in wfs
    cf = wfs["custom-flux"]
    assert cf.output_kind == "image"
    assert cf.comfy_args == "--lowvram"
    assert cf.aliases == ("flux-fast",)
    assert cf.template_path == str(tpl.resolve())
    assert load_template(cf) == {"1": {"inputs": {"prompt": ""}}}

    # FacadeService dynamically advertises custom-flux and drops moss-image
    svc = FacadeService(FacadeConfig(workflows_dir=str(tmp_path)))
    ids = {m["id"] for m in svc.catalog()["data"]}
    assert "gen/custom-flux" in ids
    assert "flux-fast" in ids
    assert "gen/moss-image" not in ids

    # Path traversal must be rejected
    bad_manifest = tmp_path / "bad.json"
    bad_manifest.write_text(json.dumps({
        "evil": {"kind": "image", "template_file": "../../etc/passwd"}
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        load_workflows(extra_dir=str(tmp_path), manifest_path=str(bad_manifest))


# ---------------------------------------------------------------------------
# P2.1 — Per-Workflow comfy_args.conf Overrides
# ---------------------------------------------------------------------------

def test_per_workflow_comfy_args_precedence(tmp_path):
    args_file = tmp_path / "comfy_args.conf"
    args_file.write_text("", encoding="utf-8")

    class _FakeRunner:
        workflows = {
            "wf-from-cfg": WorkflowCfg("wf-from-cfg", "x.json", "image", {}, comfy_args="--lowvram"),
            "wf-default": WorkflowCfg("wf-default", "x.json", "video", {}),
        }

    cfg = FacadeConfig(
        comfy_args_file=str(args_file),
        gen_args_by_workflow={"wf-from-cfg": "--highvram"},
    )
    svc = FacadeService(cfg, runner=_FakeRunner())

    # 1. config.gen_args_by_workflow wins over WorkflowCfg.comfy_args
    r1 = svc.prepare_gen("wf-from-cfg", "image")
    assert r1["args"]["args"] == "--highvram"
    assert args_file.read_text(encoding="utf-8").strip() == "--highvram"

    # 2. WorkflowCfg.comfy_args wins over GEN_ARGS_BY_WORKLOAD when not in config override
    svc2 = FacadeService(FacadeConfig(comfy_args_file=str(args_file)), runner=_FakeRunner())
    r2 = svc2.prepare_gen("wf-from-cfg", "image")
    assert r2["args"]["args"] == "--lowvram"

    # 3. Fallback to GEN_ARGS_BY_WORKLOAD
    r3 = svc2.prepare_gen("wf-default", "video")
    assert r3["args"]["args"] == "--novram"

    # Backward-compatible 2-arg flip_comfy_args still works
    r4 = flip_comfy_args(str(args_file), "image")
    assert r4["ok"] is True and r4["args"] == ""


# ---------------------------------------------------------------------------
# P2.2 — Strata Reasoning-Token max_tokens Awareness
# ---------------------------------------------------------------------------

def test_reasoning_max_tokens_floor_and_truncation_warning():
    seen_bodies = []

    def fake_upstream(raw: bytes, headers: dict):
        seen_bodies.append(json.loads(raw))
        resp = {
            "id": "chatcmpl-1",
            "choices": [{
                "index": 0,
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "thinking hard...",
                },
            }],
        }
        return 200, json.dumps(resp).encode()

    svc = FacadeService(
        FacadeConfig(min_reasoning_max_tokens=1024),
        upstream=fake_upstream,
        probes={"llm": lambda: True, "comfy": lambda: False},
        hardware_probe=lambda: {"gpu_count": 1, "source": "stub"},
    )
    status, _body = svc.handle_chat(json.dumps({
        "model": "Qwen/Qwen3.8-27B-FP8",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 128,
    }).encode())

    assert status == 200
    assert seen_bodies[0]["max_tokens"] == 1024
    hdrs = svc.last_response_headers()
    assert hdrs.get("X-Model-Forge-Adjusted-Max-Tokens") == "1024"
    assert hdrs.get("X-Model-Forge-Warning") == "reasoning-exhausted-max-tokens"

    h = svc.health()
    assert h["facade"]["warnings"]["reasoning_truncated_count"] == 1
    assert h["facade"]["warnings"]["last_warning"] == "reasoning-exhausted-max-tokens"


# ---------------------------------------------------------------------------
# P2.3 — ComfyUI /opt/ai-dock/etc/environment.sh GPU-Pin Defense
# ---------------------------------------------------------------------------

class _FakeProc:
    def __init__(self, rc: int = 0, stdout: str = ""):
        self.returncode = rc
        self._stdout = stdout.encode()

    def communicate(self, timeout=None):
        return self._stdout, b""


def test_verify_gpu_env_guard_repairs_conflict_and_fails_soft():
    calls = []

    def runner(argv):
        calls.append(argv)
        if argv[2] == "cat":
            return _FakeProc(0, "export FOO=1\nexport CUDA_VISIBLE_DEVICES='1'\n")
        return _FakeProc(0, "")

    lc = DockerContainerLifecycle(
        "comfyui",
        container="gen-engine",
        health_url="http://127.0.0.1:18188/",
        boot_budget_s=60.0,
        runner=runner,
        expected_gpu_device="0",
    )
    res = lc.verify_gpu_env_guard()
    assert res["ok"] is True
    assert res["changed"] is True
    assert res["previous"] == "1"
    assert res["device"] == "0"
    assert res["restarted"] is True
    assert any("sed" in c for c in calls)
    assert any("supervisorctl" in c for c in calls)

    # Non-ai-dock image (cat returns 1) -> fail-soft no-op
    lc_nonaidock = DockerContainerLifecycle(
        "comfyui",
        container="gen-engine",
        health_url="http://127.0.0.1:18188/",
        boot_budget_s=60.0,
        runner=lambda argv: _FakeProc(1, ""),
        expected_gpu_device="0",
    )
    res2 = lc_nonaidock.verify_gpu_env_guard()
    assert res2["ok"] is True and res2["changed"] is False


def test_serve_resolve_settings_new_env_vars():
    cfg, _host, _port = resolve_settings(env={
        "WORKFLOWS_DIR": "/tmp/wfs",
        "GEN_ARGS_BY_WORKFLOW": json.dumps({"h3-t2v": "--novram", "moss-image": ""}),
        "MIN_REASONING_MAX_TOKENS": "2048",
        "GEN_GPU_DEVICE": "0",
    })
    assert cfg.workflows_dir == "/tmp/wfs"
    assert cfg.gen_args_by_workflow == {"h3-t2v": "--novram", "moss-image": ""}
    assert cfg.min_reasoning_max_tokens == 2048
    assert cfg.gen_gpu_device == "0"

    entries = topology_entries(cfg)
    gen_entry = next(e for e in entries if e.id == "comfyui-gen-lane")
    assert gen_entry.runtime["expected_gpu_device"] == "0"

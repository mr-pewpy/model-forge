"""Unit tests for PR #174217 review items:
- Separate per-target/per-host approval rule key for remote SSH engine installs.
- Explicit ssh_host display in model_forge_target_add approval prompt.
- Minimal sanitized env for ssh and nvidia-smi subprocesses.
- Explicit SSH execution disclosure in README.md, model-forge/README.md, and plugin.yaml.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest import mock

import pytest

from model_forge import facade, hardware, tools
from model_forge.targets import ComputeTarget


REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_remote_target(target_id: str, ssh_host: str) -> ComputeTarget:
    return ComputeTarget(
        id=target_id,
        label=f"Remote {target_id}",
        kind="lan",
        base_url="http://192.0.2.10:8080",
        ssh_host=ssh_host,
    )


def test_remote_ssh_install_rule_key_is_distinct_and_scoped(monkeypatch):
    t1 = _make_remote_target("gpu-box-1", "ops@gpu-box-1.example.com")
    t2 = _make_remote_target("gpu-box-2", "ops@gpu-box-1.example.com")
    t3 = _make_remote_target("gpu-box-1", "ops@gpu-box-2.example.com")
    targets_by_id = {t1.id: t1, t2.id: t2}

    local_verdict = tools.policy_hook(
        "model_forge_install",
        {"action": "engine_install", "engine": "ollama", "execute": True},
    )
    assert local_verdict is not None
    assert local_verdict["action"] == "approve"
    local_key = local_verdict["rule_key"]

    monkeypatch.setattr(tools, "get_target", lambda tid: targets_by_id.get(tid))
    v1 = tools.policy_hook(
        "model_forge_install",
        {
            "action": "engine_install",
            "engine": "ollama",
            "target": "gpu-box-1",
            "execute": True,
        },
    )
    v2 = tools.policy_hook(
        "model_forge_install",
        {
            "action": "engine_install",
            "engine": "ollama",
            "target": "gpu-box-2",
            "execute": True,
        },
    )
    monkeypatch.setattr(tools, "get_target", lambda tid: t3 if tid == "gpu-box-1" else None)
    v3 = tools.policy_hook(
        "model_forge_install",
        {
            "action": "engine_install",
            "engine": "ollama",
            "target": "gpu-box-1",
            "execute": True,
        },
    )

    assert v1 is not None and v2 is not None and v3 is not None
    k1, k2, k3 = v1["rule_key"], v2["rule_key"], v3["rule_key"]

    assert k1 != local_key
    assert "gpu-box-1" in k1
    assert "ops@gpu-box-1.example.com" in k1
    assert k1 != k2  # target ID changed
    assert k1 != k3  # ssh_host changed
    assert k2 != k3


def test_target_add_approval_prompt_shows_ssh_host_when_set():
    with_ssh = tools.policy_hook(
        "model_forge_target_add",
        {
            "id": "gpu-box",
            "label": "GPU Box",
            "base_url": "http://192.0.2.10:8080",
            "ssh_host": "ops@gpu-box.example.com",
        },
    )
    assert with_ssh is not None
    assert with_ssh["action"] == "approve"
    assert "ssh_host: ops@gpu-box.example.com" in with_ssh["message"]

    without_ssh = tools.policy_hook(
        "model_forge_target_add",
        {
            "id": "gpu-box",
            "label": "GPU Box",
            "base_url": "http://192.0.2.10:8080",
        },
    )
    assert without_ssh is not None
    assert "ssh_host:" not in without_ssh["message"]


def test_run_remote_ssh_uses_minimal_sanitized_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_do_not_leak")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/ssh-agent-test.sock")
    monkeypatch.setenv("SSH_AGENT_PID", "4242")
    monkeypatch.setenv("LC_ALL", "C.UTF-8")

    captured: dict = {}

    class _FakeProc:
        returncode = 0
        pid = 99999

        def communicate(self, timeout=None):
            return b"ok\n", None

    def _fake_popen(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    res = tools._run_remote_ssh(["ssh", "ops@gpu-box.example.com", "true"], 10.0)
    assert res["returncode"] == 0
    env = captured["kwargs"].get("env")
    assert isinstance(env, dict)
    assert "OPENAI_API_KEY" not in env
    assert "HF_TOKEN" not in env
    assert env.get("SSH_AUTH_SOCK") == "/tmp/ssh-agent-test.sock"
    assert env.get("SSH_AGENT_PID") == "4242"
    assert env.get("LC_ALL") == "C.UTF-8"
    assert "PATH" in env


def test_facade_nvidia_smi_uses_minimal_sanitized_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    captured: dict = {}

    def _fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return mock.Mock(returncode=0, stdout="0, Test GPU, 24576, 1024, 23552\n")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    hw = facade.probe_local_hardware()
    assert hw["source"] == "nvidia-smi"
    env = captured["kwargs"].get("env")
    assert isinstance(env, dict)
    assert "OPENAI_API_KEY" not in env
    assert "ANTHROPIC_API_KEY" not in env
    assert "PATH" in env
    assert env.get("CUDA_VISIBLE_DEVICES") == "0"


def test_hardware_minimal_env_strips_secrets_and_keeps_gpu_vars(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    env = hardware._minimal_env()
    assert "OPENAI_API_KEY" not in env
    assert "PATH" in env
    assert env.get("CUDA_VISIBLE_DEVICES") == "0,1"


@pytest.mark.parametrize(
    "rel_path",
    [
        "README.md",
        "model-forge/README.md",
        "model-forge/plugin.yaml",
    ],
)
def test_docs_and_manifest_disclose_ssh_installs(rel_path):
    text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    low = text.lower()
    assert "ssh" in low
    assert "ssh_host" in low

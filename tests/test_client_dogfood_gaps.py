"""Unit tests for P1.1, P1.2, P1.3, P2.4, and Dogfooding Finding #10."""

from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path

import pytest


def _stub_storage(monkeypatch, tmp_path: Path):
    pkg = types.ModuleType("plugins")
    storage_mod = types.ModuleType("plugins.plugin_storage")
    storage_mod.plugin_data_dir = lambda name: tmp_path / name
    pkg.plugin_storage = storage_mod
    monkeypatch.setitem(sys.modules, "plugins", pkg)
    monkeypatch.setitem(sys.modules, "plugins.plugin_storage", storage_mod)


# ---------------------------------------------------------------------------
# P1.1 — model_forge_activate(facade=True) stale-entry pruning
# ---------------------------------------------------------------------------

def test_p1_1_facade_prunes_stale_models_default_and_extra_body():
    from model_forge import tools

    existing_providers = [
        {
            "name": "gpu-box",
            "base_url": "http://gpu-box.example.com:8080/v1",
            "api_mode": "chat_completions",
            "api_key": "keep-this-token",
            "model": "Qwen/Qwen3.8-27B-FP8",
            "models": {
                "Qwen/Qwen3.8-27B-FP8": {},
                "retired/old-model": {},
            },
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": False},
                "keep_flag": True,
            },
        }
    ]
    plan = {
        "ok": True,
        "action": "persist_model_selection",
        "model": "strata/new-moe-model",
        "base_url": "http://gpu-box.example.com:8080/v1",
        "custom_provider": {
            "slug": "custom:gpu-box",
            "entry": tools.custom_provider_entry(
                "strata/new-moe-model",
                name="gpu-box",
                base_url="http://gpu-box.example.com:8080/v1",
            ),
            "applied": False,
        },
    }

    out = tools._facade_plan_surfaces(
        plan,
        providers=existing_providers,
        loader=lambda url: ["strata/new-moe-model", "strata/vision-model"],
    )
    cp = out["custom_provider"]
    assert cp["prune_models"] is True
    assert cp["pruned_models"] == ["Qwen/Qwen3.8-27B-FP8", "retired/old-model"]
    assert cp["pruned_extra_body"] is True
    merged = cp["merged"]
    assert set(merged["models"]) == {"strata/new-moe-model", "strata/vision-model"}
    assert merged["model"] == "strata/new-moe-model"
    assert merged["api_key"] == "keep-this-token"
    assert "chat_template_kwargs" not in merged.get("extra_body", {})
    assert merged["extra_body"] == {"keep_flag": True}


def test_p1_1_facade_fail_soft_is_non_destructive():
    from model_forge import tools

    existing_providers = [
        {
            "name": "gpu-box",
            "base_url": "http://gpu-box.example.com:8080/v1",
            "api_mode": "chat_completions",
            "api_key": "keep-this-token",
            "model": "Qwen/Qwen3.8-27B-FP8",
            "models": {"Qwen/Qwen3.8-27B-FP8": {}},
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
    ]
    plan = {
        "ok": True,
        "action": "persist_model_selection",
        "model": "strata/new-moe-model",
        "base_url": "http://gpu-box.example.com:8080/v1",
        "custom_provider": {
            "slug": "custom:gpu-box",
            "entry": tools.custom_provider_entry(
                "strata/new-moe-model",
                name="gpu-box",
                base_url="http://gpu-box.example.com:8080/v1",
            ),
            "applied": False,
        },
    }

    def _boom(_url):
        raise OSError("connection refused")

    out = tools._facade_plan_surfaces(plan, providers=existing_providers, loader=_boom)
    cp = out["custom_provider"]
    assert cp["prune_models"] is False
    assert "pruned_models" not in cp
    assert "models not refreshed" in cp.get("models_note", "")
    # Existing models and extra_body remain intact when discovery failed
    assert "Qwen/Qwen3.8-27B-FP8" in cp["merged"]["models"]
    assert "strata/new-moe-model" in cp["merged"]["models"]
    assert "chat_template_kwargs" in cp["merged"]["extra_body"]


# ---------------------------------------------------------------------------
# P1.2 — Live HF fresh browse timestamps/hints & owner/repo install bridge
# ---------------------------------------------------------------------------

def test_p1_2_discovery_timestamps_and_heuristic_hints():
    from model_forge import discovery

    rows = [
        discovery._row({
            "id": "org/DeepSeek-V4-MoE-GGUF",
            "createdAt": "2026-12-01T12:00:00Z",
            "downloads": 5000,
            "pipeline_tag": "text-generation",
        }),
        discovery._row({
            "id": "org/Llama-3-8B-GGUF",
            "last_modified": "2026-11-20T08:30:00Z",
            "downloads": 3000,
            "pipeline_tag": "text-generation",
        }),
        discovery._row({
            "id": "org/Flux-2-Dev",
            "lastModified": "2026-12-05T00:00:00Z",
            "downloads": 9000,
            "pipeline_tag": "text-to-image",
        }),
        discovery._row({
            "id": "org/Qwen3-32B-FP8",
            "lastModified": "2026-12-04T00:00:00Z",
            "downloads": 8000,
            "pipeline_tag": "text-generation",
        }),
    ]
    assert rows[0]["last_modified"] == "2026-12-01"
    assert rows[0]["engine_hint"] == "strata"
    assert rows[1]["last_modified"] == "2026-11-20"
    assert rows[1]["engine_hint"] == "llamacpp"
    assert rows[2]["last_modified"] == "2026-12-05"
    assert rows[2]["engine_hint"] == "comfyui"
    assert rows[3]["last_modified"] == "2026-12-04"
    assert rows[3]["engine_hint"] == "vllm"
    for r in rows:
        assert r["installable"] is True
        assert r["fit_provenance"] == "heuristic"
        assert f'model_forge_install(model_id="{r["id"]}"' in r["install_hint"]


def test_p1_2_hf_repo_validation_and_install_bridge(tmp_path, monkeypatch):
    _stub_storage(monkeypatch, tmp_path)
    from model_forge import pull, targets, tools

    assert pull.is_hf_repo_id("org/model-v1.0")
    assert not pull.is_hf_repo_id("../evil")
    assert not pull.is_hf_repo_id("no-slash")
    assert not pull.is_hf_repo_id("a/b/c")
    assert not pull.is_hf_repo_id("org/repo;rm -rf /")

    # Invalid repo id fails closed without network
    res_bad = json.loads(tools.model_forge_install({"model_id": "bad;id"}))
    assert res_bad["ok"] is False
    assert res_bad["vet_action"] == "invalid_repo_id"

    # Valid MoE GGUF HF repo resolves to Strata on local target
    fake_hf = {
        "pipeline_tag": "text-generation",
        "siblings": [
            {"rfilename": "deepseek-moe-q4_k_m.gguf", "size": 45 * 10**9},
        ],
    }
    monkeypatch.setattr(tools, "_fetch_hf_json", lambda url: fake_hf)
    monkeypatch.setattr(tools, "_detect", lambda base="": [])

    res_local = json.loads(
        tools.model_forge_install({"model_id": "org/DeepSeek-MoE-GGUF"})
    )
    assert res_local["ok"] is True
    assert res_local["engine"] == "strata"
    assert "strata" in res_local["command"]
    assert "--model-path" in res_local["command"]

    # Remote target returns structured run_on_target + remote_handoff
    targets.add_target(
        targets.ComputeTarget(
            id="gpu-box",
            label="GPU Box",
            base_url="http://gpu-box.example.com:8080",
            kind="lan",
            ssh_host="ops@gpu-box.example.com",
        ),
        base_dir=tmp_path / "model-forge",
    )
    res_remote = json.loads(
        tools.model_forge_install({
            "model_id": "org/DeepSeek-MoE-GGUF",
            "target": "gpu-box",
        })
    )
    assert res_remote["ok"] is True
    assert res_remote["action"] == "run_on_target"
    handoff = res_remote["remote_handoff"]
    assert handoff["target_id"] == "gpu-box"
    assert handoff["ssh_host"] == "ops@gpu-box.example.com"
    assert "hf download" in handoff["shell_command"]
    assert "mark_installed" in handoff["mark_installed_call"]


# ---------------------------------------------------------------------------
# P1.3 — Remote target ssh_host validation & engine_install orchestration
# ---------------------------------------------------------------------------

def test_p1_3_ssh_host_validation_and_schema():
    from model_forge import schemas, targets

    assert "ssh_host" in schemas.TARGET_ADD["parameters"]["properties"]
    assert targets.validate_ssh_host("") == ""
    assert targets.validate_ssh_host("gpu-box") == ""
    assert targets.validate_ssh_host("ops@gpu-box.example.com") == ""
    assert targets.validate_ssh_host("-oProxyCommand=id") != ""
    assert targets.validate_ssh_host("host; rm -rf /") != ""
    assert targets.validate_ssh_host("host name") != ""
    assert targets.validate_ssh_host("$(whoami)") != ""


def test_p1_3_remote_engine_install_handoff_and_ssh_execution(tmp_path, monkeypatch):
    _stub_storage(monkeypatch, tmp_path)
    from model_forge import pull, targets, tools

    # Target without ssh_host -> fail-closed
    targets.add_target(
        targets.ComputeTarget(
            id="no-ssh-box",
            label="No SSH Box",
            base_url="http://no-ssh.example.com:8080",
            kind="lan",
        ),
        base_dir=tmp_path / "model-forge",
    )
    assert tools.policy_hook(
        "model_forge_install",
        {"action": "engine_install", "engine": "ollama", "target": "no-ssh-box", "execute": True},
    ) is None
    res_no_ssh = json.loads(tools.model_forge_install({
        "action": "engine_install",
        "engine": "ollama",
        "target": "no-ssh-box",
        "execute": True,
    }))
    assert res_no_ssh["ok"] is True
    assert res_no_ssh["action"] == "run_on_target"
    assert res_no_ssh["executes"] is False
    assert res_no_ssh["remote_handoff"]["target_id"] == "no-ssh-box"
    assert res_no_ssh["remote_handoff"]["verify_sha256"]
    assert "sha256sum" in res_no_ssh["remote_handoff"]["verify_command"]

    # Target with ssh_host -> policy_hook escalates, execute=True runs via shell=False
    targets.add_target(
        targets.ComputeTarget(
            id="ssh-box",
            label="SSH Box",
            base_url="http://ssh-box.example.com:8080",
            kind="lan",
            ssh_host="ops@ssh-box.example.com",
        ),
        base_dir=tmp_path / "model-forge",
    )
    gate = tools.policy_hook(
        "model_forge_install",
        {"action": "engine_install", "engine": "ollama", "target": "ssh-box", "execute": True},
    )
    assert gate is not None
    assert gate["action"] == "approve"
    assert gate["rule_key"] == "model-forge:engine_install_ssh:ssh-box:ops@ssh-box.example.com"
    assert "ssh -o BatchMode=yes" in gate["message"]
    assert "ops@ssh-box.example.com" in gate["message"]

    captured = {}

    def _fake_ssh(argv, timeout_s):
        captured["argv"] = argv
        captured["timeout_s"] = timeout_s
        return {"returncode": 0, "output_tail": "installed ok"}

    monkeypatch.setattr(tools, "_run_remote_ssh", _fake_ssh)
    res_run = json.loads(tools.model_forge_install({
        "action": "engine_install",
        "engine": "ollama",
        "target": "ssh-box",
        "execute": True,
    }))
    assert res_run["ok"] is True
    assert res_run["action"] == "remote_engine_install_started"
    assert res_run["executed"] is True
    job_id = res_run["job_id"]
    for _ in range(50):
        st = pull.job_status(job_id)
        if st.get("state") in ("done", "error", "timeout"):
            break
        time.sleep(0.02)
    assert st["state"] == "done"
    assert captured["argv"][:6] == [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
        "ops@ssh-box.example.com",
    ]


# ---------------------------------------------------------------------------
# P2.4 — In-session plugin version skew visibility
# ---------------------------------------------------------------------------

def test_p2_4_plugin_version_info_and_status(tmp_path, monkeypatch):
    _stub_storage(monkeypatch, tmp_path)
    import model_forge
    from model_forge import tools

    info = model_forge.plugin_version_info()
    assert info["version"] == model_forge.__version__
    assert len(info["loaded_hash"]) == 12
    assert info["loaded_hash"] == info["disk_hash"]
    assert info["stale_in_memory"] is False

    # Simulate on-disk drift in a separate package directory
    fake_pkg = tmp_path / "fake_pkg"
    fake_pkg.mkdir()
    (fake_pkg / "a.py").write_text("x = 1\n", encoding="utf-8")
    drifted = model_forge.plugin_version_info(pkg_dir=fake_pkg)
    assert drifted["stale_in_memory"] is True
    assert drifted["disk_hash"] != drifted["loaded_hash"]
    assert "restart" in drifted["hint"].lower()

    # model_forge_status surfaces plugin_version
    monkeypatch.setattr(tools, "_detect", lambda base="": [])
    status = json.loads(tools.model_forge_status())
    assert "plugin_version" in status
    assert status["plugin_version"]["loaded_hash"] == model_forge._LOADED_FINGERPRINT


# ---------------------------------------------------------------------------
# Dogfooding Finding #10 — Settings-declared target edit/remove
# ---------------------------------------------------------------------------

def test_finding_10_edit_and_remove_settings_declared_target(tmp_path, monkeypatch):
    from model_forge import targets

    cfg_store = {
        "plugins": {
            "entries": {
                "model-forge": {
                    "settings": {
                        "targets_json": [
                            {
                                "id": "cfg-box",
                                "label": "Config Box",
                                "base_url": "http://cfg-box.example.com:8080",
                                "kind": "lan",
                                "vram_gb": 24,
                                "ram_gb": 64,
                            }
                        ]
                    }
                }
            }
        }
    }
    monkeypatch.setattr(targets, "settings_target_ids", lambda: frozenset({"cfg-box"}))

    saved_snapshots = []

    def _load():
        return cfg_store

    def _save(cfg):
        saved_snapshots.append(json.loads(json.dumps(cfg)))

    updated, err = targets.update_target(
        "cfg-box",
        {"label": "Updated Box", "ssh_host": "ops@cfg-box.example.com"},
        base_dir=tmp_path,
        config_loader=_load,
        config_saver=_save,
    )
    assert err == ""
    assert updated is not None
    assert updated.label == "Updated Box"
    assert updated.ssh_host == "ops@cfg-box.example.com"
    assert len(saved_snapshots) == 1
    assert saved_snapshots[0]["plugins"]["entries"]["model-forge"]["settings"]["targets_json"][0]["label"] == "Updated Box"

    ok, err = targets.remove_target(
        "cfg-box",
        base_dir=tmp_path,
        config_loader=_load,
        config_saver=_save,
    )
    assert ok is True
    assert err == ""
    assert cfg_store["plugins"]["entries"]["model-forge"]["settings"]["targets_json"] == []

    # Fail-closed when config writer raises
    def _fail_load():
        raise RuntimeError("config locked")

    updated2, err2 = targets.update_target(
        "cfg-box",
        {"label": "Nope"},
        base_dir=tmp_path,
        config_loader=_fail_load,
        config_saver=_save,
    )
    assert updated2 is None
    assert "Desktop settings" in err2

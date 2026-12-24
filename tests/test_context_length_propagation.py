"""Unit tests for v2.1.2 context_length & input_modalities propagation.

Covers:
- FacadeService.catalog() forwarding max_model_len / context_length +
  input_modalities from live chat backend probe onto canonical and alias rows.
- FacadeService.catalog() retaining last observed metadata while backend is
  temporarily evicted, and falling back to CHAT_CONTEXT_LENGTH when unset.
- FacadeService.health() reporting facade.chat_context_length.
- serve.resolve_settings() parsing CHAT_CONTEXT_LENGTH.
- _facade_plan_surfaces(), merge_custom_provider_entry(), and
  sync_legacy_providers() writing context_length & supports_vision into
  custom_providers and legacy providers.*, upgrading existing {} entries,
  preserving user-set keys, and failing soft to {} when unknown.
- model-forge-providers/__init__.py merge_custom_provider_entry parity.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from model_forge import facade, serve, tools


def _load_providers_module():
    path = Path(__file__).resolve().parent.parent / "model-forge" / "providers" / "__init__.py"
    spec = importlib.util.spec_from_file_location("mf_providers_ctx_test", path)
    mod = importlib.util.module_from_spec(spec)
    # Stub Hermes core providers module if not installed in test venv
    import sys
    import types
    saved_providers = sys.modules.get("providers")
    saved_base = sys.modules.get("providers.base")
    if saved_providers is None:
        p_mod = types.ModuleType("providers")
        p_mod.register_provider = lambda profile: profile
        b_mod = types.ModuleType("providers.base")

        class _FakeProviderProfile:
            def __init__(self, *args, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)

        b_mod.ProviderProfile = _FakeProviderProfile
        sys.modules["providers"] = p_mod
        sys.modules["providers.base"] = b_mod
    try:
        spec.loader.exec_module(mod)
        return mod
    finally:
        if saved_providers is None:
            sys.modules.pop("providers", None)
            sys.modules.pop("providers.base", None)


def test_facade_catalog_forwards_live_max_model_len_and_modalities():
    cfg = facade.FacadeConfig(
        llm_served_id="qwen4-35b-a3b",
        llm_canonical_id="qwen4-35b-a3b",
        chat_engine="strata",
        advertise_legacy_aliases=True,
    )
    svc = facade.FacadeService(
        config=cfg,
        aliases={"chat-default": "qwen4-35b-a3b"},
        llm_meta_probe=lambda: {
            "object": "list",
            "data": [
                {
                    "id": "qwen4-35b-a3b",
                    "max_model_len": 1048576,
                    "input_modalities": ["text", "image"],
                }
            ],
        },
        hardware_probe=lambda: {},
    )
    cat = svc.catalog()
    by_id = {row["id"]: row for row in cat["data"]}

    chat_row = by_id["qwen4-35b-a3b"]
    assert chat_row["max_model_len"] == 1048576
    assert chat_row["context_length"] == 1048576
    assert chat_row["input_modalities"] == ["text", "image"]

    alias_row = by_id["chat-default"]
    assert alias_row["max_model_len"] == 1048576
    assert alias_row["context_length"] == 1048576
    assert alias_row["input_modalities"] == ["text", "image"]

    health = svc.health()
    assert health["facade"]["chat_context_length"] == 1048576


def test_facade_catalog_retains_last_meta_when_backend_evicted():
    now = [100.0]
    backend_up = [True]

    def _probe():
        if not backend_up[0]:
            raise ConnectionRefusedError("backend evicted for ComfyUI")
        return {
            "object": "list",
            "data": [
                {
                    "id": "qwen4-35b-a3b",
                    "max_model_len": 262144,
                    "input_modalities": ["text", "image"],
                }
            ],
        }

    cfg = facade.FacadeConfig(
        llm_served_id="qwen4-35b-a3b",
        llm_canonical_id="qwen4-35b-a3b",
        chat_engine="strata",
        advertise_legacy_aliases=False,
    )
    svc = facade.FacadeService(
        config=cfg,
        clock=lambda: now[0],
        llm_meta_probe=_probe,
        hardware_probe=lambda: {},
    )

    first = svc.catalog()["data"][0]
    assert first["max_model_len"] == 262144
    assert first["context_length"] == 262144
    assert first["input_modalities"] == ["text", "image"]

    # Evict backend and advance past the 30s TTL
    backend_up[0] = False
    now[0] += 60.0

    second = svc.catalog()["data"][0]
    assert second["max_model_len"] == 262144
    assert second["context_length"] == 262144
    assert second["input_modalities"] == ["text", "image"]


def test_facade_catalog_falls_back_to_chat_context_length_config():
    cfg, _, _ = serve.resolve_settings(env={"CHAT_CONTEXT_LENGTH": "131072"})
    assert cfg.chat_context_length == 131072

    def _down():
        raise ConnectionRefusedError("offline")

    svc = facade.FacadeService(
        config=cfg,
        llm_meta_probe=_down,
        hardware_probe=lambda: {},
    )
    chat_row = svc.catalog()["data"][0]
    assert chat_row["max_model_len"] == 131072
    assert chat_row["context_length"] == 131072
    assert "input_modalities" not in chat_row

    assert svc.health()["facade"]["chat_context_length"] == 131072


def test_facade_catalog_fail_soft_when_backend_omits_meta():
    cfg = facade.FacadeConfig(
        llm_served_id="qwen4-35b-a3b",
        llm_canonical_id="qwen4-35b-a3b",
        chat_context_length=0,
        advertise_legacy_aliases=False,
    )
    svc = facade.FacadeService(
        config=cfg,
        llm_meta_probe=lambda: {"object": "list", "data": [{"id": "qwen4-35b-a3b"}]},
        hardware_probe=lambda: {},
    )
    chat_row = svc.catalog()["data"][0]
    assert "max_model_len" not in chat_row
    assert "context_length" not in chat_row
    assert "input_modalities" not in chat_row
    assert svc.health()["facade"]["chat_context_length"] is None


def test_facade_plan_surfaces_and_legacy_sync_propagate_context_and_vision():
    existing_providers = [
        {
            "name": "Local Facade",
            "base_url": "http://127.0.0.1:8080/v1",
            "api_mode": "chat_completions",
            "models": {
                "qwen4-35b-a3b": {"user_note": "keep-me"},
                "retired-model": {},
            },
        }
    ]
    plan = {
        "ok": True,
        "model": "qwen4-35b-a3b",
        "base_url": "http://127.0.0.1:8080/v1",
        "custom_provider": {
            "slug": "custom:local-facade",
            "entry": {
                "name": "Local Facade",
                "base_url": "http://127.0.0.1:8080/v1",
                "api_mode": "chat_completions",
                "models": {"qwen4-35b-a3b": {}},
            },
        },
    }

    def _loader(_base_v1):
        return [
            {
                "id": "qwen4-35b-a3b",
                "modality": "chat",
                "max_model_len": 1048576,
                "context_length": 1048576,
                "input_modalities": ["text", "image"],
            },
            {
                "id": "gen/qwen-image-2.1",
                "modality": "image",
                "output_kind": "image",
            },
        ]

    out = tools._facade_plan_surfaces(
        plan, providers=existing_providers, loader=_loader
    )
    entry_models = out["custom_provider"]["entry"]["models"]
    assert entry_models == {
        "qwen4-35b-a3b": {"context_length": 1048576, "supports_vision": True}
    }

    merged_models = out["custom_provider"]["merged"]["models"]
    assert merged_models == {
        "qwen4-35b-a3b": {
            "user_note": "keep-me",
            "context_length": 1048576,
            "supports_vision": True,
        }
    }

    # Verify sync_legacy_providers propagates the exact same metadata
    legacy_cfg = {
        "providers": {
            "local-facade": {
                "base_url": "http://127.0.0.1:8080/v1",
                "default_model": "retired-model",
                "models": {"retired-model": {}},
            }
        }
    }
    synced = tools.sync_legacy_providers(
        legacy_cfg,
        base_url="http://127.0.0.1:8080/v1",
        live_models=entry_models,
        default_model="qwen4-35b-a3b",
    )
    assert synced == ["local-facade"]
    assert legacy_cfg["providers"]["local-facade"]["models"] == {
        "qwen4-35b-a3b": {"context_length": 1048576, "supports_vision": True}
    }


def test_facade_plan_surfaces_fail_soft_when_no_metadata():
    plan = {
        "ok": True,
        "model": "qwen4-35b-a3b",
        "base_url": "http://127.0.0.1:8080/v1",
        "custom_provider": {
            "slug": "custom:local-facade",
            "entry": {
                "name": "Local Facade",
                "base_url": "http://127.0.0.1:8080/v1",
                "api_mode": "chat_completions",
                "models": {"qwen4-35b-a3b": {}},
            },
        },
    }
    out = tools._facade_plan_surfaces(
        plan,
        providers=[],
        loader=lambda _u: [{"id": "qwen4-35b-a3b", "modality": "chat"}],
    )
    assert out["custom_provider"]["entry"]["models"] == {"qwen4-35b-a3b": {}}


def test_merge_custom_provider_entry_upgrades_empty_dict_in_both_packages():
    providers = [
        {
            "name": "Local Facade",
            "base_url": "http://127.0.0.1:8080/v1",
            "api_mode": "chat_completions",
            "models": {"qwen4-35b-a3b": {}},
        }
    ]
    entry = {
        "name": "Local Facade",
        "base_url": "http://127.0.0.1:8080/v1",
        "api_mode": "chat_completions",
        "models": {
            "qwen4-35b-a3b": {"context_length": 524288, "supports_vision": True}
        },
    }
    _, merged_tools = tools.merge_custom_provider_entry(entry, providers)
    assert merged_tools["models"]["qwen4-35b-a3b"] == {
        "context_length": 524288,
        "supports_vision": True,
    }

    prov_mod = _load_providers_module()
    _, merged_prov = prov_mod.merge_custom_provider_entry(entry, providers)
    assert merged_prov["models"]["qwen4-35b-a3b"] == {
        "context_length": 524288,
        "supports_vision": True,
    }

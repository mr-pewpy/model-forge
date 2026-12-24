"""hermes_sdk.testing.TestHost contract tests for model-forge v3.0.0."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from hermes_sdk import Plugin
from hermes_sdk.testing import (
    FakePolicy,
    FakeSecrets,
    FakeServices,
    FakeSettings,
    TestHost,
)

_REPO = Path(__file__).resolve().parent.parent
_PLUGIN_DIR = _REPO / "model-forge"
_PLUGIN_INIT = _PLUGIN_DIR / "__init__.py"
_PROVIDERS_INIT = _PLUGIN_DIR / "providers" / "__init__.py"


def _load_core_plugin():
    name = "mf_sdk_testhost_core"
    spec = importlib.util.spec_from_file_location(
        name,
        str(_PLUGIN_INIT),
        submodule_search_locations=[str(_PLUGIN_DIR)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_providers_plugin():
    name = "mf_sdk_testhost_providers"
    spec = importlib.util.spec_from_file_location(
        name,
        str(_PROVIDERS_INIT),
        submodule_search_locations=[str(_PLUGIN_DIR / "providers")],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_testhost_setup_cleanup_and_declarations():
    mod = _load_core_plugin()
    assert isinstance(mod.plugin, Plugin)
    decl = mod.plugin.declarations()
    assert decl["provides_tools"] == [
        "model_forge_activate",
        "model_forge_broker",
        "model_forge_browse",
        "model_forge_generate_media",
        "model_forge_install",
        "model_forge_status",
        "model_forge_storage",
        "model_forge_target_add",
    ]
    assert decl["provides_hooks"] == ["pre_tool_call"]
    assert decl["provides_middleware"] == []

    runtime = mod.model_forge.sdk_runtime
    assert runtime.get_services() is None

    fake = FakeServices(
        settings=FakeSettings({"image_base_url": "http://127.0.0.1:8188"}),
        secrets=FakeSecrets({"HF_TOKEN": "hf_test_token"}),
        policy=FakePolicy(blocked_hosts={"blocked.example.com"}),
    )
    with TestHost(mod.plugin, services=fake, plugin_id="model-forge") as host:
        assert runtime.get_services() is not None
        assert runtime.get_secret("HF_TOKEN") == "hf_test_token"
        assert runtime.get_setting("image_base_url") == "http://127.0.0.1:8188"
        assert runtime.check_url_safe("https://blocked.example.com/a.png") is False
        assert runtime.check_url_safe("https://example.com/a.png") is True
        # Slash command runs cleanly inside TestHost
        help_text = host.run_command("model-forge", "help")
        assert isinstance(help_text, str) and "/model-forge" in help_text

    # Cleanup unbinds services
    assert runtime.get_services() is None


def test_testhost_all_eight_tools_callable():
    mod = _load_core_plugin()
    with TestHost(mod.plugin, services=FakeServices(), plugin_id="model-forge") as host:
        status_out = json.loads(host.call_tool("model_forge_status", {}))
        assert "targets" in status_out

        browse_out = json.loads(
            host.call_tool("model_forge_browse", {"modality": "chat", "fresh": False})
        )
        assert "models" in browse_out

        storage_out = json.loads(
            host.call_tool("model_forge_storage", {"action": "list"})
        )
        assert "entries" in storage_out

        broker_out = json.loads(
            host.call_tool("model_forge_broker", {"action": "status"})
        )
        assert "target" in broker_out

        activate_out = json.loads(
            host.call_tool("model_forge_activate", {"model_id": "nonexistent-model"})
        )
        assert isinstance(activate_out, dict)

        install_out = json.loads(
            host.call_tool("model_forge_install", {"action": "engine_install", "engine": "llamacpp"})
        )
        assert isinstance(install_out, dict)

        target_out = json.loads(
            host.call_tool(
                "model_forge_target_add",
                {"action": "preview", "id": "test-box", "base_url": "http://127.0.0.1:1"},
            )
        )
        assert isinstance(target_out, dict)

        media_out = json.loads(
            host.call_tool("model_forge_generate_media", {"modality": "image"})
        )
        assert isinstance(media_out, dict)


def test_testhost_pre_tool_call_approval_hook():
    mod = _load_core_plugin()
    with TestHost(mod.plugin, services=FakeServices(), plugin_id="model-forge") as host:
        # Mutating target add -> RequestApproval lowered to {"action": "approve", ...}
        res_add = host.fire_hook(
            "pre_tool_call",
            {
                "tool_name": "model_forge_target_add",
                "args": {"id": "gpu-box", "base_url": "http://192.0.2.10:8080"},
            },
        )
        assert len(res_add) == 1
        assert res_add[0]["action"] == "approve"
        assert res_add[0]["rule_key"] == "model-forge:target_add"

        # Storage delete -> RequestApproval
        res_del = host.fire_hook(
            "pre_tool_call",
            {
                "tool_name": "model_forge_storage",
                "args": {"action": "delete", "entry": "/nonexistent/weights.gguf"},
            },
        )
        assert len(res_del) == 1
        assert res_del[0]["action"] == "approve"
        assert res_del[0]["rule_key"] == "model-forge:storage_delete"

        # Read-only status -> None (no approval needed)
        res_ro = host.fire_hook(
            "pre_tool_call",
            {"tool_name": "model_forge_status", "args": {}},
        )
        assert res_ro == [None]


def test_testhost_media_and_model_providers():
    core = _load_core_plugin()
    assert len(core.plugin.provider_factories) == 2
    with FakeServices() as fake:
        built = [f(fake.to_services()) for f in core.plugin.provider_factories]
        assert [p.name for p in built] == ["model-forge", "model-forge"]

    prov = _load_providers_plugin()
    assert isinstance(prov.plugin, Plugin)
    assert prov.plugin.tools == ()
    assert prov.plugin.subscriptions == ()
    assert prov.plugin.initializer is None
    assert len(prov.plugin.model_factories) == 3
    names = sorted(f(None).name for f in prov.plugin.model_factories)
    assert names == ["maya", "model-forge", "strata"]

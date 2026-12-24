"""Unit tests for v2.1.1 Fixes #1, #2, and #3:

- Fix #1: ComfyUI workflow weight-presence filtering + explicit modality tags
  + advertise_legacy_aliases toggle in mf-facade.
- Fix #2: Live picker_catalog(force_refresh) + chat-only filtering + /v1 root
  normalization in model-forge-providers.
- Fix #3: Chat-only filtering + legacy providers: sync in model_forge_activate.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import types
from pathlib import Path

from model_forge import facade, serve, tools
from model_forge.workflows import WorkflowCfg, workflow_weights_present


# ---------------------------------------------------------------------------
# Fix #1 — weight-presence filtering + modality tags + legacy alias toggle
# ---------------------------------------------------------------------------

def test_workflow_weights_present_checks_loaders_symlinks_and_builtins(tmp_path: Path):
    tpl = tmp_path / "wf.json"
    tpl.write_text(json.dumps({
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "model.safetensors"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "clip.safetensors"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "pixel_space"}},
        "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "turbo.safetensors"}},
    }), encoding="utf-8")
    wf = WorkflowCfg(workflow_id="demo", template=str(tpl), output_kind="image", param_map={})

    models_dir = tmp_path / "models"
    (models_dir / "diffusion_models").mkdir(parents=True)
    (models_dir / "text_encoders").mkdir(parents=True)
    (models_dir / "loras").mkdir(parents=True)

    # All missing initially
    ok, missing = workflow_weights_present(wf, models_dir)
    assert ok is False
    assert missing == ["model.safetensors", "clip.safetensors", "turbo.safetensors"]

    # Create 0-byte file -> still treated as missing
    (models_dir / "diffusion_models" / "model.safetensors").write_bytes(b"")
    ok, missing = workflow_weights_present(wf, models_dir)
    assert ok is False
    assert "model.safetensors" in missing

    # Populate real files + symlink
    (models_dir / "diffusion_models" / "model.safetensors").write_bytes(b"weights")
    real_clip = tmp_path / "real_clip.safetensors"
    real_clip.write_bytes(b"clipdata")
    (models_dir / "text_encoders" / "clip.safetensors").symlink_to(real_clip)
    (models_dir / "loras" / "turbo.safetensors").write_bytes(b"lora")

    ok, missing = workflow_weights_present(wf, models_dir)
    assert ok is True
    assert missing == []


def test_facade_catalog_modality_weight_filter_and_alias_toggle(tmp_path: Path):
    models_dir = tmp_path / "comfy_models"
    (models_dir / "diffusion_models").mkdir(parents=True)
    (models_dir / "text_encoders").mkdir(parents=True)
    (models_dir / "vae").mkdir(parents=True)
    (models_dir / "loras").mkdir(parents=True)
    (models_dir / "checkpoints").mkdir(parents=True)

    # Create weights ONLY for z-image-turbo (read from bundled template)
    tpl_z = Path(facade.__file__).resolve().parent / "workflows" / "z_image_turbo_t2i.json"
    raw = json.loads(tpl_z.read_text(encoding="utf-8"))
    for node in raw.values():
        cls = node.get("class_type")
        inp = node.get("inputs") or {}
        if cls in ("UNETLoader", "DiffusionModelLoader") and inp.get("unet_name"):
            (models_dir / "diffusion_models" / inp["unet_name"]).write_bytes(b"x")
        elif cls == "CLIPLoader" and inp.get("clip_name"):
            (models_dir / "text_encoders" / inp["clip_name"]).write_bytes(b"x")
        elif cls == "VAELoader" and inp.get("vae_name") and inp["vae_name"] != "pixel_space":
            (models_dir / "vae" / inp["vae_name"]).write_bytes(b"x")

    cfg = facade.FacadeConfig(
        llm_canonical_id="org/chat-model",
        chat_engine="strata",
        comfy_models_dir=str(models_dir),
        advertise_legacy_aliases=False,
    )
    svc = facade.FacadeService(cfg)
    cat = svc.catalog()["data"]
    ids = [r["id"] for r in cat]
    assert ids == ["org/chat-model", "gen/z-image-turbo"]
    by_id = {r["id"]: r for r in cat}
    assert by_id["org/chat-model"]["modality"] == "chat"
    assert by_id["gen/z-image-turbo"]["modality"] == "image"

    health = svc.health()["facade"]
    assert health["available_workflows"] == ["z-image-turbo"]
    assert "h3-t2v" in health["unavailable_workflows"]
    assert len(health["unavailable_workflows"]["h3-t2v"]) >= 1

    # With advertise_legacy_aliases=True, aliases for omitted workflows are STILL omitted
    cfg2 = facade.FacadeConfig(
        llm_canonical_id="org/chat-model",
        chat_engine="strata",
        comfy_models_dir=str(models_dir),
        advertise_legacy_aliases=True,
    )
    svc2 = facade.FacadeService(cfg2)
    cat2 = svc2.catalog()["data"]
    ids2 = {r["id"] for r in cat2}
    assert "gen/z-image-turbo" in ids2
    assert "gen/h3-t2v" not in ids2
    # Every advertised row has explicit modality
    for row in cat2:
        assert row.get("modality") in ("chat", "image", "video")


def test_serve_resolve_settings_supports_new_fields(tmp_path: Path):
    cfg_file = tmp_path / "facade.json"
    cfg_file.write_text(json.dumps({
        "COMFY_MODELS_DIR": str(tmp_path),
        "ADVERTISE_LEGACY_ALIASES": False,
    }), encoding="utf-8")
    cfg, _, _ = serve.resolve_settings(env={}, config_file=str(cfg_file))
    assert cfg.comfy_models_dir == str(tmp_path)
    assert cfg.advertise_legacy_aliases is False

    cfg_env, _, _ = serve.resolve_settings(env={
        "COMFY_MODELS_DIR": str(tmp_path),
        "ADVERTISE_LEGACY_ALIASES": "false",
    })
    assert cfg_env.comfy_models_dir == str(tmp_path)
    assert cfg_env.advertise_legacy_aliases is False


# ---------------------------------------------------------------------------
# Fix #2 — model-forge-providers live picker_catalog + chat-only + /v1 strip
# ---------------------------------------------------------------------------

def _load_providers_module(monkeypatch):
    registered = []
    providers_pkg = types.ModuleType("providers")
    base_mod = types.ModuleType("providers.base")

    class FakeProviderProfile:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    base_mod.ProviderProfile = FakeProviderProfile
    providers_pkg.base = base_mod
    providers_pkg.register_provider = lambda p: registered.append(p)
    monkeypatch.setitem(sys.modules, "providers", providers_pkg)
    monkeypatch.setitem(sys.modules, "providers.base", base_mod)

    pkg_path = Path(__file__).resolve().parent.parent / "model-forge" / "providers" / "__init__.py"
    spec = importlib.util.spec_from_file_location("mf_providers_v211_test", pkg_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    for factory in mod.plugin.model_factories:
        registered.append(factory(None))
    return mod, registered


def test_providers_probe_strips_v1_and_filters_non_chat(monkeypatch):
    mod, registered = _load_providers_module(monkeypatch)
    seen_urls: list[str] = []

    payload = {
        "object": "list",
        "data": [
            {"id": "org/live-chat-35b", "modality": "chat"},
            {"id": "gen/z-image-turbo", "modality": "image", "output_kind": "image"},
            {"id": "gen/wan22-t2v", "modality": "video", "output_kind": "video"},
            {"id": "ocr/deepseek-ocr-2", "modality": "ocr"},
        ],
    }

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def fake_urlopen(url, timeout=8.0):
        seen_urls.append(url)
        return FakeResp(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
    ids = mod._probe_served_models("http://gpu-box.example.com:8080/v1")
    assert seen_urls == ["http://gpu-box.example.com:8080/v1/models"]
    assert ids == ["org/live-chat-35b"]

    # picker_catalog returns ONLY live chat models (no CURATED_IDS, no gen/*)
    mf_profile = next(p for p in registered if p.name == "model-forge")
    assert mf_profile.relay_aware_catalog is True
    monkeypatch.setenv("MODEL_FORGE_BASE_URL", "http://gpu-box.example.com:8080/v1")
    monkeypatch.setattr(mod, "_load_config", lambda: {})
    assert mf_profile.picker_catalog(force_refresh=True) == ["org/live-chat-35b"]

    # strata profile also supports live picker_catalog
    strata_profile = next(p for p in registered if p.name == "strata")
    assert strata_profile.relay_aware_catalog is True
    assert strata_profile.picker_catalog(force_refresh=True) == ["org/live-chat-35b"]


# ---------------------------------------------------------------------------
# Fix #3 — chat-only filtering + legacy providers: sync in model_forge_activate
# ---------------------------------------------------------------------------

def test_activate_filters_non_chat_and_syncs_legacy_providers():
    assert tools._is_chat_model_id("org/chat-35b") is True
    assert tools._is_chat_model_id("gen/z-image-turbo") is False
    assert tools._is_chat_model_id("ocr/deepseek-ocr-2") is False
    assert tools._is_chat_model_id("custom-img", {"modality": "image"}) is False
    assert tools._is_chat_model_id("custom-vid", {"output_kind": "video"}) is False

    plan = {
        "ok": True,
        "action": "persist_model_selection",
        "model": "org/chat-35b",
        "base_url": "http://gpu-box.example.com:8080/v1",
        "custom_provider": {
            "slug": "custom:gpu-box",
            "entry": tools.custom_provider_entry(
                "org/chat-35b",
                name="gpu-box",
                base_url="http://gpu-box.example.com:8080/v1",
            ),
            "applied": False,
        },
    }
    out = tools._facade_plan_surfaces(
        plan,
        providers=[],
        loader=lambda _u: [
            "org/chat-35b",
            "gen/z-image-turbo",
            "gen/wan22-t2v",
            "ocr/deepseek-ocr-2",
        ],
    )
    assert list(out["custom_provider"]["entry"]["models"].keys()) == ["org/chat-35b"]

    # Legacy providers: sync
    cfg = {
        "providers": {
            "vllm": {
                "base_url": "http://gpu-box.example.com:8080/v1/",
                "default_model": "Qwen/Qwen3.8-27B-FP8",
                "models": {
                    "Qwen/Qwen3.8-27B-FP8": {},
                    "gen/h3-t2v": {},
                },
                "extra_body": {
                    "chat_template_kwargs": {"enable_thinking": False},
                    "keep": 1,
                },
            },
            "unrelated": {
                "base_url": "http://other.example.com:9000/v1",
                "default_model": "other/model",
                "models": {"other/model": {}},
            },
        }
    }
    synced = tools.sync_legacy_providers(
        cfg,
        base_url="http://gpu-box.example.com:8080/v1",
        live_models={"org/chat-35b": {}},
        default_model="org/chat-35b",
    )
    assert synced == ["vllm"]
    assert cfg["providers"]["vllm"]["default_model"] == "org/chat-35b"
    assert cfg["providers"]["vllm"]["models"] == {"org/chat-35b": {}}
    assert cfg["providers"]["vllm"]["extra_body"] == {"keep": 1}
    assert cfg["providers"]["unrelated"]["default_model"] == "other/model"

"""Provider tests: unified image_gen and video_gen providers in model-forge.

Tests ``_register_media_providers(ctx)`` from ``model-forge/__init__.py``
against minimal fakes of ``agent.image_gen_provider``,
``agent.video_gen_provider``, ``agent.secret_scope``, and
``hermes_cli.config``. Network is never touched.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
try:
    from _repo import repo_root as _repo_root
    _REPO = _repo_root()
except Exception:  # noqa: BLE001 — keep the literal path as the fallback
    pass
_PLUGIN_DIR = _REPO / "model-forge"
_PLUGIN_INIT = _PLUGIN_DIR / "__init__.py"

_DEFAULT_ASPECT = "landscape"
_VALID_ASPECTS = {"landscape", "portrait", "square"}


def _error_response(*, error, error_type="provider_error", provider="",
                    model="", prompt="", aspect_ratio=_DEFAULT_ASPECT):
    return {"success": False, "image": None, "error": error,
            "error_type": error_type, "model": model, "prompt": prompt,
            "aspect_ratio": aspect_ratio, "provider": provider}


def _success_response(*, image, model, prompt, aspect_ratio, provider,
                      modality="text", extra=None):
    payload = {"success": True, "image": image, "model": model,
               "prompt": prompt, "aspect_ratio": aspect_ratio,
               "modality": modality, "provider": provider}
    for k, v in (extra or {}).items():
        payload.setdefault(k, v)
    return payload


def _success_video(*, video="", model="", prompt="", provider="",
                   modality="text", aspect_ratio=_DEFAULT_ASPECT, duration=0):
    return {"success": True, "video": video, "model": model,
            "prompt": prompt, "provider": provider, "modality": modality,
            "aspect_ratio": aspect_ratio, "duration": duration}


def _resolve_aspect(value):
    v = value.strip().lower() if isinstance(value, str) else ""
    return v if v in _VALID_ASPECTS else _DEFAULT_ASPECT


def _install_agent_fakes(monkeypatch):
    secret = types.ModuleType("agent.secret_scope")
    secret.get_secret_str = lambda name, default="": ""

    img = types.ModuleType("agent.image_gen_provider")
    img.DEFAULT_ASPECT_RATIO = _DEFAULT_ASPECT
    img.resolve_aspect_ratio = _resolve_aspect
    img.error_response = _error_response
    img.success_response = _success_response
    img.save_b64_image = lambda b64_data, extension="png", **kw: f"/tmp/saved.{extension}"

    class _ImageProvider:
        pass

    img.ImageGenProvider = _ImageProvider

    vid = types.ModuleType("agent.video_gen_provider")
    vid.DEFAULT_ASPECT_RATIO = _DEFAULT_ASPECT
    vid.error_response = _error_response
    vid.success_response = _success_video
    vid.save_bytes_video = lambda raw, extension="mp4", **kw: f"/tmp/saved.{extension}"

    class _VideoProvider:
        pass

    vid.VideoGenProvider = _VideoProvider

    agent_pkg = types.ModuleType("agent")
    agent_pkg.image_gen_provider = img
    agent_pkg.video_gen_provider = vid
    agent_pkg.secret_scope = secret

    monkeypatch.setitem(sys.modules, "agent", agent_pkg)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", secret)
    monkeypatch.setitem(sys.modules, "agent.image_gen_provider", img)
    monkeypatch.setitem(sys.modules, "agent.video_gen_provider", vid)

    cfg_mod = types.ModuleType("hermes_cli.config")
    cfg_mod.load_config_readonly = lambda: {}
    monkeypatch.setitem(sys.modules, "hermes_cli.config", cfg_mod)


@pytest.fixture
def media_providers(monkeypatch):
    _install_agent_fakes(monkeypatch)
    spec = importlib.util.spec_from_file_location(
        "mf_unified_providers_test",
        str(_PLUGIN_INIT),
        submodule_search_locations=[str(_PLUGIN_DIR)],
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "mf_unified_providers_test", mod)
    spec.loader.exec_module(mod)

    captured: dict[str, object] = {}

    class _Ctx:
        def register_image_gen_provider(self, p):
            captured["image"] = p

        def register_video_gen_provider(self, p):
            captured["video"] = p

    mod._register_builtin_media_providers(_Ctx())
    mp_mod = sys.modules["mf_unified_providers_test.model_forge.media_providers"]
    return captured["image"], captured["video"], mp_mod


def test_unified_provider_identities(media_providers):
    img_p, vid_p, _ = media_providers
    assert img_p.name == "model-forge"
    assert img_p.display_name == "Model Forge (local)"
    assert img_p.is_available() is True
    assert vid_p.name == "model-forge"
    assert vid_p.display_name == "Model Forge (local)"
    assert vid_p.is_available() is True


def test_image_generate_requires_prompt(media_providers):
    img_p, _, _ = media_providers
    out = img_p.generate("")
    assert out["success"] is False
    assert out["error_type"] == "invalid_argument"


def test_image_generate_no_endpoint(media_providers):
    img_p, _, _ = media_providers
    out = img_p.generate("a robot")
    assert out["success"] is False
    assert out["error_type"] == "missing_credentials"


def test_image_generate_openai_success_url(media_providers, monkeypatch):
    img_p, _, mp = media_providers
    monkeypatch.setitem(sys.modules, "hermes_cli.config", types.SimpleNamespace(
        load_config_readonly=lambda: {
            "plugins": {"entries": {"model-forge": {"settings": {
                "image_base_url": "http://x:1/v1",
                "image_default_model": "img-1",
            }}}}
        }
    ))
    monkeypatch.setattr(mp, "detect_media_protocol", lambda base, kind="image": "openai")
    monkeypatch.setattr(mp, "openai_generate_image_stdlib", lambda base, text, **kw: {
        "url": "http://x:1/v1/img.png", "model": kw.get("model") or "img-1",
    })
    out = img_p.generate("a robot")
    assert out["success"] is True
    assert out["image"] == "http://x:1/v1/img.png"
    assert out["model"] == "img-1"
    assert out["modality"] == "text"


def test_image_generate_comfyui_success(media_providers, monkeypatch):
    img_p, _, mp = media_providers
    monkeypatch.setitem(sys.modules, "hermes_cli.config", types.SimpleNamespace(
        load_config_readonly=lambda: {
            "plugins": {"entries": {"model-forge": {"settings": {
                "image_base_url": "http://127.0.0.1:8188",
                "image_default_model": "qwen-image-2.1",
            }}}}
        }
    ))
    monkeypatch.setattr(mp, "detect_media_protocol", lambda base, kind="image": "comfyui")
    monkeypatch.setattr(mp, "run_comfyui_media", lambda *a, **kw: {
        "ok": True, "bytes": b"\x89PNG", "ext": "png", "model": "qwen-image-2.1",
    })
    out = img_p.generate("a cat")
    assert out["success"] is True
    assert out["image"] == "/tmp/saved.png"
    assert out["model"] == "qwen-image-2.1"


def test_video_generate_no_endpoint(media_providers):
    _, vid_p, _ = media_providers
    out = vid_p.generate("a robot")
    assert out["success"] is False
    assert out["error_type"] == "missing_credentials"


def test_video_generate_openai_success(media_providers, monkeypatch):
    _, vid_p, mp = media_providers
    monkeypatch.setitem(sys.modules, "hermes_cli.config", types.SimpleNamespace(
        load_config_readonly=lambda: {
            "plugins": {"entries": {"model-forge": {"settings": {
                "video_base_url": "http://x:1/v1",
                "video_default_model": "vid-1",
            }}}}
        }
    ))
    monkeypatch.setattr(mp, "detect_media_protocol", lambda base, kind="video": "openai")
    monkeypatch.setattr(mp, "openai_generate_video_stdlib", lambda base, text, **kw: {
        "bytes": b"\x00\x00\x00\x18ftypmp42", "ext": "mp4", "model": "vid-1",
    })
    out = vid_p.generate("a clip")
    assert out["success"] is True
    assert out["video"] == "/tmp/saved.mp4"
    assert out["model"] == "vid-1"

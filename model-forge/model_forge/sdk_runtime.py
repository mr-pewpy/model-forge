"""Self-contained runtime bridge for hermes_sdk Services.

Holds the active ``hermes_sdk.Services`` bound by ``@plugin.setup`` and
provides clean fallbacks for standalone / offline execution (CLI tools,
facade server, unit tests) with zero imports from Hermes internal modules.
"""

from __future__ import annotations

import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_LOCK = threading.RLock()
_SERVICES: Any = None

_METADATA_HOSTS = frozenset({
    "169.254.169.254",
    "metadata.google.internal",
    "metadata.goog",
    "100.100.100.200",
    "fd00:ec2::254",
})

_SENSITIVE_PATH_PARTS = frozenset({
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
})

_SENSITIVE_FILENAMES = frozenset({
    ".env",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "shadow",
    "credentials",
})


def bind_services(services: Any) -> None:
    """Bind the active ``hermes_sdk.Services`` instance during plugin setup."""
    global _SERVICES
    with _LOCK:
        _SERVICES = services


def unbind_services() -> None:
    """Release the bound ``hermes_sdk.Services`` instance during cleanup."""
    global _SERVICES
    with _LOCK:
        _SERVICES = None


def get_services() -> Any:
    """Return the currently bound ``hermes_sdk.Services`` or ``None``."""
    with _LOCK:
        return _SERVICES


def get_profile_home() -> Path:
    """Return the active Hermes profile home directory."""
    svc = get_services()
    if svc is not None:
        try:
            return Path(svc.profile_home)
        except Exception:  # noqa: BLE001
            pass
    env_home = os.environ.get("HERMES_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".hermes"


def get_data_dir(plugin_name: str = "model-forge") -> Path:
    """Return the plugin's profile-local data directory (created if missing)."""
    svc = get_services()
    if svc is not None and plugin_name == "model-forge":
        try:
            data_dir = Path(svc.data_dir)
            if not data_dir.exists():
                try:
                    legacy = Path(svc.legacy_data_dir)
                    if legacy.exists() and any(legacy.iterdir()):
                        return legacy
                except Exception:  # noqa: BLE001
                    pass
                data_dir.mkdir(parents=True, exist_ok=True)
            return data_dir
        except Exception:  # noqa: BLE001
            pass
    path = get_profile_home() / "plugin-data" / plugin_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_secret(name: str, default: str = "") -> str:
    """Read a declared secret via ``Services.secrets`` or environment fallback."""
    svc = get_services()
    if svc is not None:
        try:
            val = svc.secrets.get(name)
            if val is not None:
                return str(val)
            return default
        except ValueError:
            pass
        except Exception:  # noqa: BLE001
            pass
    return os.environ.get(name, default)


def get_setting(key: str, default: Any = None) -> Any:
    """Read a plugin setting via ``Services.settings`` or config.yaml fallback."""
    svc = get_services()
    if svc is not None:
        try:
            val = svc.settings.get(key, default)
            if val is not None:
                return val
        except Exception:  # noqa: BLE001
            pass
    cfg = load_config_readonly()
    entries = (cfg.get("plugins") or {}).get("entries") or {}
    settings = (entries.get("model-forge") or {}).get("settings") or {}
    if isinstance(settings, dict) and key in settings:
        return settings[key]
    return default


def check_url_safe(url: str) -> bool:
    """Return True if *url* is safe to fetch, False if blocked by policy."""
    svc = get_services()
    if svc is not None:
        try:
            return svc.policy.check_fetch(url) is None
        except Exception:  # noqa: BLE001
            pass
    try:
        parsed = urlsplit(str(url or "").strip())
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host or host in _METADATA_HOSTS:
        return False
    return True


def raise_if_read_blocked(path: str | Path) -> None:
    """Raise ``PermissionError`` if reading *path* is refused by host policy."""
    svc = get_services()
    if svc is not None:
        try:
            reason = svc.policy.check_read(path)
        except Exception:  # noqa: BLE001
            reason = None
        if reason:
            raise PermissionError(reason)
        return
    p = Path(path).expanduser()
    if p.name in _SENSITIVE_FILENAMES or any(
        part in _SENSITIVE_PATH_PARTS for part in p.parts
    ):
        raise PermissionError(f"Read denied for sensitive path: {p}")


def _config_path() -> Path:
    return get_profile_home() / "config.yaml"


def load_config_readonly() -> dict[str, Any]:
    """Read ``config.yaml`` from the active profile without modifying it."""
    path = _config_path()
    if not path.is_file():
        return {}
    try:
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def load_config() -> dict[str, Any]:
    """Read ``config.yaml`` from the active profile for modification."""
    return load_config_readonly()


def save_config(cfg: dict[str, Any]) -> None:
    """Atomically write *cfg* to the active profile's ``config.yaml``."""
    import yaml
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".config-", suffix=".yaml.tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def persist_model_selection(
    model_id: str,
    provider: str,
    base_url: str = "",
    *,
    api_mode: str = "",
) -> dict[str, Any]:
    """Persist ``model.*`` selection to ``config.yaml`` and return the saved block."""
    cfg = load_config()
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    model_cfg["default"] = str(model_id)
    model_cfg["provider"] = str(provider)
    if base_url:
        model_cfg["base_url"] = str(base_url)
    elif "base_url" in model_cfg and provider not in ("custom",):
        model_cfg.pop("base_url", None)
    if api_mode:
        model_cfg["api_mode"] = str(api_mode)
    cfg["model"] = model_cfg
    save_config(cfg)
    return dict(model_cfg)


def save_video_bytes(
    data: bytes,
    extension: str = "mp4",
    *,
    media_dir: Path | None = None,
) -> Path:
    """Save raw video bytes to the profile's videos media directory."""
    ext = str(extension or "mp4").lstrip(".") or "mp4"
    target_dir: Path | None = media_dir
    if target_dir is None:
        svc = get_services()
        if svc is not None:
            try:
                target_dir = Path(svc.media_dir("videos"))
            except Exception:  # noqa: BLE001
                target_dir = None
    if target_dir is None:
        target_dir = get_profile_home() / "media" / "videos"
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"model_forge_{uuid.uuid4().hex[:12]}.{ext}"
    out_path.write_bytes(data)
    return out_path

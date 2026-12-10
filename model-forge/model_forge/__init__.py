"""Model Forge core package."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

__version__ = "2.1.1"

_PKG_DIR = Path(__file__).resolve().parent


def compute_disk_fingerprint(pkg_dir: Path | None = None) -> str:
    """Compute a 12-hex-char SHA-256 fingerprint across all sorted ``.py``
    files under the ``model_forge`` package directory."""
    root = Path(pkg_dir) if pkg_dir is not None else _PKG_DIR
    digest = hashlib.sha256()
    if root.is_dir():
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            try:
                rel = path.relative_to(root).as_posix()
                digest.update(rel.encode("utf-8"))
                digest.update(b"\x00")
                digest.update(path.read_bytes())
                digest.update(b"\x00")
            except OSError:
                continue
    return digest.hexdigest()[:12]


_LOADED_FINGERPRINT = compute_disk_fingerprint()
_LOADED_AT = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def plugin_version_info(pkg_dir: Path | None = None) -> dict:
    """Report in-memory vs on-disk plugin code fingerprint so callers can
    detect stale in-session plugin code after an upgrade or local edit."""
    disk_hash = compute_disk_fingerprint(pkg_dir)
    stale = _LOADED_FINGERPRINT != disk_hash
    hint = (
        "model_forge source files on disk changed since this process imported "
        "the plugin — restart Hermes / reload the plugin to pick up the new code"
        if stale
        else "in-memory plugin code matches disk"
    )
    return {
        "version": __version__,
        "loaded_hash": _LOADED_FINGERPRINT,
        "disk_hash": disk_hash,
        "loaded_at": _LOADED_AT,
        "stale_in_memory": stale,
        "hint": hint,
    }

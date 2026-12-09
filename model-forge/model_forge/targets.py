"""Compute targets: WHERE inference runs.

A target is a machine with GPUs — this machine, a remote server, or a
rented cloud box. Engines are probed over each target's HTTP API; only the
local machine gets CLI/`nvidia-smi` treatment. Hardware numbers for remote
targets are user-declared (we cannot probe a remote GPU's VRAM honestly over
an engine API), and fit verdicts use them as the budget.

Budget provenance (W1.3): every memory budget carries a source label —
``detected`` (sampled on this machine), ``suggested`` (an engine endpoint
reported it read-only and the user confirmed it), or ``declared`` (the user
typed it). Nothing writes a budget without the user confirming it.

Targets persist in the plugin data dir (survives plugin updates; no secrets
here — endpoint URLs only).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

LOCAL_ID = "local"
_FILE = "targets.json"
_SSH_HOST_RE = re.compile(r"^[A-Za-z0-9._@-]+$")

# Budget provenance labels (W1.3). "" means unknown/older row — reported as
# "declared" when a budget exists and "unset" when it does not.
SOURCE_DETECTED = "detected"
SOURCE_SUGGESTED = "suggested"
SOURCE_DECLARED = "declared"
_SOURCE_LABELS = {
    SOURCE_DETECTED: "detected on this machine",
    SOURCE_SUGGESTED: "suggested by an engine endpoint, confirmed by the user",
    SOURCE_DECLARED: "declared by the user",
}


def budget_label(source: str, gb: float) -> str:
    """Honest provenance label for one budget value (never a bare number)."""
    if not gb:
        return "unset (no budget declared — fit verdicts stay unpriced)"
    return _SOURCE_LABELS.get((source or "").strip(), "declared by the user")


@dataclass(frozen=True)
class ComputeTarget:
    id: str
    label: str
    base_url: str               # engine root, e.g. http://gpu-box.example.com:8080
    kind: str = "local"         # local | lan | cloud (advisory label)
    vram_gb: float = 0.0        # budget for fit verdicts (see vram_source)
    ram_gb: float = 0.0
    note: str = ""
    vram_source: str = ""       # detected | suggested | declared | ""
    ram_source: str = ""
    ssh_host: str = ""          # optional SSH alias / user@host for approved remote ops


_FIELDS = frozenset(ComputeTarget.__dataclass_fields__)


def default_local() -> ComputeTarget:
    return ComputeTarget(
        id=LOCAL_ID, label="This machine", base_url="http://127.0.0.1:8080",
        kind="local", note="Engines probed on 8080/8081/8000/8001; "
                           "hardware detected live.",
        vram_source=SOURCE_DETECTED, ram_source=SOURCE_DETECTED,
    )


def _store_path(base_dir: Path | None) -> Path:
    if base_dir is not None:
        return Path(base_dir) / _FILE
    from plugins.plugin_storage import plugin_data_dir
    return plugin_data_dir("model-forge") / _FILE


def load_targets(base_dir: Path | None = None) -> list[ComputeTarget]:
    """Always contains the local target first; never raises. Desktop settings
    (config_schema targets_json) merge in — they win on id conflicts, so the
    Desktop JSON editor and the target_add tool share one list. Unknown JSON
    keys are dropped, not fatal: a row written by a different version must
    never wipe the whole list."""
    try:
        raw = json.loads(_store_path(base_dir).read_text(encoding="utf-8"))
        targets = [ComputeTarget(**{k: v for k, v in t.items()
                                    if k in _FIELDS})
                   for t in raw if isinstance(t, dict) and t.get("id")]
    except (OSError, ValueError, TypeError):
        targets = []
    for t in _settings_targets():
        targets = [x for x in targets if x.id != t.id]
        targets.append(t)
    if not any(t.id == LOCAL_ID for t in targets):
        targets.insert(0, default_local())
    return targets


def _settings_targets() -> list[ComputeTarget]:
    """Targets declared in Desktop settings (config_schema targets_json)."""
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly() or {}
        entries = (cfg.get("plugins") or {}).get("entries") or {}
        settings = (entries.get("model-forge") or {}).get("settings") or {}
        rows = settings.get("targets_json") or []
        out = []
        for t in rows:
            if isinstance(t, dict) and t.get("id") and t.get("base_url"):
                out.append(ComputeTarget(
                    id=str(t["id"]), label=str(t.get("label") or t["id"]),
                    base_url=str(t["base_url"]),
                    kind=str(t.get("kind") or "lan"),
                    vram_gb=float(t.get("vram_gb") or 0.0),
                    ram_gb=float(t.get("ram_gb") or 0.0),
                    note=str(t.get("note") or ""),
                    vram_source=str(t.get("vram_source") or SOURCE_DECLARED),
                    ram_source=str(t.get("ram_source") or SOURCE_DECLARED),
                    ssh_host=str(t.get("ssh_host") or "")))
        return out
    except Exception:
        return []


def settings_target_ids() -> frozenset[str]:
    """Ids currently declared in Desktop settings (targets_json). Editing or
    removing these from the tool store would be invisible — settings win on id
    conflicts — so the lifecycle verbs refuse them with that reason."""
    return frozenset(t.id for t in _settings_targets())


def save_targets(targets: list[ComputeTarget], base_dir: Path | None = None) -> None:
    path = _store_path(base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([asdict(t) for t in targets], indent=1), encoding="utf-8")


def add_target(t: ComputeTarget, base_dir: Path | None = None) -> list[ComputeTarget]:
    """Add or replace by id; the local target is never removable."""
    targets = [x for x in load_targets(base_dir) if x.id != t.id or x.id == LOCAL_ID]
    if t.id != LOCAL_ID:
        targets = [x for x in load_targets(base_dir) if x.id != t.id]
    targets.append(t)
    save_targets(targets, base_dir)
    return load_targets(base_dir)


def get_target(target_id: str | None, base_dir: Path | None = None) -> ComputeTarget | None:
    wanted = target_id or LOCAL_ID
    for t in load_targets(base_dir):
        if t.id == wanted:
            return t
    return None


def validate_ssh_host(ssh_host: str) -> str:
    """Strictly validate an optional SSH host alias / user@host.
    Empty string is valid. Rejects leading '-' (SSH option injection) and any
    whitespace or shell metacharacters."""
    s = str(ssh_host or "").strip()
    if not s:
        return ""
    if s.startswith("-"):
        return f"ssh_host must not start with '-': {s!r}"
    if not _SSH_HOST_RE.fullmatch(s):
        return (f"ssh_host contains disallowed characters (only "
                f"[A-Za-z0-9._@-]+ permitted): {s!r}")
    return ""


def validate_target_fields(*, base_url: str = "", kind: str = "",
                           vram_gb=None, ram_gb=None,
                           ssh_host: str = "") -> str:
    """Honest field validation shared by add/edit — returns an error string
    ('' when valid). Nothing is written on an invalid field."""
    if base_url and not (base_url.startswith("http://")
                         or base_url.startswith("https://")):
        return ("base_url must be http(s), e.g. "
                "http://gpu-box.example.com:8080")
    if kind and kind not in ("local", "lan", "cloud"):
        return f"kind must be one of ['local', 'lan', 'cloud'], got {kind!r}"
    ssh_err = validate_ssh_host(ssh_host)
    if ssh_err:
        return ssh_err
    for name, value in (("vram_gb", vram_gb), ("ram_gb", ram_gb)):
        if value is None:
            continue
        try:
            gb = float(value)
        except (TypeError, ValueError):
            return f"{name} must be a number, got {value!r}"
        if gb < 0.0:
            return f"{name} must be >= 0, got {gb:g}"
    return ""


def _config_io(config_loader=None, config_saver=None):
    """Resolve the blessed Hermes config load/save functions (injectable in
    unit tests)."""
    if config_loader is not None and config_saver is not None:
        return config_loader, config_saver
    from hermes_cli.config import load_config, save_config
    return config_loader or load_config, config_saver or save_config


def _update_settings_target(target_id: str, fields: dict, *,
                            config_loader=None,
                            config_saver=None) -> tuple[ComputeTarget | None, str]:
    """Update a settings-declared target in
    ``plugins.entries.model-forge.settings.targets_json`` via the blessed
    Hermes config writer. Fails closed with an actionable message if the
    config writer is unavailable or the row is missing."""
    try:
        loader, saver = _config_io(config_loader, config_saver)
        cfg = loader()
        if not isinstance(cfg, dict):
            raise ValueError("config loader returned non-dict")
    except Exception as exc:  # noqa: BLE001 — fail closed honestly
        return None, (
            f"{target_id!r} is declared in Desktop settings (targets_json) "
            f"and the Hermes config writer is unavailable ({type(exc).__name__}: "
            f"{exc}) — edit it in Desktop settings (Settings -> Plugins -> "
            "Model Forge) instead"
        )
    plugins = cfg.get("plugins")
    entries = plugins.get("entries") if isinstance(plugins, dict) else None
    mf = entries.get("model-forge") if isinstance(entries, dict) else None
    settings = mf.get("settings") if isinstance(mf, dict) else None
    rows = settings.get("targets_json") if isinstance(settings, dict) else None
    if not isinstance(settings, dict) or not isinstance(rows, list):
        return None, (
            f"{target_id!r} is declared in Desktop settings (targets_json), "
            "which could not be located in config.yaml — edit it there "
            "(Settings -> Plugins -> Model Forge) instead"
        )
    new_rows = []
    updated_row = None
    for row in rows:
        if isinstance(row, dict) and str(row.get("id") or "") == target_id:
            merged = dict(row)
            merged.update(fields)
            updated_row = merged
            new_rows.append(merged)
        else:
            new_rows.append(row)
    if updated_row is None:
        return None, (
            f"{target_id!r} is declared in Desktop settings (targets_json), "
            "which wins over the tool store, but no matching row was found "
            "in config.yaml — edit it in Settings -> Plugins -> Model Forge"
        )
    settings["targets_json"] = new_rows
    try:
        saver(cfg)
    except Exception as exc:  # noqa: BLE001 — fail closed honestly
        return None, (
            f"failed to save Desktop settings (targets_json) for "
            f"{target_id!r}: {type(exc).__name__}: {exc}"
        )
    return ComputeTarget(
        id=str(updated_row["id"]),
        label=str(updated_row.get("label") or updated_row["id"]),
        base_url=str(updated_row.get("base_url") or ""),
        kind=str(updated_row.get("kind") or "lan"),
        vram_gb=float(updated_row.get("vram_gb") or 0.0),
        ram_gb=float(updated_row.get("ram_gb") or 0.0),
        note=str(updated_row.get("note") or ""),
        vram_source=str(updated_row.get("vram_source") or SOURCE_DECLARED),
        ram_source=str(updated_row.get("ram_source") or SOURCE_DECLARED),
        ssh_host=str(updated_row.get("ssh_host") or ""),
    ), ""


def _remove_settings_target(target_id: str, *, config_loader=None,
                            config_saver=None) -> tuple[bool, str]:
    """Remove a settings-declared target from
    ``plugins.entries.model-forge.settings.targets_json`` via the blessed
    Hermes config writer. Fails closed if unavailable or missing."""
    try:
        loader, saver = _config_io(config_loader, config_saver)
        cfg = loader()
        if not isinstance(cfg, dict):
            raise ValueError("config loader returned non-dict")
    except Exception as exc:  # noqa: BLE001 — fail closed honestly
        return False, (
            f"{target_id!r} is declared in Desktop settings (targets_json) "
            f"and the Hermes config writer is unavailable ({type(exc).__name__}: "
            f"{exc}) — remove it in Desktop settings (Settings -> Plugins -> "
            "Model Forge) instead"
        )
    plugins = cfg.get("plugins")
    entries = plugins.get("entries") if isinstance(plugins, dict) else None
    mf = entries.get("model-forge") if isinstance(entries, dict) else None
    settings = mf.get("settings") if isinstance(mf, dict) else None
    rows = settings.get("targets_json") if isinstance(settings, dict) else None
    if not isinstance(settings, dict) or not isinstance(rows, list):
        return False, (
            f"{target_id!r} is declared in Desktop settings (targets_json), "
            "which could not be located in config.yaml — remove it there "
            "(Settings -> Plugins -> Model Forge) instead"
        )
    new_rows = [
        r for r in rows
        if not (isinstance(r, dict) and str(r.get("id") or "") == target_id)
    ]
    if len(new_rows) == len(rows):
        return False, (
            f"{target_id!r} is declared in Desktop settings (targets_json), "
            "but no matching row was found in config.yaml — remove it in "
            "Settings -> Plugins -> Model Forge"
        )
    settings["targets_json"] = new_rows
    try:
        saver(cfg)
    except Exception as exc:  # noqa: BLE001 — fail closed honestly
        return False, (
            f"failed to save Desktop settings (targets_json) while removing "
            f"{target_id!r}: {type(exc).__name__}: {exc}"
        )
    return True, ""


def update_target(target_id: str, changes: dict,
                  base_dir: Path | None = None, *,
                  config_loader=None,
                  config_saver=None) -> tuple[ComputeTarget | None, str]:
    """Edit a REGISTERED target's fields — never the local target.
    Settings-declared rows (``targets_json``) are updated in config.yaml via
    the blessed Hermes config writer so Desktop Settings and tool calls share
    one source of truth. Returns the updated target or (None, honest reason)."""
    if target_id == LOCAL_ID:
        return None, ("the local target is permanent by design — it cannot "
                      "be edited or removed")
    fields = {k: v for k, v in changes.items() if k in _FIELDS and k != "id"}
    err = validate_target_fields(
        base_url=str(fields.get("base_url", "") or ""),
        kind=str(fields.get("kind", "") or ""),
        vram_gb=fields.get("vram_gb"), ram_gb=fields.get("ram_gb"),
        ssh_host=str(fields.get("ssh_host", "") or ""))
    if err:
        return None, err
    if target_id in settings_target_ids():
        return _update_settings_target(
            target_id, fields,
            config_loader=config_loader, config_saver=config_saver)
    current = get_target(target_id, base_dir)
    if current is None:
        return None, f"unknown target: {target_id!r} (see model_forge_status)"
    merged = asdict(current)
    merged.update(fields)
    updated = ComputeTarget(**merged)
    targets = [updated if x.id == target_id else x
               for x in load_targets(base_dir)]
    save_targets(targets, base_dir)
    return updated, ""


def remove_target(target_id: str,
                  base_dir: Path | None = None, *,
                  config_loader=None,
                  config_saver=None) -> tuple[bool, str]:
    """Remove a REGISTERED target. The local target is permanent;
    settings-declared rows are removed from ``targets_json`` via the blessed
    Hermes config writer. Returns (ok, honest reason)."""
    if target_id == LOCAL_ID:
        return False, ("the local target is permanent by design — it cannot "
                       "be edited or removed")
    if target_id in settings_target_ids():
        ok, err = _remove_settings_target(
            target_id,
            config_loader=config_loader, config_saver=config_saver)
        if not ok:
            return False, err
        # Also drop any shadowed copy in the tool store if present.
        try:
            raw = json.loads(_store_path(base_dir).read_text(encoding="utf-8"))
            if isinstance(raw, list):
                cleaned = [ComputeTarget(**{k: v for k, v in t.items()
                                            if k in _FIELDS})
                           for t in raw
                           if isinstance(t, dict) and t.get("id")
                           and t.get("id") != target_id]
                save_targets(cleaned, base_dir)
        except (OSError, ValueError, TypeError):
            pass
        return True, ""
    if get_target(target_id, base_dir) is None:
        return False, f"unknown target: {target_id!r} (see model_forge_status)"
    targets = [x for x in load_targets(base_dir) if x.id != target_id]
    save_targets(targets, base_dir)
    return True, ""

"""Model Forge — local models for every modality.

register(ctx) wires the tool schemas to handlers. Engine probing happens at
tool-call time, never at registration, so loading is fast and offline-safe.

The ``/model-forge`` command surface is defined here: one entry point that
works on every surface commands work on (Desktop chat, Telegram, CLI/TUI).
It renders the read-only cockpit data as plain-text rows that carry the
tools' own state vocabulary (advisory fit verdicts, engine availability with
stated reasons, residency states), and it delegates the historical JSON
subcommands (``cockpit|models|storage``) — the Desktop cockpit pane's data
door — to ``model_forge.tools.cockpit_command`` unchanged, so existing
consumers keep receiving exactly the same JSON. Every command-side read is
bounded by a hard wall-clock timeout and fails soft to an honest reason; the
command never mutates any state (mutating verbs are the tools below, which
ride the human-approval gate through ``policy_hook``).
"""

from __future__ import annotations

import json
import math
import threading

from .model_forge import schemas, sdk_runtime, tools
from hermes_sdk import CommandContext, HookContext, Plugin, Services, SetupContext, tool as sdk_tool
from hermes_sdk.hooks import RequestApproval, ToolBlock, ToolProposed

# The read-only JSON cockpit implementation (the Desktop pane's slash.exec
# data door). Captured before the extended entry point below is installed as
# tools.cockpit_command, so legacy delegation stays byte-identical and never
# recurses.
_json_cockpit_command = tools.cockpit_command

# Hard wall-clock bound for a command-side data read. Commands run unattended
# (gateway chats, cron, Telegram): a hung engine probe must never hang the
# chat. The reader runs on a daemon thread so a stuck call cannot keep the
# process alive, and the caller gets an honest timeout row instead of
# silence.
COMMAND_TIMEOUT_S = 25.0

# Chat messages cap at 4096 characters on Telegram; cap rendered output a bit
# under that and say so honestly when it happens.
_CHAT_OUTPUT_LIMIT = 3800

# Model rows rendered per browse listing before the honest truncation row.
_BROWSE_ROW_LIMIT = 25

# Live "fresh" rows rendered per browse listing before the remainder row.
_FRESH_ROW_LIMIT = 8


# --- bounded, fail-soft data reads -------------------------------------------

def _bounded_read(label: str, fn, timeout_s=None) -> tuple[str | None, str]:
    """Run one read-only data fetch under a hard timeout.

    Returns ``(value, "")`` on success and ``(None, reason)`` on failure or
    timeout — the reason is written for a human and states that nothing was
    changed. Never raises."""
    deadline = COMMAND_TIMEOUT_S if timeout_s is None else timeout_s
    box: dict = {}

    def _run():
        try:
            box["value"] = fn()
        except Exception as exc:  # fail soft: the reason is the output
            box["error"] = f"{type(exc).__name__}: {exc}"

    worker = threading.Thread(target=_run, daemon=True,
                              name=f"model-forge-cmd-{label}")
    worker.start()
    worker.join(deadline)
    if worker.is_alive():
        return None, (f"the {label} read timed out after {deadline:g} s (a "
                      "probe or engine call is not answering); nothing was "
                      "changed — retry later")
    if "error" in box:
        return None, (f"the {label} read failed: {box['error']}; nothing was "
                      "changed")
    return box.get("value"), ""


# --- data seams (JSON strings, exactly the tool output shapes; faked in tests)

def _status_payload() -> str:
    return tools.model_forge_status({})


def _browse_payload(modality: str) -> str:
    args = {"modality": modality} if modality else {}
    return tools.model_forge_browse(args)


def _broker_payload() -> str:
    return tools.model_forge_broker({"action": "status"})


def _resources_payload() -> str:
    return tools.model_forge_storage({"action": "resources"})


# --- plain-text rendering (chat rows, tool state vocabulary verbatim) --------

def _fmt_bytes(n) -> str:
    try:
        value = float(n or 0)
    except (TypeError, ValueError):
        value = 0.0
    if value >= 1e9:
        return f"{value / 1e9:.1f} GB"
    if value >= 1e6:
        return f"{value / 1e6:.1f} MB"
    if value >= 1e3:
        return f"{value / 1e3:.1f} KB"
    return f"{int(value)} B"


def _num(value, suffix="") -> str:
    return "unknown" if value is None else f"{value}{suffix}"


def _cap_output(text: str) -> str:
    """Keep chat delivery inside the message cap, honestly labeled."""
    if len(text) <= _CHAT_OUTPUT_LIMIT:
        return text
    return (text[:_CHAT_OUTPUT_LIMIT].rstrip()
            + "\n(output truncated for chat delivery; the cockpit|models|"
              "storage subcommands carry the full JSON)")


def _json_error_row(raw: str, label: str) -> str | None:
    """If a tool payload is an error JSON (or unparseable), render an honest
    error row; return None when the payload is usable data."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return f"error: the {label} payload was not valid JSON; nothing was changed"
    if not isinstance(data, dict):
        return (f"error: the {label} payload was not a JSON object; "
                "nothing was changed")
    if data.get("error"):
        return f"error: {data['error']}"
    return None


def _render_invitation(invitation) -> list[str]:
    if not isinstance(invitation, dict):
        return []
    lines = [f"pointing invitation: {invitation.get('reason', '')}"]
    for i, step in enumerate(invitation.get("next_steps") or [], 1):
        lines.append(f"  {i}. {step}")
    return lines


def _render_status(data: dict) -> str:
    """Plain-text status rows: targets + hardware + engines, declared engine
    endpoints, storage summary, pull credentials, pointing invitation."""
    lines = ["Model Forge status (read-only)"]
    targets = data.get("targets") or []
    lines.append(f"targets ({len(targets)}):")
    for t in targets:
        hw = t.get("hardware") or {}
        gpus = hw.get("gpus") or []
        gpu_txt = ", ".join(
            (g.get("name") or "GPU")
            + (f" ({g.get('vram_gb')} GB)" if g.get("vram_gb") else "")
            for g in gpus) or "no GPU detected"
        lines.append(f"  {t.get('id')} [{t.get('kind')}] {t.get('base_url')}"
                     f" — {t.get('label')}")
        lines.append(f"    hardware: {hw.get('platform')} · GPUs: {gpu_txt} · "
                     f"VRAM {_num(hw.get('total_vram_gb'), ' GB')} · "
                     f"RAM {_num(hw.get('ram_gb'), ' GB')}")
        engines = t.get("engines") or []
        if not engines:
            lines.append("    engines: none detected (no engine answered "
                         "the probes)")
        for e in engines:
            loaded = ", ".join(e.get("models_loaded") or []) or "none"
            detail = e.get("detail") or "no detail reported"
            lines.append(
                f"    engine {e.get('id')} ({e.get('name')}): "
                f"available={str(bool(e.get('available'))).lower()} · "
                f"{detail} · models_loaded: {loaded} · "
                f"modalities: {', '.join(e.get('modalities') or []) or 'none'} · "
                f"source={e.get('source') or 'auto-detected'}")
    declared = data.get("declared_engines") or []
    lines.append(f"declared engine endpoints ({len(declared)}):")
    if not declared:
        lines.append("  none — the bring-your-own-engine path is the "
                     "'Declared engine endpoints' setting (engines_json)")
    for row in declared:
        lines.append(f"  {row.get('label')} — {row.get('base_url')} · "
                     f"source={row.get('source') or 'user-declared'}")
    storage = data.get("storage") or {}
    entries = storage.get("entries") or []
    total = sum(int(e.get("size_bytes") or 0) for e in entries)
    roots = storage.get("roots") or []
    skipped = storage.get("roots_skipped") or []
    count_row = (f"{len(entries)} entries · {_fmt_bytes(total)}"
                 if entries else "no model artifacts")
    lines.append(f"storage: {count_row} · "
                 f"roots scanned {len(roots)} · skipped {len(skipped)} "
                 "(model_forge_storage list shape; the 'storage' subcommand "
                 "lists every entry)")
    creds = data.get("pull_credentials") or {}
    if creds:
        # Words only, never KEY=true/false: an env-assignment shape can be
        # masked downstream, which would make an unset token display as if
        # set-and-hidden. Values are never read into this render and never
        # shown.
        names = {"HF_TOKEN": "HF token",
                 "MODELSCOPE_API_TOKEN": "ModelScope API token"}
        lines.append("pull credentials: " + ", ".join(
            f"{names.get(k, k.replace('_', ' ').lower())}: "
            + ("set (value never shown)" if v else "not set")
            for k, v in sorted(creds.items())))
    lines.extend(_render_invitation(data.get("invitation")))
    return "\n".join(lines)


def _render_browse(data: dict) -> str:
    """Plain-text browse rows: curated models with the model_forge_browse
    fit block (advisory verdicts verbatim)."""
    lines = [f"Model Forge browse — target={data.get('target')} · "
             f"budget={_num(data.get('hardware_budget_gb'), ' GB')} · "
             "fit verdicts are advisory (engines do authoritative memory "
             "sizing at launch)"]
    rows = data.get("models") or []
    lines.append(f"models ({len(rows)}):")
    shown = rows[:_BROWSE_ROW_LIMIT]
    for m in shown:
        fit = m.get("fit") or {}
        parts = [f"  {m.get('name')} "
                 f"[{m.get('modality_label') or m.get('modality')}]"]
        if fit.get("verdict"):
            parts.append(f"fit={fit['verdict']}")
        if m.get("size_gb"):
            parts.append(f"~{m.get('size_gb')} GB")
        engines = ", ".join(m.get("engines") or []) or "none listed"
        parts.append(f"engines: {engines}")
        parts.append(f"status={m.get('status')}")
        lines.append(" · ".join(parts))
        if fit.get("advisory"):
            lines.append(f"    {fit['advisory']}")
        if m.get("note"):
            lines.append(f"    note: {m['note']}")
    if len(rows) > len(shown):
        lines.append(f"  … and {len(rows) - len(shown)} more rows (run "
                     "model_forge_browse for the full JSON)")
    if data.get("note"):
        lines.append(f"note: {data['note']}")
    lines.extend(_render_fresh(data))
    lines.extend(_render_invitation(data.get("invitation")))
    return "\n".join(lines)


def _render_fresh(data: dict) -> list[str]:
    """The model_forge_browse live freshness block: compact newest-first rows
    plus the honest 'fresh = live results, unvetted' note. Never silently
    dropped — a payload whose fresh rows are empty states why (disabled /
    unavailable), and a payload carrying no live-discovery block at all says
    so explicitly."""
    if "live_discovery" not in data and "fresh" not in data:
        return ["fresh: omitted — this payload carries no live-discovery "
                "block (model_forge_browse returns one; fresh=false skips "
                "the live layer)"]
    rows = sorted(data.get("fresh") or [],
                  key=lambda r: str(r.get("last_modified") or ""),
                  reverse=True)
    live = data.get("live_discovery") or "unknown"
    lines = [f"fresh ({len(rows)}) · live discovery: {live} — fresh = live "
             "results, unvetted (newest first):"]
    shown = rows[:_FRESH_ROW_LIMIT]
    for r in shown:
        parts = [f"  {r.get('id')} · {r.get('last_modified') or 'unknown date'}"]
        if r.get("downloads") is not None:
            parts.append(f"{r.get('downloads')} downloads")
        if r.get("pipeline_tag"):
            parts.append(str(r["pipeline_tag"]))
        lines.append(" · ".join(parts))
    if len(rows) > len(shown):
        lines.append(f"  … and {len(rows) - len(shown)} more fresh rows (run "
                     "model_forge_browse for the full JSON)")
    if data.get("fresh_note"):
        lines.append(f"fresh note: {data['fresh_note']}")
    return lines


def _render_broker(data: dict) -> str:
    """Plain-text broker rows: pulled weights, residency, bookings with
    provenance labels, unbooked rows, budget usage, active scopes — plus the
    claim/release guidance (this command never mutates)."""
    lines = [f"Broker status — target={data.get('target')} (read-only)"]
    pulled = data.get("pulled") or []
    lines.append(f"pulled ({len(pulled)}): " + ("; ".join(
        f"{p.get('model_id')} ({_fmt_bytes(p.get('size_bytes'))})"
        for p in pulled) or "none"))
    resident = data.get("resident") or []
    lines.append(f"resident ({len(resident)}): " + ("; ".join(
        f"{r.get('model_id')} (engine={r.get('engine')}, lane={r.get('lane')})"
        for r in resident) or "none"))
    booked = data.get("booked") or []
    lines.append(f"booked ceilings ({len(booked)}):")
    if not booked:
        lines.append("  no booked ceilings yet")
    for row in booked:
        lines.append(f"  {row.get('model_id')} = "
                     f"{_num(row.get('vram_gb'), ' GB')} · "
                     f"{row.get('label')} · source={row.get('source')}")
    unbooked = data.get("unbooked") or []
    if unbooked:
        lines.append(f"unbooked ({len(unbooked)}):")
        for row in unbooked:
            lines.append(f"  {row.get('model_id')} — {row.get('label')}"
                         + (f" · {row.get('hint')}" if row.get("hint") else ""))
    budget = data.get("budget") or {}
    lines.append(f"budget: nominal={_num(budget.get('nominal_gb'), ' GB')} · "
                 f"booked_now={_num(budget.get('booked_now_gb'), ' GB')} · "
                 f"headroom={_num(budget.get('headroom_gb'), ' GB')}")
    for sid in data.get("unbooked_residents") or []:
        lines.append(f"unbooked resident: {sid}")
    swap_stats = data.get("swap_stats") or {}
    if swap_stats:
        lines.append(
            f"swap stats (measured): count={swap_stats.get('count')} · "
            f"last={_num(swap_stats.get('last_total_seconds'), 's')} · "
            f"average={_num(swap_stats.get('average_total_seconds'), 's')}")
    scopes = data.get("active_scopes") or []
    lines.append(f"active scopes ({len(scopes)}): " + ("; ".join(
        f"{s.get('scope_id')} {s.get('model_id')} "
        f"({s.get('modality')}, {s.get('kind')})" for s in scopes) or "none"))
    if data.get("note"):
        lines.append(f"note: {data['note']}")
    lines.append("")
    lines.extend(_CLAIM_RELEASE_GUIDANCE)
    return "\n".join(lines)


# --- the resource view: quiet text bars (on-demand, never animated) -----------

# One static Unicode bar per memory kind, sized to the used/total percentage.
# Quiet by design: drawn once per requested snapshot, never animated, never
# polled — the bars change only when the user asks for a fresh snapshot.
_BAR_WIDTH = 14


def _bar(pct) -> str:
    try:
        value = max(0.0, min(100.0, float(pct)))
    except (TypeError, ValueError):
        value = 0.0
    filled = min(_BAR_WIDTH, int(math.ceil(value * _BAR_WIDTH / 100.0)))
    return "█" * filled + "░" * (_BAR_WIDTH - filled)


def _render_resource_memory(row: dict) -> str:
    """One quiet bar line per memory kind — the plain-text chat format:
    ``vram  [████████░░░░░░] 6.2/12.0 GB (52%)`` with the booked_now and
    free figures appended quietly. An unobservable row says 'unavailable'
    with its reason instead of drawing a bar."""
    label = f"{str(row.get('kind') or ''):<5}"
    used = row.get("used_gb")
    total = row.get("total_gb")
    pct = row.get("used_pct")
    if row.get("status") != "ok" or used is None or total is None or pct is None:
        return f"{label} unavailable — {row.get('detail') or 'no reading'}"
    line = (f"{label} [{_bar(pct)}] "
            f"{float(used):.1f}/{float(total):.1f} GB ({float(pct):.0f}%)")
    booked = row.get("booked_now_gb")
    if booked is not None:
        line += f" · booked_now {float(booked):.1f} GB"
        booked_pct = row.get("booked_now_pct")
        if booked_pct is not None:
            line += f" ({float(booked_pct):.0f}%)"
    free = row.get("free_gb")
    if free is not None:
        line += f" · free {float(free):.1f} GB"
    return line


def _render_resources(data: dict) -> str:
    """Plain-text resource view: one bar line per memory kind per compute
    target, then the resident model blocks, queued loads (only when any),
    and the measured swap stats (only where present)."""
    lines = ["Model Forge resource view (on-demand, read-only)"]
    for t in data.get("targets") or []:
        lines.append(f"target {t.get('target')} ({t.get('label')}) — "
                     f"{t.get('kind')}:")
        for row in t.get("memory") or []:
            lines.append(_render_resource_memory(row))
        residents = t.get("residents") or []
        lines.append(f"residents ({len(residents)}):")
        if not residents:
            lines.append("  none")
        for r in residents:
            size = r.get("size_gb")
            size_txt = (f"{float(size):.1f} GB ({r.get('size_label')})"
                        if size is not None
                        else str(r.get("size_label") or "size unknown"))
            line = (f"  {r.get('model_id')} · size {size_txt} · "
                    f"engine={r.get('engine')} · lane={r.get('lane')}")
            if r.get("size_bytes"):
                line += f" · on disk {_fmt_bytes(r.get('size_bytes'))}"
            lines.append(line)
        queued = t.get("queued_loads") or []
        if queued:
            lines.append(f"queued loads ({len(queued)}):")
            for q in queued:
                lines.append(f"  {q.get('scope_id')} · {q.get('model_id')} · "
                             f"{q.get('state')}")
        if t.get("swap_stats"):
            s = t["swap_stats"]
            lines.append(
                f"swap stats (measured): count={s.get('count')} · "
                f"last={_num(s.get('last_total_seconds'), 's')} · "
                f"average={_num(s.get('average_total_seconds'), 's')}")
        if t.get("detail"):
            lines.append(f"detail: {t['detail']}")
    if data.get("note"):
        lines.append(f"note: {data['note']}")
    return "\n".join(lines)


# --- claim / release guidance (read-only; the verbs are tool verbs) ----------

_APPROVAL_GATE_ROWS = (
    "Approval-gated writes (the human-approval gate; fail closed on denial "
    "or timeout):",
    "  model_forge_target_add — register a compute target",
    "  model_forge_activate with apply=true — write the default-model config",
    "  model_forge_storage action=delete — delete a storage entry "
    "(the gate names the exact path and size first)",
    "  model_forge_install action=engine_install with execute=true — run a "
    "vendor's official engine installer",
)

_CLAIM_RELEASE_GUIDANCE = (
    "Claim / release / swap guidance (tool verbs — this command never "
    "mutates anything):",
    "  claim:   model_forge_broker action=claim model_id=<id> "
    "[modality=<m>] [target=<id>]",
    "           one workflow scope: eviction runs, weights load, and the "
    "scope reports honest states queued -> loading -> ready "
    "(a stated reason on failure, never a silent stall).",
    "  swap:    model_forge_broker action=swap model_id=<incoming id> "
    "[release=<outgoing ids>] [dry_run=true] — the one-call exchange verb: "
    "resident weights step down and the incoming model loads in measured "
    "phases (PREFLIGHT / EVICT / LOAD / READY) with measured timings, never "
    "estimates. Nothing is evicted before the preflight passes — a failed "
    "preflight leaves residency untouched; dry_run=true shows the plan rows "
    "and changes nothing.",
    "  preview: model_forge_broker action=plan ... — a dry run of the claim; "
    "nothing is executed.",
    "  bench:   model_forge_broker action=bench model_id=<id> — measure the "
    "model's real VRAM peak and book it as its nominal ceiling "
    "(measured peaks replace published estimates).",
    "  release: model_forge_broker action=release scope_id=<the scope id "
    "claim returned> — ends the scope and restores what was resident at "
    "claim time.",
    "  status:  /model-forge broker — the read-only residency rows above.",
    "Broker claim/release/swap are not approval-gated: they only move model "
    "weights on compute targets you already control.",
)


def _render_claim_guidance() -> str:
    lines = ["Model Forge claim guidance (read-only — nothing is claimed)"]
    lines.extend(_CLAIM_RELEASE_GUIDANCE)
    lines.append("")
    lines.extend(_APPROVAL_GATE_ROWS)
    return "\n".join(lines)


def _render_release_guidance() -> str:
    lines = ["Model Forge release guidance (read-only — nothing is released)"]
    lines.append("  model_forge_broker action=release scope_id=<the scope id "
                 "claim returned>")
    lines.append("  ends the scope and restores what was resident at claim "
                 "time; states and steps come back in the tool's honest "
                 "progress rows (queued -> loading -> ready on the way in, "
                 "a stated reason on failure).")
    lines.append("  to exchange the resident weights for a different model "
                 "in one call, use model_forge_broker action=swap "
                 "model_id=<incoming id> — measured phase timings "
                 "(never estimates), and a failed preflight leaves "
                 "residency untouched.")
    lines.append("  /model-forge broker shows current active scopes and "
                 "residency.")
    lines.append("")
    lines.extend(_APPROVAL_GATE_ROWS)
    return "\n".join(lines)


def _render_swap_guidance() -> str:
    lines = ["Model Forge swap guidance (read-only — nothing is swapped)"]
    lines.append("  model_forge_broker action=swap model_id=<incoming id> "
                 "[release=<outgoing ids>] [target=<id>] [dry_run=true]")
    lines.append("  exchanges the resident weights for one incoming model "
                 "in one call, in strict phases, every one measured "
                 "(never estimated):")
    lines.append("    PREFLIGHT — no side effects: plans the eviction set, "
                 "fit-gates the incoming model against booked ceilings with "
                 "the eviction applied, verifies the engine is live, and "
                 "verifies the weights are already present (a swap never "
                 "begins a download mid-flight)")
    lines.append("    EVICT — only the planned residents, least-recently "
                 "used first")
    lines.append("    LOAD — exactly one load, right after the final "
                 "eviction, through the engine's warm path")
    lines.append("    READY — probe to confirm")
    lines.append("  Pre-flight guarantee: nothing is evicted before the "
                 "preflight passes — a failed preflight leaves residency "
                 "untouched. dry_run=true returns the plan rows with a "
                 "'nothing was changed' note and zero side effects.")
    lines.append("  Swap is not approval-gated: it only moves model weights "
                 "on compute targets you already control (the same class as "
                 "claim/release).")
    lines.append("")
    lines.extend(_APPROVAL_GATE_ROWS)
    return "\n".join(lines)


_USAGE = (
    "Model Forge (read-only command). Usage: /model-forge [subcommand]\n"
    "  cockpit            full JSON snapshot: compute targets + hardware, "
    "declared + detected engines, model fit data, model storage\n"
    "  models [modality]  curated model rows as JSON (the model_forge_browse "
    "fit data)\n"
    "  storage            installed model weights as JSON (the "
    "model_forge_storage list shape: sizes, modification times)\n"
    "  storage resources  quiet resource view: VRAM/RAM usage bars per "
    "compute target, then the resident model blocks (on-demand — nothing "
    "polls; shown only when you ask)\n"
    "  resources          the resource snapshot as JSON (the Desktop pane's "
    "Resource-view data door)\n"
    "  status             plain-text rows: targets, engines, storage, pull "
    "credentials, pointing invitation\n"
    "  browse [modality]  plain-text model rows with advisory fit verdicts\n"
    "  broker [status]    weight-residency rows plus claim/release/swap "
    "guidance\n"
    "  claim              claim guidance (read-only; nothing is claimed)\n"
    "  release            release guidance (read-only; nothing is released)\n"
    "  swap               swap guidance (read-only; nothing is swapped)\n"
    "  help               this text\n"
    "Mutating verbs are tool verbs that ride the human-approval gate "
    "(model_forge_target_add, model_forge_install, model_forge_activate, "
    "model_forge_storage action=delete). Broker claim/release/swap are tool "
    "verbs too (model_forge_broker)."
)


def cockpit_command(raw_args: str = "") -> str:
    """/model-forge — the Model Forge command surface on every chat surface
    (Desktop, Telegram, CLI/TUI).

    Subcommands: cockpit (default), models [modality], storage — the
    historical read-only JSON data paths, delegated unchanged to
    model_forge.tools.cockpit_command (the Desktop cockpit pane's data
    door) — resources (the on-demand resource snapshot as JSON, the
    pane/dashboard Resource-view data door), plus plain-text chat verbs:
    storage resources (the quiet resource-view text bars), status, browse
    [modality], broker [status], claim, release, swap, help. Returns text
    and never raises; every data read is bounded by COMMAND_TIMEOUT_S and
    fails soft to an honest reason. Read-only by design: policy decisions and
    mutations are tool verbs routed through the human-approval gate. The
    resource view runs only when its subcommand is typed — nothing polls,
    animates, or auto-refreshes.
    """
    parts = [p for p in str(raw_args or "").split() if p]
    sub = parts[0].lower() if parts else "cockpit"
    try:
        if sub == "storage" and len(parts) > 1 \
                and parts[1].lower() == "resources":
            # The quiet resource view (text bars) — on-demand: this read
            # happens only when the user types the subcommand.
            raw, why = _bounded_read("resources", _resources_payload)
            if why or raw is None:
                return f"error: {why or 'the resources read returned no data'}"
            err = _json_error_row(raw, "resources")
            if err is not None:
                return err
            return _cap_output(_render_resources(json.loads(raw)))
        if sub in ("cockpit", "models", "storage", "resources"):
            # Historical JSON subcommands (plus the resources data door):
            # byte-identical delegation so the Desktop pane's slash.exec
            # bridge keeps parsing the same JSON.
            return _json_cockpit_command(raw_args)
        if sub in ("help", "-h", "--help"):
            return _USAGE
        if sub == "status":
            raw, why = _bounded_read("status", _status_payload)
            if why or raw is None:
                return f"error: {why or 'the status read returned no data'}"
            err = _json_error_row(raw, "status")
            if err is not None:
                return err
            return _cap_output(_render_status(json.loads(raw)))
        if sub == "browse":
            modality = parts[1] if len(parts) > 1 else ""
            raw, why = _bounded_read("browse",
                                     lambda: _browse_payload(modality))
            if why or raw is None:
                return f"error: {why or 'the browse read returned no data'}"
            err = _json_error_row(raw, "browse")
            if err is not None:
                return err
            return _cap_output(_render_browse(json.loads(raw)))
        if sub == "broker":
            if len(parts) > 1 and parts[1].lower() not in ("status",):
                if parts[1].lower() == "claim":
                    return _render_claim_guidance()
                if parts[1].lower() == "release":
                    return _render_release_guidance()
                if parts[1].lower() == "swap":
                    return _render_swap_guidance()
                return (f"error: unknown broker view: {parts[1]!r} (valid: "
                        "status, claim, release, swap)\n" + _USAGE)
            raw, why = _bounded_read("broker", _broker_payload)
            if why or raw is None:
                return f"error: {why or 'the broker read returned no data'}"
            err = _json_error_row(raw, "broker")
            if err is not None:
                return err
            return _cap_output(_render_broker(json.loads(raw)))
        if sub == "claim":
            return _render_claim_guidance()
        if sub == "release":
            return _render_release_guidance()
        if sub == "swap":
            return _render_swap_guidance()
        return f"error: unknown subcommand: {sub!r}\n{_USAGE}"
    except Exception as exc:  # fail soft: the reason is the output
        return (f"error: the /model-forge {sub} read failed: "
                f"{type(exc).__name__}: {exc}; nothing was changed")


# The command entry point is the extended dispatcher above. The tools module
# keeps the JSON cockpit implementation (_json_cockpit_command) and exposes
# the same entry point under its historical name, so every reference to the
# command handler — the registration below, the Desktop pane bridge, and the
# wiring tests — resolves to exactly one entry point.
tools.cockpit_command = cockpit_command


plugin = Plugin()


@plugin.setup
def _setup(ctx: SetupContext):
    """Bind hermes_sdk Services for this plugin activation."""
    sdk_runtime.bind_services(ctx.services)
    return sdk_runtime.unbind_services


def _compact_args(**kwargs) -> dict:
    return {k: v for k, v in kwargs.items() if v is not None}


@plugin.tool(toolset="model_forge")
def model_forge_status() -> str:
    """Report every compute target (this machine, a remote host, a cloud GPU)
    with its GPUs, VRAM, RAM, running local inference engines, declared engine
    endpoints, and installed model storage."""
    return tools.model_forge_status({})


@plugin.tool(toolset="model_forge")
def model_forge_browse(
    modality: str | None = None,
    engine: str | None = None,
    target: str | None = None,
    query: str | None = None,
    fresh: bool | str | None = None,
) -> str:
    """Browse local AI models by modality (chat, vision, ocr, image,
    image_edit, video, 3d, music, sfx, voice_clone, world_model) with an
    advisory hardware fit verdict for a compute target."""
    return tools.model_forge_browse(
        _compact_args(
            modality=modality,
            engine=engine,
            target=target,
            query=query,
            fresh=fresh,
        )
    )


@plugin.tool(toolset="model_forge")
def model_forge_target_add(
    id: str = "",
    base_url: str = "",
    action: str | None = None,
    label: str | None = None,
    kind: str | None = None,
    vram_gb: int | float | None = None,
    ram_gb: int | float | None = None,
    vram_source: str | None = None,
    ram_source: str | None = None,
    note: str | None = None,
    ssh_host: str | None = None,
) -> str:
    """Register or manage a compute target (add, preview, edit, remove, retest).
    Writes ride the human-approval gate and fail closed on denial."""
    args = _compact_args(
        action=action,
        label=label,
        kind=kind,
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        vram_source=vram_source,
        ram_source=ram_source,
        note=note,
        ssh_host=ssh_host,
    )
    if id:
        args["id"] = id
    if base_url:
        args["base_url"] = base_url
    return tools.model_forge_target_add(args)


@plugin.tool(toolset="model_forge")
def model_forge_install(
    action: str | None = None,
    model_id: str | None = None,
    target: str | None = None,
    engine: str | None = None,
    execute: bool | None = None,
    engine_model: str | None = None,
    dest: str | None = None,
    sha256: str | None = None,
    job_id: str | None = None,
) -> str:
    """Pull/download a model on a compute target, provision an inference engine
    (approval-gated), start/stop a local engine, or mark remote weights installed."""
    return tools.model_forge_install(
        _compact_args(
            action=action,
            model_id=model_id,
            target=target,
            engine=engine,
            execute=execute,
            engine_model=engine_model,
            dest=dest,
            sha256=sha256,
            job_id=job_id,
        )
    )


@plugin.tool(toolset="model_forge")
def model_forge_activate(
    model_id: str,
    target: str | None = None,
    surface: str | None = None,
    engine_model: str | None = None,
    facade: bool | None = None,
    provider_name: str | None = None,
    apply: bool | None = None,
) -> str:
    """Connect a running chat/vision/image/video model as Hermes' default on the
    next session. Safe by default (plan-only unless apply=true, approval-gated)."""
    return tools.model_forge_activate(
        _compact_args(
            model_id=model_id,
            target=target,
            surface=surface,
            engine_model=engine_model,
            facade=facade,
            provider_name=provider_name,
            apply=apply,
        )
    )


@plugin.tool(toolset="model_forge")
def model_forge_generate_media(
    modality: str,
    model: str | None = None,
    prompt: str | None = None,
    image: str | None = None,
    target: str | None = None,
    job_id: str | None = None,
) -> str:
    """Generate media (image, video, 3d, music, sfx) through a compute target."""
    return tools.model_forge_generate_media(
        _compact_args(
            modality=modality,
            model=model,
            prompt=prompt,
            image=image,
            target=target,
            job_id=job_id,
        )
    )


@plugin.tool(toolset="model_forge")
def model_forge_storage(
    action: str | None = None,
    entry: str | None = None,
    target: str | None = None,
) -> str:
    """List or delete model weights on disk, or take an on-demand read-only
    resource snapshot (action='resources')."""
    return tools.model_forge_storage(
        _compact_args(action=action, entry=entry, target=target)
    )


@plugin.tool(toolset="model_forge")
def model_forge_broker(
    action: str,
    model_id: str | None = None,
    modality: str | None = None,
    scope_id: str | None = None,
    target: str | None = None,
    release: list[str] | str | None = None,
    dry_run: bool | None = None,
) -> str:
    """Weight residency and workflow scopes on a compute target: status, claim,
    release, plan, swap, and bench."""
    return tools.model_forge_broker(
        _compact_args(
            action=action,
            model_id=model_id,
            modality=modality,
            scope_id=scope_id,
            target=target,
            release=release,
            dry_run=dry_run,
        )
    )


@plugin.command(
    "model-forge",
    description=(
        "Model Forge cockpit: compute targets, GPU hardware, declared + "
        "detected engines, model fit data, and model storage (read-only); "
        "the on-demand resource view (`storage resources`); plain-text "
        "status, browse and broker rows for chat."
    ),
    args_hint=(
        "[cockpit|models [modality]|storage [resources]|resources|"
        "status|browse [modality]|broker|claim|release|swap|help]"
    ),
)
def _model_forge_command(ctx: CommandContext, raw_args: str = "") -> str:
    del ctx
    return tools.cockpit_command(raw_args)


@plugin.on(sdk_tool.before_call)
def _policy_hook(ctx: HookContext, event: ToolProposed):
    del ctx
    verdict = tools.policy_hook(
        event.tool_name,
        dict(event.args) if event.args else {},
        task_id=str(event.task_id or ""),
    )
    if not isinstance(verdict, dict):
        return None
    action = verdict.get("action")
    if action == "approve":
        return RequestApproval(
            message=verdict.get("message"),
            rule_key=verdict.get("rule_key"),
        )
    if action == "block":
        return ToolBlock(
            message=str(verdict.get("message") or "Blocked by Model Forge policy")
        )
    return None


def _read_media_setting(
    services: Services | None, plugin_key: str, field: str, env_key: str
) -> str:
    val = ""
    alt = ("image_" if plugin_key.endswith("image") else "video_") + field
    if services is not None:
        try:
            raw = services.settings.get(alt, "")
            if raw:
                val = str(raw)
        except Exception:  # noqa: BLE001
            val = ""
    if not val:
        try:
            cfg = sdk_runtime.load_config_readonly() or {}
            entries = (cfg.get("plugins") or {}).get("entries") or {}
            val = str(
                ((entries.get(plugin_key) or {}).get("settings") or {}).get(field)
                or ""
            )
            if not val:
                mf = (entries.get("model-forge") or {}).get("settings") or {}
                val = str(mf.get(alt) or "")
        except Exception:  # noqa: BLE001
            val = ""
    if not val and env_key:
        val = sdk_runtime.get_secret(env_key, "")
    return val.rstrip("/")


def _build_image_provider(services: Services):
    """Build the unified Model Forge image_gen provider via hermes_sdk.providers."""
    from hermes_sdk.providers import (
        DEFAULT_ASPECT_RATIO as IMG_DEFAULT_ASPECT,
        ImageGenProvider,
        error_response as img_error,
        image_result as img_success,
        resolve_aspect_ratio,
        save_b64_image,
    )
    from .model_forge import media_providers as mp

    class _UnifiedImageProvider(ImageGenProvider):
        @property
        def name(self) -> str:
            return "model-forge"

        @property
        def display_name(self) -> str:
            return "Model Forge (local)"

        def is_available(self) -> bool:
            return True

        def generate(
            self,
            prompt: str,
            aspect_ratio: str = IMG_DEFAULT_ASPECT,
            *,
            image_url=None,
            reference_image_urls=None,
            **kwargs,
        ):
            text = (prompt or "").strip()
            aspect = resolve_aspect_ratio(aspect_ratio)
            if not text:
                return img_error(
                    error="Prompt is required",
                    error_type="invalid_argument",
                    provider=self.name,
                    aspect_ratio=aspect,
                )
            base = _read_media_setting(
                services,
                "model-forge-image",
                "base_url",
                "MODEL_FORGE_IMAGE_BASE_URL",
            )
            if not base:
                return img_error(
                    error=(
                        "no images endpoint configured — open Model Forge "
                        "and set an image engine or ComfyUI URL"
                    ),
                    error_type="missing_credentials",
                    provider=self.name,
                    prompt=text,
                    aspect_ratio=aspect,
                )
            model_id = str(
                kwargs.get("model")
                or _read_media_setting(
                    services, "model-forge-image", "default_model", ""
                )
                or ""
            )
            if mp.detect_media_protocol(base, kind="image") == "comfyui":
                res = mp.run_comfyui_media(
                    base,
                    text,
                    kind="image",
                    model=model_id,
                    aspect_ratio=aspect,
                    image_url=str(image_url or ""),
                    reference_image_urls=reference_image_urls,
                )
                if not res.get("ok"):
                    return img_error(
                        error=str(res.get("error")),
                        error_type="api_error",
                        provider=self.name,
                        prompt=text,
                        aspect_ratio=aspect,
                    )
                saved = str(
                    save_b64_image(
                        mp.encode_b64(res["bytes"]),
                        extension=res.get("ext") or "png",
                    )
                )
                return img_success(
                    image=saved,
                    model=str(res.get("model") or ""),
                    prompt=text,
                    aspect_ratio=aspect,
                    modality="image" if image_url else "text",
                    provider=self.name,
                )
            try:
                out = mp.openai_generate_image_stdlib(
                    base,
                    text,
                    model=model_id,
                    extra_body=({"image_url": str(image_url)} if image_url else None),
                )
                image = out.get("url") or ""
                if not image and out.get("b64_json"):
                    image = str(save_b64_image(str(out["b64_json"])))
                if not image:
                    return img_error(
                        error="engine returned no image data",
                        error_type="api_error",
                        provider=self.name,
                        prompt=text,
                        aspect_ratio=aspect,
                    )
                return img_success(
                    image=image,
                    model=str(out.get("model") or model_id),
                    prompt=text,
                    aspect_ratio=aspect,
                    modality="image" if image_url else "text",
                    provider=self.name,
                )
            except Exception as exc:  # noqa: BLE001
                return img_error(
                    error=f"model-forge image generation failed: {exc}",
                    error_type="api_error",
                    provider=self.name,
                    prompt=text,
                    aspect_ratio=aspect,
                )

    return _UnifiedImageProvider()


def _build_video_provider(services: Services):
    """Build the unified Model Forge video_gen provider via hermes_sdk.providers."""
    from hermes_sdk.providers import (
        DEFAULT_ASPECT_RATIO as VID_DEFAULT_ASPECT,
        VideoGenProvider,
        video_error as vid_error,
        video_result as vid_success,
    )
    from .model_forge import media_providers as mp

    class _UnifiedVideoProvider(VideoGenProvider):
        @property
        def name(self) -> str:
            return "model-forge"

        @property
        def display_name(self) -> str:
            return "Model Forge (local)"

        def is_available(self) -> bool:
            return True

        def generate(self, prompt: str, **kwargs):
            text = (prompt or "").strip()
            aspect = str(kwargs.get("aspect_ratio") or VID_DEFAULT_ASPECT)
            base = _read_media_setting(
                services,
                "model-forge-video",
                "base_url",
                "MODEL_FORGE_VIDEO_BASE_URL",
            )
            if not base:
                return vid_error(
                    error=(
                        "no video endpoint configured — open Model Forge "
                        "and set a video engine or ComfyUI URL"
                    ),
                    error_type="missing_credentials",
                    provider=self.name,
                    prompt=text,
                    aspect_ratio=aspect,
                )
            model_id = str(
                kwargs.get("model")
                or _read_media_setting(
                    services, "model-forge-video", "default_model", ""
                )
                or ""
            )
            image_url = str(kwargs.get("image_url") or "")
            media_dir = None
            try:
                media_dir = services.media_dir("videos")
            except Exception:  # noqa: BLE001
                media_dir = None
            if mp.detect_media_protocol(base, kind="video") == "comfyui":
                res = mp.run_comfyui_media(
                    base,
                    text,
                    kind="video",
                    model=model_id,
                    aspect_ratio=aspect,
                    duration=kwargs.get("duration"),
                    image_url=image_url,
                )
                if not res.get("ok"):
                    return vid_error(
                        error=str(res.get("error")),
                        error_type="api_error",
                        provider=self.name,
                        prompt=text,
                        aspect_ratio=aspect,
                    )
                saved = str(
                    sdk_runtime.save_video_bytes(
                        res["bytes"],
                        extension=res.get("ext") or "mp4",
                        media_dir=media_dir,
                    )
                )
                return vid_success(
                    video=saved,
                    model=str(res.get("model") or ""),
                    prompt=text,
                    modality="image" if image_url else "text",
                    aspect_ratio=aspect,
                    duration=0,
                    provider=self.name,
                )
            try:
                out = mp.openai_generate_video_stdlib(
                    base,
                    text,
                    model=model_id,
                    image_url=image_url,
                    aspect_ratio=aspect,
                    duration=kwargs.get("duration"),
                )
                saved = str(
                    sdk_runtime.save_video_bytes(
                        out["bytes"],
                        extension=out.get("ext") or "mp4",
                        media_dir=media_dir,
                    )
                )
                return vid_success(
                    video=saved,
                    model=str(out.get("model") or model_id),
                    prompt=text,
                    modality="image" if image_url else "text",
                    aspect_ratio=aspect,
                    duration=0,
                    provider=self.name,
                )
            except Exception as exc:  # noqa: BLE001
                return vid_error(
                    error=f"model-forge video generation failed: {exc}",
                    error_type="api_error",
                    provider=self.name,
                    prompt=text,
                    aspect_ratio=aspect,
                )

    return _UnifiedVideoProvider()


plugin.provider(_build_image_provider)
plugin.provider(_build_video_provider)

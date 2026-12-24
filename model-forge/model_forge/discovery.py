"""Live model discovery: fresh HuggingFace results beside the curated catalog.

The registry (registry.py) is a hand-maintained snapshot; this module adds a
freshness layer on top: it queries the public HuggingFace REST API for the
newest models in each modality's pipeline lane, sorted by last-modified date,
so browse can surface bleeding-edge releases alongside the curated entries.

Constraints honored here: stdlib only (urllib), answers cached on disk for
TTL_S seconds under plugin_data_dir("model-forge")/cache, and everything
fails SOFT — no network, no plugin storage, or a malformed API response just
yields ``live_discovery: "unavailable"`` and callers keep the curated catalog.

The HTTP fetch is injectable (``fetch=`` parameter, or the module-level
``fetch_json``) so tests never touch the network.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HF_API = "https://huggingface.co/api/models"
HTTP_TIMEOUT_S = 5.0
TTL_S = 3600  # one hour
DEFAULT_LIMIT = 8

OPENEVALS_LEADERBOARD_BASE = (
    "https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/resolve/main/"
)
OPENEVALS_HTTP_TIMEOUT_S = 10.0
OPENEVALS_TTL_S = 6 * 3600  # six hours
OPENEVALS_DEFAULT_LIMIT = 10
OPENEVALS_SOURCE = "OpenEvals/local-llm-leaderboard (agentic coding)"

# modality -> HF pipeline_tag lanes probed against the live API
# (GET /api/models?pipeline_tag=<tag> — `filter=<tag>` returns the same rows).
# Tags that return nothing today simply produce an honest empty lane.
MODALITY_TAGS: dict[str, tuple[str, ...]] = {
    "chat": ("text-generation",),
    "vision": ("image-text-to-text",),
    "ocr": ("image-to-text", "document-question-answering"),
    "image": ("text-to-image",),
    "image_edit": ("image-to-image",),
    "video": ("text-to-video", "image-to-video"),
    "3d": ("text-to-3d", "image-to-3d"),
    # HF has no text-to-music / text-to-sfx pipeline tags; both live under
    # text-to-audio (MusicGen, AudioGen, Stable Audio are all tagged that).
    "music": ("text-to-audio",),
    "sfx": ("text-to-audio",),
    "voice_clone": ("text-to-speech",),
    # honest empty lane, mirroring the registry's world-model stub slot
    "world_model": ("world-model",),
}


def search_url(pipeline_tag: str = "", limit: int = DEFAULT_LIMIT,
               query: str = "") -> str:
    """The freshness/search query: newest-first by last-modified when no
    keyword query is given, or most-downloaded first when searching by keyword
    so official releases surface before obscure fine-tunes."""
    q = str(query or "").strip()
    params = {
        "sort": "downloads" if q else "lastModified",
        "direction": "-1",
        "limit": str(limit),
    }
    if pipeline_tag:
        params["pipeline_tag"] = pipeline_tag
    if q:
        params["search"] = q
    return HF_API + "?" + urllib.parse.urlencode(params)


def fetch_json(url: str, timeout: float = HTTP_TIMEOUT_S):
    """GET url and parse JSON (stdlib urllib). Raises on any network/parse
    error — callers treat exceptions as 'live discovery unavailable'."""
    req = urllib.request.Request(url, headers={"User-Agent": "model-forge"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _infer_engine_hint(mid: str, pipeline_tag: str, tags: list[str] | tuple[str, ...]) -> str:
    """Heuristic engine hint for a live HuggingFace model row."""
    lower_id = mid.lower()
    lower_tags = {str(t).lower() for t in (tags or ()) if t}
    is_gguf = "gguf" in lower_id or "gguf" in lower_tags
    if pipeline_tag in ("text-to-image", "image-to-image", "text-to-video",
                        "image-to-video", "text-to-3d", "image-to-3d"):
        return "comfyui"
    if not is_gguf and (
        "diffusers" in lower_tags
        or any(tok in lower_id for tok in ("flux", "sdxl", "comfy", "wan2", "ltx-video"))
    ):
        return "comfyui"
    if is_gguf:
        moe_tokens = ("moe", "deepseek", "mixtral", "qwen3-235b", "qwen3-30b-a3b",
                      "235b", "671b", "405b", "120b")
        if any(tok in lower_id for tok in moe_tokens) or "moe" in lower_tags:
            return "strata"
        return "llamacpp"
    return "vllm"


def _row(item: dict) -> dict:
    """Normalize one HF API model row to the fresh-result shape."""
    mid = str(item.get("id") or item.get("modelId") or "")
    raw_ts = str(
        item.get("lastModified")
        or item.get("last_modified")
        or item.get("createdAt")
        or ""
    ).strip()
    last_modified = raw_ts[:10] if raw_ts else ""  # YYYY-MM-DD
    try:
        downloads = int(item.get("downloads") or 0)
    except (TypeError, ValueError):
        downloads = 0
    pipeline_tag = str(item.get("pipeline_tag") or "")
    raw_tags = item.get("tags")
    tags = raw_tags if isinstance(raw_tags, list) else []
    engine_hint = _infer_engine_hint(mid, pipeline_tag, tags)
    return {
        "id": mid,
        "last_modified": last_modified,
        "downloads": downloads,
        "pipeline_tag": pipeline_tag,
        "url": "https://huggingface.co/" + mid,
        "status": "fresh",
        "engine_hint": engine_hint,
        "installable": True,
        "install_hint": (
            f'model_forge_install(model_id="{mid}", engine="{engine_hint}")'
            if mid else ""
        ),
        "fit_provenance": "heuristic",
    }


def _sort_rows(rows: list[dict]) -> list[dict]:
    """last-modified desc, undated rows last, id tiebreak for determinism."""
    return sorted(rows, key=lambda r: (r["last_modified"] != "",
                                       r["last_modified"], r["id"]),
                  reverse=True)


def _cache_file(cache_dir: Path, key: str) -> Path:
    safe = re.sub(r"[^a-z0-9_-]", "_", key.lower())
    return cache_dir / ("hf_" + safe + ".json")


def _cache_dir() -> Path:
    from plugins.plugin_storage import plugin_data_dir
    return plugin_data_dir("model-forge") / "cache"


def _cache_read(cache_dir: Path | None, key: str, ttl: float,
                now: float) -> list[dict] | None:
    if cache_dir is None:
        return None
    try:
        blob = json.loads(_cache_file(cache_dir, key).read_text())
        if now - float(blob.get("fetched_at", 0)) >= ttl:
            return None  # expired
        rows = blob.get("results")
        return rows if isinstance(rows, list) else None
    except Exception:
        return None


def _cache_write(cache_dir: Path | None, key: str, rows: list[dict],
                 now: float) -> None:
    if cache_dir is None:
        return
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        _cache_file(cache_dir, key).write_text(
            json.dumps({"fetched_at": now, "results": rows}))
    except Exception:
        pass  # cache is an optimization, never a failure


def fresh_models(modality: str | None = None, *, limit: int = DEFAULT_LIMIT,
                 query: str = "", cache_dir: Path | None = None,
                 ttl: float = TTL_S, now: float | None = None,
                 fetch=None) -> dict:
    """Newest live HF models for a modality (or keyword search when ``query``
    is provided).

    Returns {"live_discovery": "ok"|"unavailable", "models": [row, ...],
    "error": str} where each row is {id, last_modified, downloads,
    pipeline_tag, url, status:"fresh"} — unvetted live results, deliberately
    distinct from curated registry entries. Cached per modality/query for
    ``ttl`` seconds under ``cache_dir`` (default: the plugin data dir); every
    failure degrades to ``unavailable`` so the curated catalog stays
    authoritative.
    """
    fetch = fetch or fetch_json
    now = time.time() if now is None else now
    q = str(query or "").strip()
    key = (modality or "all") + (f"_q_{q}" if q else "")
    try:
        cdir = Path(cache_dir) if cache_dir is not None else _cache_dir()
    except Exception:
        cdir = None
    cached = _cache_read(cdir, key, ttl, now)
    if cached is not None:
        rows_out = (sorted(cached, key=lambda r: (int(r.get("downloads") or 0),
                                                  r.get("id", "")),
                           reverse=True) if q else _sort_rows(cached))
        return {"live_discovery": "ok", "models": rows_out, "error": ""}
    try:
        tags = MODALITY_TAGS.get(modality, ()) if modality else ()
        rows: list[dict] = []
        seen: set[str] = set()
        for tag in (tags or ("",)):
            data = fetch(search_url(tag, limit, query=q))
            if not isinstance(data, list):
                raise ValueError(
                    f"unexpected HF response shape: {type(data).__name__}")
            for item in data:
                if not isinstance(item, dict):
                    continue
                row = _row(item)
                if row["id"] and row["id"] not in seen:
                    seen.add(row["id"])
                    rows.append(row)
        rows = (sorted(rows, key=lambda r: (int(r.get("downloads") or 0),
                                            r.get("id", "")),
                       reverse=True)[:limit]
                if q else _sort_rows(rows)[:limit])
        _cache_write(cdir, key, rows, now)
        return {"live_discovery": "ok", "models": rows, "error": ""}
    except Exception as exc:  # noqa: BLE001 — fail-soft is the contract
        return {"live_discovery": "unavailable", "models": [],
                "error": f"{type(exc).__name__}: {exc}"}


# --- OpenEvals local-llm-leaderboard (agentic coding) -----------------------

def _num_or_none(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _leaderboard_engine_hint(engine: str, repo: str) -> str:
    low = (engine or "").strip().lower()
    if "llama" in low:
        return "llamacpp"
    if "vllm" in low:
        return "vllm"
    if "ollama" in low:
        return "ollama"
    if "sglang" in low:
        return "sglang"
    return _infer_engine_hint(repo, "text-generation", ())


def _extract_leaderboard_updated(index_data: dict) -> str:
    if not isinstance(index_data, dict):
        return ""
    meta = index_data.get("meta")
    if isinstance(meta, list):
        for item in meta:
            if isinstance(item, dict) and str(item.get("label") or "").strip().lower() == "updated":
                return str(item.get("value") or "").strip()
    elif isinstance(meta, dict) and meta.get("updated"):
        return str(meta.get("updated") or "").strip()
    if index_data.get("updated"):
        return str(index_data.get("updated") or "").strip()
    return ""


def _leaderboard_cache_file(cache_dir: Path) -> Path:
    return cache_dir / "openevals-leaderboard.json"


def _leaderboard_cache_read(cache_dir: Path | None, ttl: float,
                            now: float) -> tuple[list[dict], str] | None:
    if cache_dir is None:
        return None
    try:
        blob = json.loads(_leaderboard_cache_file(cache_dir).read_text())
        if now - float(blob.get("fetched_at", 0)) >= ttl:
            return None
        rows = blob.get("rows")
        updated = str(blob.get("updated") or "")
        return (rows, updated) if isinstance(rows, list) else None
    except Exception:
        return None


def _leaderboard_cache_write(cache_dir: Path | None, rows: list[dict],
                             updated: str, now: float) -> None:
    if cache_dir is None:
        return
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        _leaderboard_cache_file(cache_dir).write_text(
            json.dumps({"fetched_at": now, "updated": updated, "rows": rows})
        )
    except Exception:
        pass


def _join_openevals_rows(index_data: dict, results_data: dict,
                         tb21_data: dict) -> list[dict]:
    if not isinstance(index_data, dict):
        raise ValueError(f"unexpected index.json shape: {type(index_data).__name__}")
    index_rows = index_data.get("rows")
    if not isinstance(index_rows, list):
        raise ValueError("index.json missing 'rows' list")

    res_rows = results_data.get("rows") if isinstance(results_data, dict) else []
    tb_rows = tb21_data.get("rows") if isinstance(tb21_data, dict) else []

    results_by_model: dict[str, dict] = {}
    if isinstance(res_rows, list):
        for r in res_rows:
            if isinstance(r, dict) and r.get("model"):
                results_by_model[str(r["model"])] = r

    tb21_by_model: dict[str, dict] = {}
    if isinstance(tb_rows, list):
        for r in tb_rows:
            if isinstance(r, dict) and r.get("model"):
                tb21_by_model[str(r["model"])] = r

    best_by_key: dict[tuple[str, str], dict] = {}
    for row in index_rows:
        if not isinstance(row, dict):
            continue
        idx_score = _num_or_none(row.get("index"))
        if idx_score is None:
            continue
        model_name = str(row.get("model") or "").strip()
        deepswe_name = str(row.get("deepswe_model") or "").strip()
        r_row = (results_by_model.get(deepswe_name)
                 or results_by_model.get(model_name)
                 or {})
        t_row = (tb21_by_model.get(model_name)
                 or tb21_by_model.get(deepswe_name)
                 or {})

        repo = str(t_row.get("repo") or r_row.get("repo") or row.get("repo") or "").strip()
        if not repo:
            continue

        quant = str(r_row.get("quant") or t_row.get("quant") or row.get("quant") or "").strip()
        engine = str(r_row.get("engine") or t_row.get("engine") or row.get("engine") or "").strip()
        family = str(r_row.get("family") or t_row.get("family") or "").strip()
        base_model = str(r_row.get("base_model") or t_row.get("base_model") or "").strip()
        min_vram_gb = _num_or_none(
            r_row.get("min_vram_gb") if r_row.get("min_vram_gb") is not None
            else t_row.get("min_vram_gb") if t_row.get("min_vram_gb") is not None
            else row.get("min_vram_gb")
        )
        file_gb = _num_or_none(
            r_row.get("file_gb") if r_row.get("file_gb") is not None
            else t_row.get("file_gb") if t_row.get("file_gb") is not None
            else row.get("file_gb")
        )
        deepswe = _num_or_none(row.get("deepswe"))
        tb21 = _num_or_none(row.get("tb21"))
        eng_hint = _leaderboard_engine_hint(engine, repo)

        entry = {
            "model": model_name or repo,
            "index": idx_score,
            "deepswe": deepswe,
            "tb21": tb21,
            "min_vram_gb": min_vram_gb,
            "file_gb": file_gb,
            "quant": quant,
            "engine": engine,
            "repo": repo,
            "install_hint": f'model_forge_install(model_id="{repo}", engine="{eng_hint}")',
            "url": f"https://huggingface.co/{repo}",
            "status": "leaderboard",
            "_family": family,
            "_base_model": base_model,
        }
        dedup_key = (repo.lower(), quant.lower())
        prev = best_by_key.get(dedup_key)
        if prev is None or entry["index"] > prev["index"]:
            best_by_key[dedup_key] = entry

    ranked = sorted(
        best_by_key.values(),
        key=lambda r: (-float(r["index"]), str(r["model"]).lower()),
    )
    for i, item in enumerate(ranked, start=1):
        item["rank"] = i
    return ranked


def _public_leaderboard_row(row: dict) -> dict:
    return {
        "rank": row.get("rank"),
        "model": row.get("model", ""),
        "index": row.get("index"),
        "deepswe": row.get("deepswe"),
        "tb21": row.get("tb21"),
        "min_vram_gb": row.get("min_vram_gb"),
        "file_gb": row.get("file_gb"),
        "quant": row.get("quant", ""),
        "engine": row.get("engine", ""),
        "repo": row.get("repo", ""),
        "install_hint": row.get("install_hint", ""),
        "url": row.get("url", ""),
        "status": "leaderboard",
    }


def fetch_openevals_leaderboard(
    *,
    budget_gb: float | None = None,
    query: str = "",
    limit: int = OPENEVALS_DEFAULT_LIMIT,
    cache_dir: Path | None = None,
    ttl: float = OPENEVALS_TTL_S,
    now: float | None = None,
    fetch=None,
) -> dict:
    """Fetch, join, cache (6h TTL), and filter OpenEvals/local-llm-leaderboard.

    Fails soft to ``status: "unavailable"`` on any network or parse error so
    ``model_forge_browse`` is never broken.
    """
    now = time.time() if now is None else now
    try:
        cdir = Path(cache_dir) if cache_dir is not None else _cache_dir()
    except Exception:
        cdir = None

    cached = _leaderboard_cache_read(cdir, ttl, now)
    if cached is not None:
        all_rows, updated = cached
    else:
        try:
            def _do_fetch(url: str):
                if fetch is not None:
                    return fetch(url)
                return fetch_json(url, timeout=OPENEVALS_HTTP_TIMEOUT_S)

            index_data = _do_fetch(OPENEVALS_LEADERBOARD_BASE + "index.json")
            results_data = _do_fetch(OPENEVALS_LEADERBOARD_BASE + "results.json")
            tb21_data = _do_fetch(OPENEVALS_LEADERBOARD_BASE + "tb21.json")
            updated = _extract_leaderboard_updated(index_data)
            all_rows = _join_openevals_rows(index_data, results_data, tb21_data)
            _leaderboard_cache_write(cdir, all_rows, updated, now)
        except Exception as exc:  # noqa: BLE001 — fail-soft is the contract
            return {
                "status": "unavailable",
                "source": OPENEVALS_SOURCE,
                "updated": "",
                "rows": [],
                "error": f"{type(exc).__name__}: {exc}",
            }

    filtered = list(all_rows)
    if budget_gb is not None and budget_gb > 0:
        filtered = [
            r for r in filtered
            if r.get("min_vram_gb") is not None and float(r["min_vram_gb"]) <= float(budget_gb)
        ]

    q = str(query or "").strip().lower()
    if q:
        filtered = [
            r for r in filtered
            if any(
                q in str(r.get(k) or "").lower()
                for k in ("model", "_family", "_base_model", "repo", "quant", "engine")
            )
        ]

    if limit and limit > 0:
        filtered = filtered[:limit]

    return {
        "status": "ok",
        "source": OPENEVALS_SOURCE,
        "updated": updated,
        "rows": [_public_leaderboard_row(r) for r in filtered],
        "error": "",
    }

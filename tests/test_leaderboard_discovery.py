"""Tests for OpenEvals/local-llm-leaderboard discovery & browse integration."""

from __future__ import annotations

import json
import sys
import types
import urllib.error
from pathlib import Path

from model_forge import discovery

LEADERBOARD_ROW_KEYS = {
    "rank", "model", "index", "deepswe", "tb21", "min_vram_gb", "file_gb",
    "quant", "engine", "repo", "install_hint", "url", "status",
}


def _sample_payloads():
    index_json = {
        "meta": [
            {"label": "definition", "value": "50% DeepSWE + 50% TB2.1"},
            {"label": "updated", "value": "2026-12-24 01:34 UTC"},
        ],
        "rows": [
            {
                "model": "Muse-Glimmer-1.5-30B Q8_0 (llama.cpp, default)",
                "deepswe_model": "Muse Glimmer 1.5 Q8_0 (llama.cpp, default, Pi)",
                "index": 77.1,
                "deepswe": 72.0,
                "tb21": 82.2,
                "rank": 1,
            },
            {
                "model": "Muse-Glimmer-1.5-30B UD-Q4_K_XL (llama.cpp, default)",
                "deepswe_model": "Muse Glimmer 1.5 UD-Q4_K_XL (llama.cpp, default, Pi)",
                "index": 70.15,
                "deepswe": 66.4,
                "tb21": 73.9,
                "rank": 2,
            },
            {
                # Duplicate (repo, quant) with lower index — should be deduped out
                "model": "Muse-Glimmer-1.5-30B UD-Q4_K_XL (llama.cpp, alt)",
                "deepswe_model": "Muse Glimmer 1.5 UD-Q4_K_XL (llama.cpp, alt, Pi)",
                "index": 64.0,
                "deepswe": 60.0,
                "tb21": 68.0,
                "rank": 3,
            },
            {
                "model": "Qwen4-35B-A3B Q4_K_M (llama.cpp, default)",
                "deepswe_model": "Qwen4 Q4_K_M (llama.cpp, default, Pi)",
                "index": 68.5,
                "deepswe": 64.0,
                "tb21": 73.0,
                "rank": 4,
            },
            {
                # Missing index — should be dropped
                "model": "Broken-No-Index",
                "deepswe_model": "Broken-No-Index",
                "index": None,
            },
            {
                # Missing repo in all 3 files — should be dropped
                "model": "No-Repo-Model",
                "deepswe_model": "No-Repo-Model",
                "index": 80.0,
            },
        ],
    }
    results_json = {
        "rows": [
            {
                "model": "Muse Glimmer 1.5 Q8_0 (llama.cpp, default, Pi)",
                "family": "Muse Glimmer 1.5",
                "base_model": "Muse Glimmer 1.5",
                "quant": "Q8_0",
                "engine": "llama.cpp",
                "file_gb": 29.61,
                "min_vram_gb": 33.3,
            },
            {
                "model": "Muse Glimmer 1.5 UD-Q4_K_XL (llama.cpp, default, Pi)",
                "family": "Muse Glimmer 1.5",
                "base_model": "Muse Glimmer 1.5",
                "quant": "UD-Q4_K_XL",
                "engine": "llama.cpp",
                "file_gb": 15.69,
                "min_vram_gb": 20.0,
            },
            {
                "model": "Muse Glimmer 1.5 UD-Q4_K_XL (llama.cpp, alt, Pi)",
                "family": "Muse Glimmer 1.5",
                "base_model": "Muse Glimmer 1.5",
                "quant": "UD-Q4_K_XL",
                "engine": "llama.cpp",
                "file_gb": 15.69,
                "min_vram_gb": 20.0,
            },
            {
                "model": "Qwen4 Q4_K_M (llama.cpp, default, Pi)",
                "family": "Qwen4-35B-A3B",
                "base_model": "Qwen4-35B-A3B",
                "quant": "Q4_K_M",
                "engine": "llama.cpp",
                "file_gb": 19.5,
                "min_vram_gb": 23.0,
                "repo": "unsloth/Qwen4-35B-A3B-GGUF",
            },
        ],
    }
    tb21_json = {
        "rows": [
            {
                "model": "Muse-Glimmer-1.5-30B Q8_0 (llama.cpp, default)",
                "repo": "unsloth/Muse-Glimmer-1.5-30B-GGUF",
                "quant": "Q8_0",
                "engine": "llama.cpp",
            },
            {
                "model": "Muse-Glimmer-1.5-30B UD-Q4_K_XL (llama.cpp, default)",
                "repo": "unsloth/Muse-Glimmer-1.5-30B-GGUF",
                "quant": "UD-Q4_K_XL",
                "engine": "llama.cpp",
            },
            {
                "model": "Muse-Glimmer-1.5-30B UD-Q4_K_XL (llama.cpp, alt)",
                "repo": "unsloth/Muse-Glimmer-1.5-30B-GGUF",
                "quant": "UD-Q4_K_XL",
                "engine": "llama.cpp",
            },
        ],
    }
    return index_json, results_json, tb21_json


def _fake_leaderboard_fetch(payloads=None, exc=None):
    idx, res, tb = payloads if payloads is not None else _sample_payloads()
    calls = []

    def fetch(url, timeout=None):
        calls.append(url)
        if exc is not None:
            raise exc
        if url.endswith("index.json"):
            return json.loads(json.dumps(idx))
        if url.endswith("results.json"):
            return json.loads(json.dumps(res))
        if url.endswith("tb21.json"):
            return json.loads(json.dumps(tb))
        return []

    fetch.calls = calls
    return fetch


def test_join_dedupe_and_row_shape(tmp_path):
    fetch = _fake_leaderboard_fetch()
    out = discovery.fetch_openevals_leaderboard(cache_dir=tmp_path, fetch=fetch)
    assert out["status"] == "ok"
    assert out["source"] == discovery.OPENEVALS_SOURCE
    assert out["updated"] == "2026-12-24 01:34 UTC"
    assert len(fetch.calls) == 3

    rows = out["rows"]
    # 3 valid unique (repo, quant) rows; duplicate alt & missing-index/repo dropped
    assert len(rows) == 3
    assert [r["rank"] for r in rows] == [1, 2, 3]
    assert [r["index"] for r in rows] == [77.1, 70.15, 68.5]
    for r in rows:
        assert set(r.keys()) == LEADERBOARD_ROW_KEYS
        assert r["status"] == "leaderboard"
        assert r["url"].startswith("https://huggingface.co/")
        assert "model_forge_install(" in r["install_hint"]
    assert rows[0]["repo"] == "unsloth/Muse-Glimmer-1.5-30B-GGUF"
    assert rows[0]["min_vram_gb"] == 33.3
    assert rows[0]["file_gb"] == 29.61


def test_vram_budget_filtering(tmp_path):
    fetch = _fake_leaderboard_fetch()
    out = discovery.fetch_openevals_leaderboard(
        budget_gb=24.0, cache_dir=tmp_path, fetch=fetch
    )
    assert out["status"] == "ok"
    # 33.3 GB Q8_0 excluded; 20.0 GB and 23.0 GB kept
    assert len(out["rows"]) == 2
    assert all(r["min_vram_gb"] <= 24.0 for r in out["rows"])
    assert out["rows"][0]["quant"] == "UD-Q4_K_XL"
    assert out["rows"][1]["quant"] == "Q4_K_M"


def test_query_filtering_across_fields(tmp_path):
    fetch = _fake_leaderboard_fetch()
    # Match on base_model / family
    qwen = discovery.fetch_openevals_leaderboard(
        query="qwen4-35b", cache_dir=tmp_path, fetch=fetch
    )
    assert len(qwen["rows"]) == 1
    assert qwen["rows"][0]["repo"] == "unsloth/Qwen4-35B-A3B-GGUF"

    # Match on quant
    q8 = discovery.fetch_openevals_leaderboard(
        query="q8_0", cache_dir=tmp_path, fetch=fetch
    )
    assert len(q8["rows"]) == 1
    assert q8["rows"][0]["quant"] == "Q8_0"


def test_six_hour_cache_hit_and_expiry(tmp_path):
    fetch = _fake_leaderboard_fetch()
    t0 = 10000.0
    first = discovery.fetch_openevals_leaderboard(
        cache_dir=tmp_path, now=t0, fetch=fetch
    )
    assert len(fetch.calls) == 3
    assert (tmp_path / "openevals-leaderboard.json").is_file()

    # 5 hours later: still cached
    second = discovery.fetch_openevals_leaderboard(
        budget_gb=24.0, cache_dir=tmp_path, now=t0 + 5 * 3600, fetch=fetch
    )
    assert len(fetch.calls) == 3
    assert len(second["rows"]) == 2
    assert second["updated"] == first["updated"]

    # 6 hours later: expired, re-fetches
    third = discovery.fetch_openevals_leaderboard(
        cache_dir=tmp_path, now=t0 + 6 * 3600, fetch=fetch
    )
    assert len(fetch.calls) == 6
    assert third["status"] == "ok"


def test_schema_drift_missing_fields_defensive(tmp_path):
    idx = {"rows": [{"model": "Minimal", "index": 55.0, "repo": "org/minimal"}]}
    fetch = _fake_leaderboard_fetch(payloads=(idx, {}, {}))
    out = discovery.fetch_openevals_leaderboard(cache_dir=tmp_path, fetch=fetch)
    assert out["status"] == "ok"
    assert out["updated"] == ""
    assert len(out["rows"]) == 1
    row = out["rows"][0]
    assert row["repo"] == "org/minimal"
    assert row["min_vram_gb"] is None
    assert row["file_gb"] is None


def test_offline_failsoft(tmp_path):
    fetch = _fake_leaderboard_fetch(exc=urllib.error.URLError("offline"))
    out = discovery.fetch_openevals_leaderboard(cache_dir=tmp_path, fetch=fetch)
    assert out["status"] == "unavailable"
    assert out["rows"] == []
    assert "URLError" in out["error"]


def _stub_plugins(monkeypatch, data_dir: Path):
    plugins = types.ModuleType("plugins")
    storage = types.ModuleType("plugins.plugin_storage")
    storage.plugin_data_dir = lambda name: data_dir / name
    plugins.plugin_storage = storage
    monkeypatch.setitem(sys.modules, "plugins", plugins)
    monkeypatch.setitem(sys.modules, "plugins.plugin_storage", storage)


def _browse_env(tmp_path, monkeypatch, fetch):
    _stub_plugins(monkeypatch, tmp_path)
    from model_forge import tools
    from model_forge.targets import ComputeTarget, add_target, get_target
    add_target(
        ComputeTarget(
            id="gpu-box",
            label="GPU Box",
            kind="lan",
            base_url="http://gpu-box.example.com:8080",
            vram_gb=24.0,
            ram_gb=64.0,
        ),
        base_dir=tmp_path,
    )
    monkeypatch.setattr(tools, "get_target",
                        lambda tid: get_target(tid, base_dir=tmp_path))
    monkeypatch.setattr(discovery, "fetch_json", fetch)
    return tools


def test_browse_chat_populates_leaderboard(tmp_path, monkeypatch):
    fetch = _fake_leaderboard_fetch()
    tools = _browse_env(tmp_path, monkeypatch, fetch)
    out = json.loads(tools.model_forge_browse({"target": "gpu-box", "modality": "chat"}))
    assert out["leaderboard_status"] == "ok"
    assert out["leaderboard_source"] == discovery.OPENEVALS_SOURCE
    assert out["leaderboard_updated"] == "2026-12-24 01:34 UTC"
    assert len(out["leaderboard"]) == 2
    assert all(r["min_vram_gb"] <= 24.0 for r in out["leaderboard"])


def test_browse_non_chat_skips_leaderboard(tmp_path, monkeypatch):
    fetch = _fake_leaderboard_fetch()
    tools = _browse_env(tmp_path, monkeypatch, fetch)
    for mod in ("image", "video", "music"):
        out = json.loads(tools.model_forge_browse({"target": "gpu-box", "modality": mod}))
        assert out["leaderboard_status"] == "skipped"
        assert out["leaderboard"] == []


def test_browse_fresh_false_skips_leaderboard(tmp_path, monkeypatch):
    def no_network(url, timeout=None):
        raise AssertionError("network must not be touched when fresh=false")
    tools = _browse_env(tmp_path, monkeypatch, no_network)
    out = json.loads(tools.model_forge_browse({
        "target": "gpu-box", "modality": "chat", "fresh": False,
    }))
    assert out["leaderboard_status"] == "skipped"
    assert out["leaderboard"] == []

# Model Forge Dogfooding Report: Single-3090 Strata + Uncensored ComfyUI Swap (2026-12-08)

## 1. Hardware & Deployment Context

- **Host:** Proxmox VE (`192.168.1.127`) — kept strictly clean (zero host files written; deployments streamed via `tar` pipe through `pct exec 104`).
- **AI Container:** CT104 (`192.168.1.62`), exposed via `mf-facade.service` on `http://192.168.1.62:8080`.
- **GPU Topology:** Single **NVIDIA GeForce RTX 3090 (24 GB VRAM, GPU 0)** allocated to CT104. GPU 1 (`03:00.0`, RTX 3090) is passed through via `vfio-pci` to VM 203 (`gaming`) and remained untouched (`running`) throughout all tests.
- **Host Memory & Storage:** ~58 GiB usable RAM in CT104; `/mnt/models` on 541 GiB (527.89 GiB physical NVMe) volume (`116G` used, `399G` free).
- **Lanes Orchestrated on GPU 0 (mutually exclusive swap):**
  - **Chat lane:** `strata-server.service` (Strata v0.2.29) serving `SC117/Qwen4-35B-A3B-abliterated` (MoE, 35B total / 3B active).
  - **Generative lane:** `weights-broker-comfyui-1` (ComfyUI 0.44.0, re-pinned to GPU 0) serving:
    - `gen/qwen-image-2.1-uncensored` (Omni INT8 ConvRot + 4-step Turbo LoRA, direct PE-free `TextEncodeQwenImage21`)
    - `gen/z-image-turbo` (INT8 ConvRot + Qwen-3-4B text encoder, 8-step)
    - `gen/wan22-t2v` / `gen/wan22-i2v` (Wan 2.2 Rapid Mega AIO NSFW v12.2, automatic `--novram` flip in `comfy_args.conf`)

---

## 2. Measured End-to-End Live Results & Timings

All checks below ran from VM 200 against `http://192.168.1.62:8080` as a **single-attempt (zero client retries)** back-to-back swap chain after deploying the Phase 3 fixes:

| Step | Endpoint / Model | Action / Transition | Attempt | HTTP | Wall Time | Verified Output |
|---|---|---|---|---|---|---|
| (a) | `GET /v1/models` | Catalog check | 1 | 200 | 0.01 s | 22 entries; `SC117/Qwen4-35B-A3B-abliterated`, `gen/qwen-image-2.1-uncensored`, `gen/z-image-turbo`, `gen/wan22-t2v`, `gen/wan22-i2v` present; **0** stale `Qwen/Qwen3.8-27B-FP8` |
| (b) | `POST /v1/images/generations` (`gen/qwen-image-2.1-uncensored`) | Evict Strata → boot ComfyUI (image args) → 4-step PE-free T2I | 1 | 200 | 74.39 s | Valid 1024×1024 PNG asset URL |
| (c) | `POST /v1/images/generations` (`gen/z-image-turbo`) | Back-to-back ComfyUI image swap (cache `/free` + 8-step T2I) | 1 | 200 | 72.38 s | Valid 1024×1024 PNG asset URL |
| (d) | `POST /v1/videos` (`gen/wan22-t2v`) | Flip `comfy_args.conf` → `--novram`, restart ComfyUI, generate 3 s video | 1 | 200 | 165.06 s (0.00 s submit) | Completed; valid MP4 (`1,313,867` bytes, `ftyp` header) |
| (e) | `POST /v1/chat/completions` (`SC117/Qwen4-35B-A3B-abliterated`) | Stop ComfyUI → auto-restore Strata on GPU 0 → generate reply | 1 | 200 | 33.85 s | `content='SWAP_OK'` (steady-state Strata decode measured at **141.2 tok/s**) |

VM 203 (`gaming`) remained `running` with `03:00.0` bound to `vfio-pci` throughout.

---

## 3. Strengths to Embolden

1. **Single-GPU Swap Orchestration Works Reliably End-to-End:** `SystemdUnitLifecycle` + `DockerContainerLifecycle` + `FacadeService` cleanly evict Strata for ComfyUI, flip `comfy_args.conf` to `--novram` for 24 GB video generation, and auto-restore Strata on the next chat request without manual intervention.
2. **Stdlib-Only Injectable Architecture:** Both `ComfyWorkflowRunner` and `FacadeService` inject HTTP, sleep, clock, and lifecycle seams, enabling 929 fast unit tests (~2.8 s) that caught regressions immediately without binding ports or touching live GPUs.
3. **PE-Free Uncensored Workflow Bundling:** Shipping `qwen21_t2i_nope.json`, `z_image_turbo_t2i.json`, `wan22_rapid_t2v.json`, and `wan22_rapid_i2v.json` directly in `model_forge/workflows/` eliminates external ComfyUI graph drift and bypasses the `TextGenerate` refusal layer cleanly.
4. **Honest Fail-Closed Semantics:** Refusing remote `engine_install` execution (returning `action="run_on_target"`, `executed=False` with pinned SHA-256) and fail-soft `/health` probes prevent silent misconfiguration.

---

## 4. Pitfalls & Bugs Found and Fixed in This Pass

1. **No systemd lifecycle adapter for Strata (`broker.py`):** Previously only Docker/process lifecycles existed; added `SystemdUnitLifecycle` and `runtime_lifecycle_for(kind="systemd")` so `strata-server.service` participates in GPU 0 swap orchestration.
2. **Hardcoded dual-GPU topology & `Qwen/Qwen3.8-27B-FP8` chat lane (`facade.py`, `serve.py`):** Parameterized `llm_canonical_id`, `llm_served_id`, `chat_engine`, and single-GPU budget so CT104 runs Strata on GPU 0 cleanly.
3. **Missing uncensored ComfyUI 0.44.0 workflows & catalog entries (`workflows/__init__.py`, `facade.py`, `registry.py`):** Added bundled JSON graphs and catalog metadata for `qwen-image-2.1-uncensored`, `z-image-turbo`, `wan22-t2v`, and `wan22-i2v`.
4. **Remote video generation missing in `model_forge_generate_media` (`tools.py`, `media_providers.py`):** Added async `/v1/videos` submit + poll + `/content` download for remote LAN targets.
5. **Local-only `engine_install` silently targeting remote hosts (`tools.py`, `engines/strata.py`):** Added remote-target guard returning `run_on_target` instructions and pinned Strata `v0.2.29` with verified SHA-256.
6. **Bug A — `ComfyWorkflowRunner._submit` transient `URLError` / `Connection refused` flake (`engines/comfyui.py`):** Back-to-back gen requests and `--novram` restarts briefly refused port `18188` before nginx/ComfyUI answered 405/200, causing Attempt 1 failures. Added bounded `connect_retries=10` × `connect_retry_sleep_s=3.0` (27 s window) separate from the 405 cold-boot budget, catching `URLError`, `OSError`, and `http.client.HTTPException`.
7. **Bug B — Stale `Qwen/Qwen3.8-27B-FP8` advertised in `/v1/models` aliases (`facade.py`):** Even with `LLM_CANONICAL_ID="SC117/Qwen4-35B-A3B-abliterated"`, `DEFAULT_ALIASES` entries still emitted `alias_of: "Qwen/Qwen3.8-27B-FP8"`. Remapped chat-lane alias targets in `catalog()` and `handle_chat()` to `config.llm_canonical_id` when customized.
8. **Bug C — `models_loaded` silently truncated to 8 items (`engines/openai_compat.py`):** `served_models()` sliced `[:8]`, clipping `gen/h3-i2v`, `gen/h3-r2v`, `gen/wan22-t2v`, and `gen/wan22-i2v` from `model_forge_status`. Removed the cap on `models_loaded` while keeping `detail` concise (`first 8 (+N more)`).
9. **Bug #9 — `mf-facade` missing `GET /openapi.json` broke `route_exists()` and `model_forge_generate_media` (`facade.py`):** Invoking `model_forge_generate_media(modality="image", target="ai-lxc", model="gen/z-image-turbo", ...)` failed with `action: "route_missing"` because `route_exists()` probed `GET /openapi.json` (404), `GET /v1/images/generations` (404), and `POST /v1/images/generations {}` (404 `unknown gen model ''`). Added `GET /openapi.json` to `FacadeHandler.do_GET` returning an OpenAPI 3.1.0 manifest of all routes served by the facade, fixing `route_exists()` at Probe Step 1 without changing unknown-model 404 semantics.

All 9 fixes are covered by unit tests (`tests/test_single_gpu_upgrade.py`, `tests/test_comfyui_runner.py`; **930 passed**).

---

## 5. Remaining Architectural Weaknesses & Prioritized Improvement Roadmap

### P0 — High Priority
- **First-class `model-forge-facade` detection + live `/health` hardware/residency telemetry:** `openai-compatible` detection cannot distinguish a Model Forge facade from raw vLLM/Strata, and `targets.json` hardware budgets drift stale on remote targets. Expose GPU count, VRAM, RAM, and resident model on `/health` and add a dedicated `model_forge_facade` engine detector so `model_forge_broker(target=...)` always reads live capacity.
- **Dynamic/config-driven workflow registry:** Replace static hardcoded dicts in `workflows/__init__.py` and `facade.py` (`GEN_MODELS`, `MODELS_ADVERTISED`) with a directory/config-driven registry so adding or retiring a ComfyUI workflow does not require code edits across 4 files.

### P1 — Medium Priority
- **`model_forge_activate(facade=True)` stale-entry pruning:** When merging an existing `custom_providers` entry by `base_url`, prune removed models and stale `extra_body` keys instead of accumulating retired IDs.
- **Live HF `fresh` browse → install/pull bridge:** `fresh` browse results currently lack fit pricing, engine mapping, `last_modified`, and `model_forge_install` acceptance; bridge discovery directly into installable specs.
- **Remote target engine/model pull orchestration:** Provide an explicit remote-SSH or target-agent hook (or clean handoff) for pulling weights and installing engines on LAN targets rather than local-only `engine_install`.

### P2 — Nice to Have
- **Per-workflow `comfy_args.conf` overrides:** Support per-workflow args (not just global `image` vs `video`) for workflows with custom memory or attention flags.
- **Strata reasoning-token `max_tokens` awareness:** Surface or warn when low `max_tokens` budgets are consumed by reasoning tokens on thinking-enabled abliterated models.
- **ComfyUI image `/opt/ai-dock/etc/environment.sh` GPU-pin defense:** Guard against container images baking `CUDA_VISIBLE_DEVICES` into `/opt/ai-dock/etc/environment.sh` and overriding Docker GPU pins.
- **In-session plugin reload / version skew visibility:** Expose loaded plugin commit/version hash in `model_forge_status` so live Hermes sessions can detect when on-disk plugin code is newer than the in-memory host.

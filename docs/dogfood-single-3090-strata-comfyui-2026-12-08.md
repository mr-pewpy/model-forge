# Model Forge Dogfooding Report: Single-3090 Strata + Uncensored ComfyUI Swap (2026-12-08)

## 1. Hardware & Deployment Context

- **Host:** Proxmox VE (`<hypervisor>`) — kept strictly clean (zero host files written; deployments streamed via `tar` pipe into `<ai-host>`).
- **AI Container:** `<ai-host>`, exposed via `mf-facade.service` on `http://<lan-host>:8080`.
- **GPU Topology:** Single **NVIDIA GeForce RTX 3090 (24 GB VRAM, GPU 0)** allocated to `<ai-host>`. GPU 1 (`03:00.0`, RTX 3090) is passed through via `vfio-pci` to `<gaming-vm>` and remained untouched (`running`) throughout all tests.
- **Host Memory & Storage:** ~58 GiB usable RAM in `<ai-host>` (96 GB host RAM); `/mnt/models` on 541 GiB (527.89 GiB physical NVMe) volume (`116G` used, `399G` free).
- **Lanes Orchestrated on GPU 0 (mutually exclusive swap):**
  - **Chat lane:** `strata-server.service` (Strata v0.2.29) serving `SC117/Qwen4-35B-A3B-abliterated` (MoE, 35B total / 3B active).
  - **Generative lane:** `weights-broker-comfyui-1` (ComfyUI 0.44.0, re-pinned to GPU 0) serving:
    - `gen/qwen-image-2.1-uncensored` (Omni INT8 ConvRot + 4-step Turbo LoRA, direct PE-free `TextEncodeQwenImage21`)
    - `gen/z-image-turbo` (INT8 ConvRot + Qwen-3-4B text encoder, 8-step)
    - `gen/wan22-t2v` / `gen/wan22-i2v` (Wan 2.2 Rapid Mega AIO NSFW v12.2, automatic `--novram` flip in `comfy_args.conf`)

---

## 2. Measured End-to-End Live Results & Timings

All checks below ran from `<controller-host>` against `http://<lan-host>:8080` as a **single-attempt (zero client retries)** back-to-back swap chain after deploying the Phase 3 fixes:

| Step | Endpoint / Model | Action / Transition | Attempt | HTTP | Wall Time | Verified Output |
|---|---|---|---|---|---|---|
| (a) | `GET /v1/models` | Catalog check | 1 | 200 | 0.01 s | 22 entries; `SC117/Qwen4-35B-A3B-abliterated`, `gen/qwen-image-2.1-uncensored`, `gen/z-image-turbo`, `gen/wan22-t2v`, `gen/wan22-i2v` present; **0** stale `Qwen/Qwen3.8-27B-FP8` |
| (b) | `POST /v1/images/generations` (`gen/qwen-image-2.1-uncensored`) | Evict Strata → boot ComfyUI (image args) → 4-step PE-free T2I | 1 | 200 | 74.39 s | Valid 1024×1024 PNG asset URL |
| (c) | `POST /v1/images/generations` (`gen/z-image-turbo`) | Back-to-back ComfyUI image swap (cache `/free` + 8-step T2I) | 1 | 200 | 72.38 s | Valid 1024×1024 PNG asset URL |
| (d) | `POST /v1/videos` (`gen/wan22-t2v`) | Flip `comfy_args.conf` → `--novram`, restart ComfyUI, generate 3 s video | 1 | 200 | 165.06 s (0.00 s submit) | Completed; valid MP4 (`1,313,867` bytes, `ftyp` header) |
| (e) | `POST /v1/chat/completions` (`SC117/Qwen4-35B-A3B-abliterated`) | Stop ComfyUI → auto-restore Strata on GPU 0 → generate reply | 1 | 200 | 33.85 s | `content='SWAP_OK'` (steady-state Strata decode measured at **141.2 tok/s**) |

`<gaming-vm>` remained `running` with `03:00.0` bound to `vfio-pci` throughout.

---

## 3. Strengths to Embolden

1. **Single-GPU Swap Orchestration Works Reliably End-to-End:** `SystemdUnitLifecycle` + `DockerContainerLifecycle` + `FacadeService` cleanly evict Strata for ComfyUI, flip `comfy_args.conf` to `--novram` for 24 GB video generation, and auto-restore Strata on the next chat request without manual intervention.
2. **Stdlib-Only Injectable Architecture:** Both `ComfyWorkflowRunner` and `FacadeService` inject HTTP, sleep, clock, and lifecycle seams, enabling 958 fast unit tests (~3.3 s) that catch regressions immediately without binding ports or touching live GPUs.
3. **PE-Free Uncensored Workflow Bundling:** Shipping `qwen21_t2i_nope.json`, `z_image_turbo_t2i.json`, `wan22_rapid_t2v.json`, and `wan22_rapid_i2v.json` directly in `model_forge/workflows/` eliminates external ComfyUI graph drift and bypasses the `TextGenerate` refusal layer cleanly.
4. **Honest Fail-Closed Semantics:** Refusing unapproved remote `engine_install` execution (returning `action="run_on_target"`, `executed=False` with pinned SHA-256) and fail-soft `/health` probes prevent silent misconfiguration.

---

## 4. Pitfalls & Bugs Found and Fixed in Phase 3

1. **No systemd lifecycle adapter for Strata (`broker.py`):** Added `SystemdUnitLifecycle` and `runtime_lifecycle_for(kind="systemd")` so `strata-server.service` participates in GPU 0 swap orchestration.
2. **Hardcoded dual-GPU topology & `Qwen/Qwen3.8-27B-FP8` chat lane (`facade.py`, `serve.py`):** Parameterized `llm_canonical_id`, `llm_served_id`, `chat_engine`, and single-GPU budget so `<ai-host>` runs Strata on GPU 0 cleanly.
3. **Missing uncensored ComfyUI 0.44.0 workflows & catalog entries (`workflows/__init__.py`, `facade.py`, `registry.py`):** Added bundled JSON graphs and catalog metadata for `qwen-image-2.1-uncensored`, `z-image-turbo`, `wan22-t2v`, and `wan22-i2v`.
4. **Remote video generation missing in `model_forge_generate_media` (`tools.py`, `media_providers.py`):** Added async `/v1/videos` submit + poll + `/content` download for remote LAN targets.
5. **Local-only `engine_install` silently targeting remote hosts (`tools.py`, `engines/strata.py`):** Added remote-target guard returning `run_on_target` instructions and pinned Strata `v0.2.29` with verified SHA-256.
6. **Bug A — `ComfyWorkflowRunner._submit` transient `URLError` / `Connection refused` flake (`engines/comfyui.py`):** Added bounded `connect_retries=10` × `connect_retry_sleep_s=3.0` (27 s window) separate from the 405 cold-boot budget, catching `URLError`, `OSError`, and `http.client.HTTPException`.
7. **Bug B — Stale `Qwen/Qwen3.8-27B-FP8` advertised in `/v1/models` aliases (`facade.py`):** Remapped chat-lane alias targets in `catalog()` and `handle_chat()` to `config.llm_canonical_id` when customized.
8. **Bug C — `models_loaded` silently truncated to 8 items (`engines/openai_compat.py`):** Removed the cap on `models_loaded` while keeping `detail` concise (`first 8 (+N more)`).
9. **Bug #9 — `mf-facade` missing `GET /openapi.json` broke `route_exists()` and `model_forge_generate_media` (`facade.py`):** Added `GET /openapi.json` to `FacadeHandler.do_GET` returning an OpenAPI 3.1.0 manifest of all routes served by the facade.

---

## 5. v2.1.0 Follow-Up: P0–P2 & Finding #10 Implemented & Live-Verified

Every item from the initial architectural roadmap plus Finding #10 was implemented in **v2.1.0**, unit-tested, and live-verified against `<ai-host>` (`http://<lan-host>:8080`):

- **P0.1 — First-class `model-forge-facade` detection + live `/health` hardware/residency telemetry (`facade.py`, `engines/facade.py`, `tools.py`):**
  - `GET /health` exposes `facade.identity == "model-forge-facade"`, live `nvidia-smi` GPU/VRAM + `/proc/meminfo` RAM, and live residency (`active_lane`, `resident`, `booked_now_gb`, `machine_vram_gb`).
  - `model_forge_status` detects `model-forge-facade` (suppressing generic `openai-compatible`), `model_forge_storage(action="resources")` and `model_forge_broker(action="status")` populate live VRAM/RAM/residents from `/health`, `model_forge_browse` expands facade-backed engines (`strata`, `comfyui`) with live hardware budgets, and `model_forge_activate` (chat/image/video, `facade=True`) accepts `model-forge-facade`.
  - **Live verified:** `GET /health` reported `1` GPU (`NVIDIA GeForce RTX 3090`, `24.0 GB` VRAM, `22.93 GB` used, `96.0 GB` RAM) and resident `SC117/Qwen4-35B-A3B-abliterated` (`23.5 GB` booked); `storage(resources)` returned `status: "ok"`, `broker(status)` returned `nominal_gb: 24.0` & `facade_mode: "chat"`, `browse` reported `4/4` image and `3/6` chat models with `engine_available: True`, and `activate` succeeded for `chat`, `image` (`gen/z-image-turbo`), and `video` (`gen/wan22-t2v`).
- **P0.2 — Dynamic/config-driven workflow registry (`workflows/__init__.py`, `facade.py`):** Added `load_workflows()` with `WORKFLOWS_DIR` / `WORKFLOWS_MANIFEST` support.
- **P1.1 — `model_forge_activate(facade=True)` stale-entry pruning (`tools.py`):** Prunes retired model IDs when refreshing an existing `custom_providers` entry from `/v1/models`.
- **P1.2 — Live HF `fresh` browse → install/pull bridge (`discovery.py`, `pull.py`, `tools.py`):** Added `last_modified`, heuristic `engine_hint`, `installable: True`, and `owner/repo` install bridge. Live verified on `query="Qwen4-35B-A3B"` (`8` fresh results, `last_modified: "2026-12-03"`, `engine_hint: "llamacpp"`, `installable: True`).
- **P1.3 — Remote target SSH handoff (`targets.py`, `tools.py`):** Added `ssh_host` + `remote_handoff` + approval-gated remote SSH install.
- **P2.1 — Per-workflow `comfy_args` overrides (`workflows/__init__.py`, `facade.py`):** Workflows can declare custom `comfy_args` overrides beyond global `image`/`video`.
- **P2.2 — Reasoning-token `max_tokens` awareness (`facade.py`):** Added `MIN_REASONING_MAX_TOKENS` and `X-Model-Forge-Warning: reasoning-exhausted-max-tokens` header + `/health` `warnings.reasoning_truncated_count`. Live verified: `max_tokens: 4` returned `X-Model-Forge-Warning: reasoning-exhausted-max-tokens` (`reasoning_truncated_count: 1`), while `max_tokens: 512` returned HTTP 200 `READY` (`132.6 tok/s`).
- **P2.3 — ComfyUI `/opt/ai-dock/etc/environment.sh` GPU-pin defense (`broker.py`, `facade.py`):** Added `expected_gpu_device` / `verify_gpu_env_guard()` and configured `"GEN_GPU_DEVICE": "0"` on `<ai-host>`.
- **P2.4 — In-session plugin version skew visibility (`__init__.py`, `tools.py`):** `model_forge_status` exposes `plugin_version` (`version: "2.1.0"`, `loaded_hash`, `disk_hash`, `stale_in_memory: False`).
- **Finding #10 — Settings-declared `targets_json` editing/removal (`targets.py`):** Uses blessed `hermes_cli.config` helpers to edit/remove settings-declared targets cleanly.

**Final Verification:** **958 passed** (`pytest -q`), **5/5** `hermes plugins validate`, **3/3** desktop JS smoke checks.

---

## 6. v2.1.1 Follow-Up: Live Model Picker Accuracy & Weight-Presence Filtering

- **Fix #1 — Weight-presence filtering + modality tags + legacy alias toggle (`workflows/__init__.py`, `facade.py`, `serve.py`):**
  - Added `workflow_weights_present(wf_cfg, models_dir)` scanning ComfyUI loader nodes against `COMFY_MODELS_DIR` (following symlinks, requiring `size > 0`).
  - Every `/v1/models` row now carries an explicit `modality` (`"chat"`, `"image"`, or `"video"`). When `COMFY_MODELS_DIR` is configured, workflows with missing weights (and their aliases) are omitted from `/v1/models` and reported under `/health`'s `facade.available_workflows` / `facade.unavailable_workflows`.
  - Added `ADVERTISE_LEGACY_ALIASES` (`bool`, default `True`); setting `false` advertises only canonical on-disk models.
- **Fix #2 — Live `picker_catalog(force_refresh)` + chat-only filtering (`model-forge-providers/__init__.py`):**
  - `_probe_served_models()` strips trailing `/v1` before probing `/v1/models` and filters out `gen/*`, `ocr/*`, and non-chat modalities.
  - `ModelForgeCatalogProfile` and `strata`/`maya` profiles expose `relay_aware_catalog=True` and live 30 s-cached `picker_catalog(force_refresh)` returning ONLY live chat-capable model IDs when an endpoint answers (falling back to `fallback_models` only when unreachable).
- **Fix #3 — Chat-only filtering + legacy `providers:` sync (`tools.py`):**
  - `model_forge_activate(facade=True)` filters `custom_providers[].models` to chat-capable models only and syncs matching legacy `providers:` entries (e.g., `providers.vllm`), pruning retired models and stale `extra_body.chat_template_kwargs`.

**v2.1.1 Verification:** **963 passed** (`pytest -q`), **5/5** `hermes plugins validate`, **3/3** desktop JS smoke checks; live `/v1/models` advertises only the 5 on-disk models (`1` chat + `4` gen) with accurate `modality`, and `provider_model_ids("model-forge", force_refresh=True)` returns `['SC117/Qwen4-35B-A3B-abliterated']`.

---

## 7. v2.1.2 Follow-Up: Finding #11 — `context_length` & `supports_vision` Propagation (1M Context)

- **Root cause found via live session audit:** Without an explicit `context_length` on custom model entries in Hermes `config.yaml`, Hermes falls back to 256K tokens, preventing proactive compaction from firing before a smaller local context window and letting summaries bloat across compactions.
- **Facade metadata forwarding (`facade.py`, `serve.py`):**
  - Added `CHAT_CONTEXT_LENGTH` (`chat_context_length`) fallback and a fail-soft 30 s-cached `_probe_llm_model_meta()` helper querying the chat backend's `/models` endpoint for `max_model_len` / `context_length` and `input_modalities`, retaining `_last_llm_meta` in memory across temporary backend evictions.
  - Chat rows in `/v1/models` now emit `max_model_len`, `context_length`, and `input_modalities`; `/health` emits `facade.chat_context_length`.
- **Activation metadata persistence (`tools.py`, `model-forge-providers/__init__.py`):**
  - `model_forge_activate(facade=True)` extracts `context_length` and `supports_vision: True` (omitted when unknown) from `/v1/models` and persists them onto both `custom_providers[].models` and synced legacy `providers.*` entries (upgrading empty `{}` entries while preserving user-set keys).
- **1M context on single RTX 3090 (`<ai-host>`):**
  - Verified `SC117/Qwen4-35B-A3B-abliterated` running at `max_model_len: 1048576` (`--kv int8 --kv-resident 32768 --rope-scaling yarn --rope-scale 4 --parallel 1`, `effort: low`): **146.9 tok/s** decode, **10.31 GiB** pinned RAM for full 1M K/V, leaving 61 GiB RAM available on `<ai-host>` and 32 GiB on `<hypervisor>`.

**v2.1.2 Verification:** **970 passed** (`pytest -q`), **5/5** `hermes plugins validate`, **3/3** desktop JS smoke checks.

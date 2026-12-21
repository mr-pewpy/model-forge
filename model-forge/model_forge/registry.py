"""Capability registry: modality -> engines -> models, with advisory hardware fit.

The registry is the plugin's manifest of what CAN run locally. Fit verdicts are
advisory estimates sized from published footprints; the engine that serves a
model does the authoritative memory sizing at launch. Core's managed llama.cpp
catalog (GGUF chat models, hardware-priced) is deliberately NOT duplicated here
— chat on llama.cpp defers to it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# Modalities, in demo-storyboard order.
MODALITIES: tuple[str, ...] = (
    "chat",
    "vision",
    "ocr",
    "image",
    "image_edit",
    "video",
    "3d",
    "music",
    "sfx",
    "voice_clone",
    "world_model",
)

MODALITY_LABELS: dict[str, str] = {
    "chat": "Chat / agent model",
    "vision": "Image understanding",
    "ocr": "Text extraction from images",
    "image": "Image generation",
    "image_edit": "Image editing / style transfer",
    "video": "Video generation (t2v / i2v)",
    "3d": "3D model generation (image to mesh)",
    "music": "Music generation",
    "sfx": "Sound effects",
    "voice_clone": "Voice / voice clone (TTS)",
    "world_model": "World simulation",
}

# Engine ids the registry may list but the plugin cannot run: entries with a
# "python" engine need a custom Python environment the plugin does not manage
# (no detector, no runner). Such engines never count as available and are
# never auto-selected for install — but the entries stay listed, honestly
# labeled, so the models remain discoverable.
PHANTOM_ENGINES: frozenset[str] = frozenset({"python"})
PHANTOM_ENGINE_NOTE = "custom Python environment the plugin does not manage"

# Every entry listing the "comfyui" engine carries this honest caveat: the
# plugin downloads ComfyUI model files and drives ComfyUI-native image/video
# generation through the workflow runner (3d/music/sfx ride a media gateway).
COMFYUI_LIMIT_NOTE = ("ComfyUI download works; image/video generation is "
                     "plugin-driven (the /prompt + /history workflow "
                     "runner); 3d/music/sfx ride a media gateway")

# Gated HuggingFace repos need license acceptance before any download.
GATED_REPO_NOTE = ("This is a gated repo: HF account + license acceptance "
                   "required.")


@dataclass(frozen=True)
class ModelEntry:
    id: str
    name: str
    modality: str
    engines: tuple[str, ...]        # engine ids that can serve it
    source: str                     # HF repo id or engine-native id
    size_gb: float = 0.0            # download size, approximate
    vram_gb_min: float = 0.0        # min VRAM for a comfortable run
    ram_gb_min: float = 0.0         # min system RAM where relevant
    engine_managed_fit: bool = False  # engine sizes itself (Strata/Maya style)
    status: str = "known"           # validated | known | stub
    note: str = ""
    engine_models: dict = field(default_factory=dict)  # engine id -> engine-native model id
    released: str = ""              # release date (YYYY-MM-DD) where known; "" = unknown
    runtime: dict | None = None     # how the engine runs: {"kind": "process" | "container", ...}

    def __post_init__(self):
        # Fail closed at parse: a malformed runtime shape is refused here, with
        # a clear error, rather than surfacing as a half-built lifecycle later.
        _validate_runtime(self.runtime, self.id)


_RUNTIME_KINDS: tuple[str, ...] = ("process", "container", "systemd")


def _validate_runtime(runtime, entry_id="?"):
    """Validate an entry's optional ``runtime`` dict, failing closed.

    Shape: ``{"kind": "process" | "container" | "systemd", "name": str,
    "health_url": str, "boot_budget_s": number > 0, "gpu_count": int >= 1}``.
    A container/systemd runtime must name the container/unit and its health URL
    and carry a positive cold-boot budget — the lifecycle cannot boot without
    them, so a missing or malformed shape is refused HERE at parse with a clear
    error, never patched with a guessed default. Used by ``ModelEntry.__post_init__``.
    """
    if runtime is None:
        return
    if not isinstance(runtime, dict):
        raise ValueError(
            f"registry entry {entry_id!r}: runtime must be a dict, got "
            f"{type(runtime).__name__}")
    kind = runtime.get("kind")
    if kind not in _RUNTIME_KINDS:
        raise ValueError(
            f"registry entry {entry_id!r}: runtime.kind must be one of "
            f"{_RUNTIME_KINDS}, got {kind!r}")
    if kind in ("container", "systemd"):
        for key in ("name", "health_url"):
            value = runtime.get(key)
            if not (isinstance(value, str) and value.strip()):
                raise ValueError(
                    f"registry entry {entry_id!r}: runtime kind {kind!r} "
                    f"requires a non-empty {key!r} (got {value!r})")
        if "boot_budget_s" not in runtime:
            raise ValueError(
                f"registry entry {entry_id!r}: runtime kind {kind!r} "
                f"requires a positive boot_budget_s (the cold-boot budget the "
                f"caller passes — never guessed)")
    if "boot_budget_s" in runtime:
        raw = runtime["boot_budget_s"]
        if isinstance(raw, bool):
            raise ValueError(
                f"registry entry {entry_id!r}: runtime.boot_budget_s must be a "
                f"number > 0 (got {raw!r} — a bool is not a budget)")
        try:
            budget = float(raw)
        except (TypeError, ValueError):
            budget = None
        if budget is None or not math.isfinite(budget) or budget <= 0.0:
            raise ValueError(
                f"registry entry {entry_id!r}: runtime.boot_budget_s must be a "
                f"number > 0 (got {raw!r})")
    if "gpu_count" in runtime:
        g = runtime["gpu_count"]
        if isinstance(g, bool) or not isinstance(g, int) or g < 1:
            raise ValueError(
                f"registry entry {entry_id!r}: runtime.gpu_count must be an "
                f"int >= 1 (got {g!r})")


@dataclass(frozen=True)
class HardwareProfile:
    gpus: tuple[dict, ...] = ()
    total_vram_gb: float = 0.0
    ram_gb: float = 0.0
    platform: str = "unknown"

    @property
    def budget_gb(self) -> float:
        """Advisory pool: VRAM plus the RAM an engine may stream weights from."""
        return self.total_vram_gb + max(0.0, self.ram_gb - 8.0)


MODELS: tuple[ModelEntry, ...] = (
    # --- chat (llama.cpp GGUFs defer to core's Local Models catalog) ---
    ModelEntry(
        id="core-gguf-catalog",
        name="Hermes core GGUF catalog",
        modality="chat",
        engines=("llamacpp",),
        source="hermes:local-models",
        engine_managed_fit=True,
        status="validated",
        note="Use the built-in Local Models pane — core prices GGUFs for this machine.",
    ),
    ModelEntry(
        id="qwen3.8-flash-next",
        name="Qwen3.8 Flash Next (125B MoE)",
        modality="chat",
        engines=("strata", "maya"),
        source="unsloth/Qwen3.8-Flash-Next-GGUF",
        size_gb=66.0,
        ram_gb_min=64.0,
        engine_managed_fit=True,
        status="known",
        note="Strata streams experts RAM->GPU; 12 GB VRAM cards work as hot cache.",
    ),
    ModelEntry(
        id="deepseek-v4.1-flash",
        name="DeepSeek-V4.1-Flash-1017 (748B MoE)",
        modality="chat",
        engines=("strata", "maya"),
        source="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        size_gb=277.0,
        ram_gb_min=64.0,
        engine_managed_fit=True,
        status="known",
        note="Maya tiers run it from 128 GB machines upward; Strata on PC/Mac.",
        engine_models={"maya": "deepseek-maya-s"},
    ),
    ModelEntry(
        id="minimax-m3.1-flash",
        name="MiniMax-M3.1-Flash (428B MoE)",
        modality="chat",
        engines=("maya",),
        source="MiniMaxAI/MiniMax-M3.1-Flash",
        size_gb=93.0,
        ram_gb_min=64.0,
        engine_managed_fit=True,
        status="known",
        note="Maya-XS fits a 128 GB machine; vision + thinking levels; "
             "MiniMax Community License (check commercial terms).",
        engine_models={"maya": "minimax-maya-xs"},
    ),
    ModelEntry(
        id="glm-5.3-flash",
        name="GLM-5.3 Flash (321B MoE)",
        modality="chat",
        engines=("maya",),
        source="zai-org/GLM-5.3-Flash",
        size_gb=73.0,
        ram_gb_min=64.0,
        engine_managed_fit=True,
        status="known",
        note="Maya tiers (XS..L) self-select from your memory pool; vision capable.",
        engine_models={"maya": "glm-maya-s"},
    ),
    ModelEntry(
        id="muse-glimmer-1.5-30b",
        name="Muse Glimmer 1.5 (30B)",
        modality="chat",
        engines=("llamacpp", "vllm"),
        source="meta-models/Muse-Glimmer-1.5-30B-GGUF",
        size_gb=15.0,
        vram_gb_min=18.0,
        status="known",
        note="Apache 2.0 dense 30B multimodal chat + vision, verified 1M context "
             "(q4_0 KV fits 1x and 2x 24GB GPUs with DFlash-2); official Meta QAD "
             "GGUF (INT4-Q4_K ~15 GB, Q8_0 ~28 GB); uncensored community GGUF "
             "variant also available.",
    ),
    ModelEntry(
        id="mistral-5-nano-95b-a7b",
        name="Mistral 5 Nano (95B-A7B MoE)",
        modality="chat",
        engines=("llamacpp", "vllm", "strata", "maya"),
        source="antirez/mistral-5-nano-gguf",
        size_gb=45.7,
        vram_gb_min=44.0,
        ram_gb_min=64.0,
        status="known",
        note="Mistral 5 Ecosystem Open-Weight License; 95.2B-A6.7B MoE multimodal "
             "chat + vision + tunable thinking/reasoning, 1M context; Project Maya, "
             "llama.cpp, and Strata support; verified GGUFs at "
             "antirez/mistral-5-nano-gguf (Q8_0-MXFP4-Q2_K 45.7 GiB, Q8_0-MXFP4 "
             "54.5 GiB, DwarfStar single-file vision layout) and "
             "grokked-it/Mistral-5-Nano-95B-A7B-Preview-GGUF (MXFP4-Q8_0 51.4 GiB "
             "+ 3.1 GiB mmproj); official base mistralai/Mistral-5-Nano-95B-A7B.",
    ),
    # --- vision / ocr ---
    ModelEntry(
        id="minicpm-v-4.6",
        name="MiniCPM-V 4.6",
        modality="vision",
        engines=("vllm",),
        source="openbmb/MiniCPM-V-4.6",
        size_gb=2.6,
        vram_gb_min=4.0,
        status="validated",
        note="Small vision sidecar; any OpenAI-compatible multimodal server works.",
    ),
    ModelEntry(
        id="deepseek-ocr-2",
        name="DeepSeek-OCR-2",
        modality="ocr",
        engines=("vllm",),
        source="deepseek-ai/DeepSeek-OCR-2",
        size_gb=6.8,
        vram_gb_min=10.0,
        status="validated",
        note="Max context 8192; needs trust-remote-code on vLLM.",
    ),
    # --- image / image edit ---
    ModelEntry(
        id="krea-2-turbo",
        name="Krea-2 Turbo",
        modality="image",
        engines=("comfyui",),
        source="Comfy-Org/Krea-2",
        size_gb=19.0,
        vram_gb_min=16.0,
        status="validated",
        note="Aesthetic/style-first default; 8-step turbo, cfg 1.0. "
             + COMFYUI_LIMIT_NOTE + ".",
    ),
    ModelEntry(
        id="qwen-image-2.1",
        name="Qwen-Image 2.1",
        modality="image",
        engines=("vllm", "comfyui"),
        source="Qwen/Qwen-Image-2.1",
        size_gb=25.0,
        vram_gb_min=20.0,
        status="validated",
        note="Native 2K, typography, RGBA transparency. vLLM form = vLLM-Omni "
             "(vllm serve <model> --omni). " + COMFYUI_LIMIT_NOTE + ".",
    ),
    ModelEntry(
        id="qwen-image-2.1-edit",
        name="Qwen-Image 2.1 Edit",
        modality="image_edit",
        engines=("vllm", "comfyui"),
        source="Qwen/Qwen-Image-2.1",
        size_gb=25.0,
        vram_gb_min=20.0,
        status="validated",
        note="Up to 4 reference images; ordinal <image1>.. phrase binding. "
             + COMFYUI_LIMIT_NOTE + ".",
    ),
    ModelEntry(
        id="flux-2-klein-4b",
        name="FLUX.2 Klein 4B (edit / outpaint)",
        modality="image_edit",
        engines=("sglang", "vllm", "comfyui"),
        source="black-forest-labs/FLUX.2-klein-4B",
        size_gb=4.0,
        vram_gb_min=8.0,
        status="validated",
        note="Apache-2.0, edit-native (image+mask inpainting/outpainting). "
             "SGLang Diffusion: sglang serve --tp-size N --num-gpus N; "
             "vLLM-Omni has a native FLUX.2-klein inpaint test. "
             + COMFYUI_LIMIT_NOTE + ".",
    ),
    # --- video ---
    ModelEntry(
        id="ltx-2.5",
        name="LTX-2.5 (t2v / i2v)",
        modality="video",
        engines=("comfyui",),
        source="Lightricks/LTX-2.5",
        size_gb=20.0,
        vram_gb_min=16.0,
        status="validated",
        note="i2v keeps subject identity; torch >= 2.7. "
             + COMFYUI_LIMIT_NOTE + ". " + GATED_REPO_NOTE,
    ),
    ModelEntry(
        id="minimax-h3",
        name="MiniMax H3 (image/video)",
        modality="video",
        engines=("comfyui",),
        source="Comfy-Org/MiniMax-H3",
        size_gb=25.0,
        vram_gb_min=20.0,
        status="known",
        note="i2v/t2v; 1024x576 @ 24fps fits 24 GB with --novram. "
             + COMFYUI_LIMIT_NOTE + ".",
    ),
    ModelEntry(
        id="qwen4-35b-a3b",
        name="Qwen4-35B-A3B (MoE, Strata)",
        modality="chat",
        engines=("strata", "vllm", "llama.cpp"),
        source="Qwen/Qwen4-35B-A3B",
        size_gb=20.0,
        vram_gb_min=20.0,
        status="known",
        note="35B-A3B MoE chat model; fits single 24 GB GPU via Strata MoE "
             "offloading or quantized GGUF.",
    ),
    ModelEntry(
        id="qwen-image-2.1-uncensored",
        name="Qwen-Image-2.1 Uncensored Omni (INT8 Turbo)",
        modality="image",
        engines=("comfyui",),
        source="chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
        size_gb=12.0,
        vram_gb_min=16.0,
        status="known",
        note="Uncensored INT8 ConvRot + 4-step Turbo LoRA; PE-free direct "
             "TextEncodeQwenImage21 workflow (4 steps, cfg 1). "
             + COMFYUI_LIMIT_NOTE + ".",
    ),
    ModelEntry(
        id="z-image-turbo",
        name="Z-Image-Turbo (INT8 ConvRot)",
        modality="image",
        engines=("comfyui",),
        source="Comfy-Org/z_image_turbo",
        size_gb=11.0,
        vram_gb_min=12.0,
        status="known",
        note="Apache-2.0; fast 8-step T2I with Qwen-3-4B text encoder "
             "(lumina2). Fits single 24 GB GPU comfortably. "
             + COMFYUI_LIMIT_NOTE + ".",
    ),
    ModelEntry(
        id="wan-2.2-rapid-aio",
        name="Wan 2.2 14B Rapid AIO (t2v / i2v)",
        modality="video",
        engines=("comfyui",),
        source="Phr00t/WAN2.2-14B-Rapid-AllInOne",
        size_gb=18.0,
        vram_gb_min=20.0,
        status="known",
        note="Single-checkpoint MEGA AIO v12.2 (t2v/i2v); 832x480, 4 steps, "
             "cfg 1, dpmpp_sde/beta. " + COMFYUI_LIMIT_NOTE + ".",
    ),
    # --- 3d ---
    ModelEntry(
        id="hunyuan3d-2",
        name="Hunyuan3D-2 (image to GLB)",
        modality="3d",
        engines=("comfyui",),
        # canonical HF id (verified via the model-info API: the old
        # "Comfy-Org/hunyuan3D_2.0_repackaged" id now redirects here and the
        # repo serves the dit-v2 weights under split_files/)
        source="Comfy-Org/Hunyuan-3D-2.0",
        size_gb=5.0,
        vram_gb_min=10.0,
        status="validated",
        note="Single-view image to textured mesh; printable after repair. "
             + COMFYUI_LIMIT_NOTE
             + ": the ComfyUI-native job flow is not implemented in Model "
             "Forge, and model_forge_generate_media needs a media gateway "
             "lane (/v1/videos/generations).",
    ),
    ModelEntry(
        id="trellis.2-4b",
        name="TRELLIS.2-4B",
        modality="3d",
        engines=("comfyui", "python"),
        source="microsoft/TRELLIS.2-4B",
        size_gb=8.0,
        vram_gb_min=12.0,
        status="known",
        note="Image to 3D, GLB/PLY output. " + COMFYUI_LIMIT_NOTE
             + ". The 'python' lane needs a " + PHANTOM_ENGINE_NOTE
             + " — Model Forge cannot run it.",
    ),
    # --- audio family ---
    ModelEntry(
        id="ace-step",
        name="ACE-Step 1.5 turbo",
        modality="music",
        engines=("python",),
        source="ACE-Step/acestep-v15-xl-turbo",
        # sizes verified against the HF model-info API (blobs): the four
        # safetensors shards alone total 19,953,378,268 bytes (~20 GB), so the
        # old 8 GB download/VRAM figures were far too small
        size_gb=20.0,
        vram_gb_min=20.0,
        status="validated",
        note="Text-to-music; also serves on CPU via an OpenAI-style audio API. "
             "Needs a " + PHANTOM_ENGINE_NOTE + " — Model Forge cannot run it.",
    ),
    ModelEntry(
        id="musicgen-small",
        name="MusicGen Small",
        modality="music",
        engines=("python",),
        source="facebook/musicgen-small",
        size_gb=2.0,
        vram_gb_min=4.0,
        status="known",
        note="Lightweight text-to-music baseline. Needs a "
             + PHANTOM_ENGINE_NOTE + " — Model Forge cannot run it.",
    ),
    ModelEntry(
        id="audiogen",
        name="AudioGen",
        modality="sfx",
        engines=("python",),
        source="facebook/audiogen-medium",
        size_gb=4.0,
        vram_gb_min=6.0,
        status="known",
        note="Text-to-sound-effects. Needs a " + PHANTOM_ENGINE_NOTE
             + " — Model Forge cannot run it.",
    ),
    ModelEntry(
        id="stable-audio-open",
        name="Stable Audio Open",
        modality="sfx",
        engines=("python",),
        source="stabilityai/stable-audio-open-1.0",
        size_gb=6.0,
        vram_gb_min=10.0,
        status="known",
        note="Open SFX and short music generation. Needs a "
             + PHANTOM_ENGINE_NOTE + " — Model Forge cannot run it. "
             + GATED_REPO_NOTE,
    ),
    ModelEntry(
        id="chatterbox-turbo",
        name="Chatterbox Turbo",
        modality="voice_clone",
        engines=("python",),
        source="ResembleAI/chatterbox-turbo",
        size_gb=3.0,
        vram_gb_min=6.0,
        status="validated",
        note="TTS with voice clone via reference audio. Needs a "
             + PHANTOM_ENGINE_NOTE + " — Model Forge cannot run it.",
    ),
    # --- world model: honest empty slot ---
    ModelEntry(
        id="world-model-slot",
        name="World model (engine wanted)",
        modality="world_model",
        engines=(),
        source="",
        status="stub",
        note="No local open engine with a stable API exists yet; the adapter "
             "slot ships so the flow works the day one lands.",
    ),
)

_BY_ID = {m.id: m for m in MODELS}


def registry_bookings(entries=None) -> dict[str, dict]:
    """Registry-to-bookings: the curated entries as the bookings dict shape
    broker.py's ``ResidencyLedger`` consumes — each entry's ``vram_gb_min``
    floor as its PUBLISHED ceiling (``{"vram_gb": …, "source": "published"}``,
    advisory). This is the source-of-truth helper next to ``ModelEntry``.

    Only entries the registry actually gives a VRAM floor book anything:
    entries without a declared floor (engine-managed fit — the engine sizes
    itself at launch) and ``stub`` entries carry no published ceiling, so
    they are left unbooked and the planner fails closed on them until a
    measured peak is recorded. Booking a literal 0 GB there would be a
    guessed fit, and the policy layer never guesses fits.

    Published footprints are advisory: re-feeding this dict over a ledger
    never downgrades a measured booking (``ResidencyLedger.book`` keeps
    measured peaks)."""
    out: dict[str, dict] = {}
    for m in (MODELS if entries is None else entries):
        if m.status == "stub":
            continue
        floor = _finite_vram(m.vram_gb_min)
        if floor is None:
            continue
        out[m.id] = {"vram_gb": floor, "source": "published"}
    return out


def _finite_vram(value) -> float | None:
    try:
        gb = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(gb) or gb <= 0.0:
        return None
    return gb


def models_for(modality: str | None = None, engine: str | None = None) -> list[ModelEntry]:
    out = []
    for m in MODELS:
        if modality and m.modality != modality:
            continue
        if engine and engine not in m.engines:
            continue
        out.append(m)
    return out


def _ram_short(m: ModelEntry, hw: HardwareProfile) -> bool:
    """True when the entry declares a RAM floor the target demonstrably misses.

    ram_gb == 0 means 'unknown' (probe failure / undeclared target) and never
    raises an advisory on its own."""
    return bool(m.ram_gb_min and hw.ram_gb and hw.ram_gb < m.ram_gb_min)


def native_id_for(model_id: str, engine: str) -> str:
    """Per-engine alias reshaping on top of the registry's served-id data (B5).

    The curated catalog ids are the shared vocabulary across the registry, the
    providers mirror and the tools; an engine serves some of them under a
    different NATIVE name (``ModelEntry.engine_models``: engine id -> the id
    that engine actually serves, e.g. ``deepseek-v4.1-flash`` is served as
    ``deepseek-maya-s`` by Maya). This reshapes a registry-form ``model_id`` to
    ``engine``'s native served id.

    Identity is the honest default: when the registry states no native id for
    this engine (or for an id that is not a curated entry at all), the id
    passes through unchanged — the engine is taken to serve the registry id.
    The mapping is one hop, never guessed: a missing entry never invents a
    translation. Callers that hold a legacy alias resolve it first
    (:func:`model_forge.aliases.resolve`), then reshape here.
    """
    entry = _BY_ID.get(model_id)
    if entry is None:
        return model_id
    native = (entry.engine_models or {}).get(engine, "")
    return native or model_id


def served_name_for(model_id: str, engine: str,
                    aliases: dict[str, str] | None = None) -> str:
    """The full short-alias -> engine-native served-name reshape (B5).

    Two hops, in order:

    1. canonicalize ``model_id`` through the alias table
       (:func:`model_forge.aliases.resolve`), so a short / legacy alias
       (``flash-next``, ``gen/krea2``, …) lands on its curated registry-form
       id;
    2. reshape that id to ``engine``'s native served name
       (:func:`native_id_for`).

    The engine-native hop is the one deferred-work B5 exists for: the registry
    is the shared id vocabulary, but each engine serves some entries under a
    native name, and callers that actually talk to an engine need that name,
    not the catalog id. Identity at either hop is honest — an unaliased id
    stays as-is, and an entry with no native id for ``engine`` stays as-is.
    The ``aliases`` import is lazy so this module stays importable for the
    facade/image/video fallback importers even if the alias seam moves.
    """
    try:
        from .aliases import resolve
    except Exception:  # noqa: BLE001 — identity keeps the reshape working
        canonical = model_id
    else:
        canonical = resolve(model_id, aliases)
    return native_id_for(canonical, engine)


def engine_match(m: ModelEntry,
                 available_engines: list[str] | tuple[str, ...] | None) -> str:
    """First of the entry's engines the target can actually run ("" if none).

    Phantom engines never match — the plugin cannot run them on any target —
    so an entry served only by 'python' is honestly 'nothing can run this'."""
    for e in m.engines:
        if e in PHANTOM_ENGINES:
            continue
        if available_engines and e in available_engines:
            return e
    return ""


def fit_verdict(m: ModelEntry, hw: HardwareProfile,
                available_engines: list[str] | tuple[str, ...] | None = None) \
        -> str:
    """Advisory fit verdict: fits_gpu | fits_memory | needs_gpu | needs_ram |
    too_big | engine_managed | engine_unavailable | unknown | unavailable.

    available_engines=None keeps the historical hardware-only scoring (fully
    backward compatible). Pass the target's detected engine ids and the
    verdict also reflects whether any engine there can serve the model at
    all: a hardware 'fits_gpu' for a model no installed engine can run reads
    engine_unavailable instead of misleading."""
    if m.status == "stub":
        return "unavailable"
    if available_engines is not None and not engine_match(m, available_engines):
        return "engine_unavailable"
    if _ram_short(m, hw):
        # engine_managed entries used to hide this behind 'engine_managed';
        # an unmet declared RAM floor is the same honest advisory for them.
        return "needs_ram"
    if m.engine_managed_fit:
        return "engine_managed"
    if not m.size_gb:
        return "unknown"
    if m.vram_gb_min and hw.total_vram_gb >= m.vram_gb_min:
        return "fits_gpu"
    if m.vram_gb_min and hw.total_vram_gb == 0:
        return "needs_gpu"
    if m.size_gb <= hw.budget_gb:
        return "fits_memory"
    return "too_big"


def fit_report(m: ModelEntry, hw: HardwareProfile,
               available_engines: list[str] | tuple[str, ...] | None = None) \
        -> dict:
    """Row-ready fit block for browse rows: the verdict plus the engine
    availability and RAM signals a bare verdict string cannot carry."""
    matched = engine_match(m, available_engines)
    verdict = fit_verdict(m, hw, available_engines)
    advisory = ""
    if verdict == "engine_unavailable":
        needed = ", ".join(e for e in m.engines if e not in PHANTOM_ENGINES)
        advisory = ("no engine that can serve this model was detected on "
                    f"the target (needs: {needed or 'an engine'})")
        if set(m.engines) & PHANTOM_ENGINES:
            advisory += ("; 'python' entries need a " + PHANTOM_ENGINE_NOTE)
    elif verdict == "needs_ram":
        managed = " (engine-managed fit)" if m.engine_managed_fit else ""
        advisory = (f"declares {m.ram_gb_min:g} GB RAM minimum{managed}; "
                    f"the target has {hw.ram_gb:g} GB")
    return {
        "verdict": verdict,
        "engine_available": bool(matched),
        "engine": matched,
        "ram_gb_min": m.ram_gb_min,
        "advisory": advisory,
    }

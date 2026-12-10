"""ComfyUI workflow templates + the gen-lane registry.

A predecessor self-hosted broker drove every generative lane through a
ComfyUI *workflow template*: a JSON graph in ComfyUI's API format plus a
small config that says which node/field each request parameter lands on.
Model Forge ports that lane here so the same seven lanes keep working.

This package holds only data + the registry: the seven template JSONs are
copied VERBATIM from the predecessor's ``workflows/`` directory (byte-identical,
sha256-checked during the port) and ``WORKFLOWS`` mirrors the broker's
``config.yaml`` ``workflows:`` block. Keeping the templates as package files
(not paths into another checkout) means the runner is self-contained: it does
not need the broker tree to exist at runtime.

``WorkflowCfg`` lives here rather than in ``engines.comfyui`` because the
registry is the thing that carries it; ``engines.comfyui`` re-exports it so
the pinned public API (``comfyui.WorkflowCfg``) still holds.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

# Directory holding the template JSONs (this package's own directory). The
# templates are package data, so the default source can never drift from the
# code that reads them.
TEMPLATE_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass(frozen=True)
class WorkflowCfg:
    """One generative lane: a ComfyUI template + how to inject parameters.

    ``output_kind`` selects which ComfyUI history output buckets the runner
    collects after execution: ``image`` (SaveImage -> ``images``), ``video``
    (SaveVideo -> ``videos``/``results``), or ``3d`` (SaveGLB -> ``3d``).
    ``param_map`` maps a request parameter name to ``{"node": <id>,
    "field": <input name>}``; anything not in the map falls back to the
    class-based defaults (seed/steps/prompt) inside the runner.
    """

    workflow_id: str
    template: str
    output_kind: str
    param_map: dict
    comfy_args: str | None = None
    aliases: tuple[str, ...] = ()
    template_path: str | None = None
    default_width: int | None = None
    default_height: int | None = None
    default_length: int | None = None
    fps: int | None = None
    lane_id: str | None = None


# The seven lanes as configured in the broker's config.yaml `workflows:` block,
# in the same order. `template` is the bare filename; `load_templates` resolves
# it against a real directory. Keys here are the EXACT ids the broker exposed
# as model ids, so clients that send `model="h3-t2v"` keep working.
WORKFLOWS: dict[str, WorkflowCfg] = {
    "h3-t2v": WorkflowCfg(
        workflow_id="h3-t2v",
        template="h3_t2v.json",
        output_kind="video",
        param_map={
            "prompt": {"node": "104", "field": "prompt"},
            "seed": {"node": "15", "field": "noise_seed"},
            "steps": {"node": "9", "field": "steps"},
            "seconds": {"node": "111", "field": "value"},
        },
    ),
    "h3-i2v": WorkflowCfg(
        workflow_id="h3-i2v",
        template="h3_i2v.json",
        output_kind="video",
        param_map={
            "prompt": {"node": "104", "field": "prompt"},
            "seed": {"node": "15", "field": "noise_seed"},
            "steps": {"node": "9", "field": "steps"},
            "seconds": {"node": "111", "field": "value"},
            "image": {"node": "140", "field": "image"},
        },
    ),
    "h3-r2v": WorkflowCfg(
        workflow_id="h3-r2v",
        template="h3_r2v.json",
        output_kind="video",
        param_map={
            "prompt": {"node": "136", "field": "prompt"},
            "seed": {"node": "15", "field": "noise_seed"},
            "steps": {"node": "9", "field": "steps"},
            "seconds": {"node": "111", "field": "value"},
            "image": {"node": "140", "field": "image"},
        },
    ),
    "qwen-image-2.1": WorkflowCfg(
        workflow_id="qwen-image-2.1",
        template="qwen21_t2i.json",
        output_kind="image",
        param_map={
            "prompt": {"node": "5", "field": "prompt"},
            "seed": {"node": "8", "field": "seed"},
            "steps": {"node": "8", "field": "steps"},
            "cfg": {"node": "8", "field": "cfg"},
            "width": {"node": "7", "field": "width"},
            "height": {"node": "7", "field": "height"},
        },
    ),
    "qwen-image-2.1-edit": WorkflowCfg(
        workflow_id="qwen-image-2.1-edit",
        template="qwen21_edit.json",
        output_kind="image",
        param_map={
            "prompt": {"node": "6", "field": "prompt"},
            "seed": {"node": "9", "field": "seed"},
            "steps": {"node": "9", "field": "steps"},
            "cfg": {"node": "9", "field": "cfg"},
            "image": {"node": "4", "field": "image"},
            "resolution": {"node": "7", "field": "resolution"},
        },
    ),
    "qwen-image-2.1-cutout": WorkflowCfg(
        workflow_id="qwen-image-2.1-cutout",
        template="qwen21_edit_nope.json",
        output_kind="image",
        param_map={
            "prompt": {"node": "7", "field": "prompt"},
            "seed": {"node": "9", "field": "seed"},
            "steps": {"node": "9", "field": "steps"},
            "cfg": {"node": "9", "field": "cfg"},
            "image": {"node": "4", "field": "image"},
            "resolution": {"node": "7", "field": "resolution"},
        },
    ),
    "moss-image": WorkflowCfg(
        workflow_id="moss-image",
        template="moss_image_t2i.json",
        output_kind="image",
        param_map={
            "prompt": {"node": "4", "field": "text"},
            "seed": {"node": "7", "field": "seed"},
            "steps": {"node": "7", "field": "steps"},
            "cfg": {"node": "7", "field": "cfg"},
            "width": {"node": "6", "field": "width"},
            "height": {"node": "6", "field": "height"},
        },
    ),
    "qwen-image-2.1-uncensored": WorkflowCfg(
        workflow_id="qwen-image-2.1-uncensored",
        template="qwen21_t2i_nope.json",
        output_kind="image",
        param_map={
            "prompt": {"node": "5", "field": "prompt"},
            "seed": {"node": "8", "field": "seed"},
            "steps": {"node": "8", "field": "steps"},
            "cfg": {"node": "8", "field": "cfg"},
            "width": {"node": "7", "field": "width"},
            "height": {"node": "7", "field": "height"},
        },
    ),
    "z-image-turbo": WorkflowCfg(
        workflow_id="z-image-turbo",
        template="z_image_turbo_t2i.json",
        output_kind="image",
        param_map={
            "prompt": {"node": "5", "field": "text"},
            "seed": {"node": "8", "field": "seed"},
            "steps": {"node": "8", "field": "steps"},
            "cfg": {"node": "8", "field": "cfg"},
            "width": {"node": "7", "field": "width"},
            "height": {"node": "7", "field": "height"},
        },
    ),
    "wan22-t2v": WorkflowCfg(
        workflow_id="wan22-t2v",
        template="wan22_rapid_t2v.json",
        output_kind="video",
        param_map={
            "prompt": {"node": "3", "field": "text"},
            "seed": {"node": "6", "field": "seed"},
            "steps": {"node": "6", "field": "steps"},
            "cfg": {"node": "6", "field": "cfg"},
            "width": {"node": "5", "field": "width"},
            "height": {"node": "5", "field": "height"},
            "length": {"node": "5", "field": "length"},
        },
    ),
    "wan22-i2v": WorkflowCfg(
        workflow_id="wan22-i2v",
        template="wan22_rapid_i2v.json",
        output_kind="video",
        param_map={
            "prompt": {"node": "3", "field": "text"},
            "seed": {"node": "7", "field": "seed"},
            "steps": {"node": "7", "field": "steps"},
            "cfg": {"node": "7", "field": "cfg"},
            "width": {"node": "6", "field": "width"},
            "height": {"node": "6", "field": "height"},
            "length": {"node": "6", "field": "length"},
            "image": {"node": "5", "field": "image"},
        },
    ),
}


def load_templates(source=None) -> dict[str, WorkflowCfg]:
    """Return the lane registry with each ``template`` resolved to a path.

    ``source`` may be:
      * ``None`` (default) — this package's own directory (the bundled,
        verbatim-ported templates);
      * a directory path — resolve the bundled template *filenames* against
        it (lets an operator point at the live broker's ``workflows/`` if it
        ever diverges);
      * a ``{workflow_id: WorkflowCfg}`` mapping — used verbatim (tests and
        callers that build their own lane set).

    A missing template file is NOT fatal here: the cfg is returned with its
    resolved path and the runner reports an honest error only when that lane
    is actually run. That keeps importing the registry (and listing lanes)
    free of local-filesystem assumptions.
    """
    if isinstance(source, dict):
        return dict(source)
    base = Path(source) if source else Path(TEMPLATE_DIR)
    out: dict[str, WorkflowCfg] = {}
    for wid, cfg in WORKFLOWS.items():
        out[wid] = WorkflowCfg(
            workflow_id=cfg.workflow_id,
            template=str(base / cfg.template),
            output_kind=cfg.output_kind,
            param_map=dict(cfg.param_map),
        )
    return out


def load_template_json(cfg: WorkflowCfg) -> dict:
    """Read a lane's template JSON (API format). Accepts either a
    ``{nodes: {...}}`` wrapper or a flat ``{node_id: node}`` map (the broker
    accepted both; the bundled templates are flat)."""
    target = cfg.template_path or cfg.template
    with open(target, encoding="utf-8") as fh:
        return json.load(fh)


def load_template(wf: WorkflowCfg) -> dict:
    """Read either a bundled package template or an external ``wf.template_path``."""
    return load_template_json(wf)


_LOADER_WEIGHT_RULES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "UNETLoader": (("unet_name",), ("diffusion_models",)),
    "DiffusionModelLoader": (("unet_name",), ("diffusion_models",)),
    "CLIPLoader": (("clip_name",), ("text_encoders", "clip")),
    "DualCLIPLoader": (("clip_name1", "clip_name2"), ("text_encoders", "clip")),
    "TripleCLIPLoader": (("clip_name1", "clip_name2", "clip_name3"), ("text_encoders", "clip")),
    "VAELoader": (("vae_name",), ("vae",)),
    "LoraLoader": (("lora_name",), ("loras",)),
    "LoraLoaderModelOnly": (("lora_name",), ("loras",)),
    "CheckpointLoaderSimple": (("ckpt_name",), ("checkpoints",)),
    "CLIPVisionLoader": (("clip_name",), ("clip_vision",)),
    "UpscaleModelLoader": (("model_name",), ("upscale_models", "latent_upscale_models")),
    "LatentUpscaleModelLoader": (("model_name",), ("latent_upscale_models", "upscale_models")),
}

_BUILTIN_WEIGHT_VALUES = frozenset({"pixel_space"})


def workflow_weights_present(
    wf_cfg: WorkflowCfg, models_dir: str | Path
) -> tuple[bool, list[str]]:
    """Return ``(all_present, missing_filenames)`` for a ComfyUI workflow.

    Scans all loader nodes in the workflow template JSON and verifies that each
    referenced weight file exists under ``models_dir`` and has ``size > 0``
    (following symlinks).
    """
    try:
        raw = load_template(wf_cfg)
    except Exception:
        return False, [f"template:{wf_cfg.template}"]

    nodes_map = raw.get("nodes") if isinstance(raw, dict) and isinstance(raw.get("nodes"), dict) else raw
    if not isinstance(nodes_map, dict):
        return True, []

    base = Path(models_dir)
    missing: list[str] = []
    seen_missing: set[str] = set()

    for node in nodes_map.values():
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        rule = _LOADER_WEIGHT_RULES.get(cls)
        if rule is None:
            continue
        input_keys, subdirs = rule
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for key in input_keys:
            val = inputs.get(key)
            if not isinstance(val, str):
                continue
            fname = val.strip()
            if not fname or fname in _BUILTIN_WEIGHT_VALUES:
                continue
            found = False
            for sub in subdirs:
                candidate = base / sub / fname
                try:
                    if candidate.exists() and candidate.stat().st_size > 0:
                        found = True
                        break
                except OSError:
                    continue
            if not found and fname not in seen_missing:
                seen_missing.add(fname)
                missing.append(fname)

    return len(missing) == 0, missing


def _resolve_external_template(extra_dir: Path, tpl_name: str) -> str:
    """Resolve ``tpl_name`` inside ``extra_dir``, rejecting path traversal."""
    root = extra_dir.resolve()
    candidate = (root / tpl_name).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(
            f"workflow template path {tpl_name!r} escapes extra_dir {str(root)!r}"
        )
    return str(candidate)


def _merge_param_map(base_map: dict, entry: dict) -> dict:
    """Build a workflow param_map from an explicit ``param_map`` or shorthand
    node/key fields in a manifest entry."""
    pmap = dict(base_map)
    if isinstance(entry.get("param_map"), dict):
        pmap.update(entry["param_map"])
    if entry.get("prompt_node"):
        pmap["prompt"] = {
            "node": str(entry["prompt_node"]),
            "field": str(entry.get("prompt_key") or "prompt"),
        }
    if entry.get("seed_node"):
        pmap["seed"] = {
            "node": str(entry["seed_node"]),
            "field": str(entry.get("seed_key") or "seed"),
        }
    if entry.get("size_node"):
        snode = str(entry["size_node"])
        pmap["width"] = {
            "node": snode,
            "field": str(entry.get("width_key") or "width"),
        }
        pmap["height"] = {
            "node": snode,
            "field": str(entry.get("height_key") or "height"),
        }
    if entry.get("length_node"):
        pmap["length"] = {
            "node": str(entry["length_node"]),
            "field": str(entry.get("length_key") or "length"),
        }
    if entry.get("image_node"):
        pmap["image"] = {
            "node": str(entry["image_node"]),
            "field": str(entry.get("image_key") or "image"),
        }
    return pmap


def load_workflows(extra_dir: str = "",
                   manifest_path: str = "") -> dict[str, WorkflowCfg]:
    """Load bundled workflows merged with an optional external manifest.

    Starts from a copy of bundled ``WORKFLOWS`` (resolved via
    :func:`load_templates`). If ``manifest_path`` (or
    ``Path(extra_dir) / "workflows.json"``) exists, parses JSON dict or list
    entries:

    * ``"disabled": true`` retires a bundled workflow id cleanly.
    * Adding or overriding a workflow merges ``WorkflowCfg`` fields and
      resolves ``template_file`` / ``template`` inside ``extra_dir``
      (rejecting ``..`` path traversal escaping ``extra_dir``).
    """
    out = load_templates()
    base_dir = Path(extra_dir) if extra_dir else None
    mpath: Path | None = None
    if manifest_path:
        mpath = Path(manifest_path)
    elif base_dir is not None:
        mpath = base_dir / "workflows.json"

    if mpath is None or not mpath.exists():
        return out

    raw = json.loads(mpath.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = [(str(k), v) for k, v in raw.items() if isinstance(v, dict)]
    elif isinstance(raw, list):
        items = []
        for entry in raw:
            if isinstance(entry, dict):
                wid = str(entry.get("workflow_id") or entry.get("id") or "").strip()
                if wid:
                    items.append((wid, entry))
    else:
        raise ValueError(
            f"workflows manifest {str(mpath)!r} must be a JSON object or list"
        )

    resolve_root = base_dir if base_dir is not None else mpath.parent

    for wid, entry in items:
        if entry.get("disabled") is True:
            out.pop(wid, None)
            continue

        prev = out.get(wid)
        output_kind = str(
            entry.get("output_kind")
            or entry.get("kind")
            or (prev.output_kind if prev else "image")
        )
        tpl_name = entry.get("template_file") or entry.get("template")
        if tpl_name:
            resolved_path = _resolve_external_template(resolve_root, str(tpl_name))
            template = resolved_path
            template_path: str | None = resolved_path
        elif prev is not None:
            template = prev.template
            template_path = prev.template_path
        else:
            raise ValueError(
                f"workflow {wid!r} in {str(mpath)!r} requires 'template_file' or 'template'"
            )

        pmap = _merge_param_map(prev.param_map if prev else {}, entry)
        comfy_args = (
            entry["comfy_args"]
            if "comfy_args" in entry
            else (prev.comfy_args if prev else None)
        )
        raw_aliases = entry.get("aliases")
        if isinstance(raw_aliases, (list, tuple)):
            aliases = tuple(str(a) for a in raw_aliases if a)
        else:
            aliases = prev.aliases if prev else ()

        out[wid] = WorkflowCfg(
            workflow_id=wid,
            template=template,
            output_kind=output_kind,
            param_map=pmap,
            comfy_args=comfy_args,
            aliases=aliases,
            template_path=template_path,
            default_width=(
                int(entry["default_width"]) if entry.get("default_width") is not None
                else (prev.default_width if prev else None)
            ),
            default_height=(
                int(entry["default_height"]) if entry.get("default_height") is not None
                else (prev.default_height if prev else None)
            ),
            default_length=(
                int(entry["default_length"]) if entry.get("default_length") is not None
                else (prev.default_length if prev else None)
            ),
            fps=(
                int(entry["fps"]) if entry.get("fps") is not None
                else (prev.fps if prev else None)
            ),
            lane_id=(
                str(entry["lane_id"]) if entry.get("lane_id") is not None
                else (prev.lane_id if prev else None)
            ),
        )
    return out

"""Pack Spec v2 Validator & CLI (`python -m meme_filter.pack_engine.validator`)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from meme_filter.pack_engine import RULES_FILENAME, _norm_key, load_pack
from meme_filter.pack_engine.triggers import TRIGGER_REGISTRY, parse_meme_triggers
from meme_filter.yolo_cup import is_valid_yolo_object, normalize_yolo_object_name

PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
VALID_KINDS = frozenset({"face", "hand", "body", "object"})
VALID_SFX_PROFILES = frozenset({"boom", "shock", "ding", "shush", "bruh", "pop", "six_seven"})


def _check_asset_in_pack(pack_dir: Path, root: Path, raw_file: Any, label: str) -> str | None:
    if not isinstance(raw_file, str) or not raw_file.strip():
        return f"{label}: missing 'file' path"
    clean = raw_file.strip().replace("\\", "/")
    if ".." in Path(clean).parts:
        return f"{label}: path traversal not allowed in '{raw_file}'"
    candidate = (root / clean) if clean.startswith("packs/") else (pack_dir / clean.lstrip("./"))
    try:
        resolved = candidate.resolve()
        resolved.relative_to(pack_dir.resolve())
    except (ValueError, OSError):
        return f"{label}: asset '{raw_file}' escapes pack directory '{pack_dir.name}'"
    if not resolved.is_file():
        return f"{label}: asset file not found: '{raw_file}'"
    return None


def validate_pack(
    pack_dir: Path | str,
    base_dir: Path | str | None = None,
    *,
    smoke_test: bool = True,
) -> list[str]:
    """Validate a single pack directory against Pack Spec v2. Returns list of error messages."""
    pdir = Path(pack_dir)
    root = Path(base_dir) if base_dir is not None else pdir.parent.parent
    manifest_path = pdir / "manifest.json"
    if not manifest_path.is_file():
        return [f"missing manifest.json in {pdir}"]

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"invalid JSON in manifest.json: {exc}"]
    if not isinstance(data, dict):
        return ["manifest.json root must be a JSON object"]

    errors: list[str] = []
    pid = str(data.get("id") or "").strip()
    if not pid or not PACK_ID_RE.match(pid):
        errors.append(f"invalid pack id '{pid}' (must match {PACK_ID_RE.pattern})")
    elif pid != pdir.name:
        errors.append(f"pack id '{pid}' does not match directory name '{pdir.name}'")

    for req_key in ("name", "short_name", "description"):
        if not str(data.get(req_key) or "").strip():
            errors.append(f"missing required pack field '{req_key}'")

    if "order" in data:
        try:
            int(data["order"])
        except (TypeError, ValueError):
            errors.append(f"invalid 'order' value: {data['order']!r}")

    aliases = data.get("aliases")
    if aliases is not None and not isinstance(aliases, list):
        errors.append("'aliases' must be a list of strings")

    yolo_objs = data.get("yolo_objects")
    if yolo_objs is not None:
        if not isinstance(yolo_objs, list):
            errors.append("'yolo_objects' must be a list of COCO object names")
        else:
            for obj_name in yolo_objs:
                if not is_valid_yolo_object(str(obj_name)):
                    errors.append(f"unknown YOLO COCO object in yolo_objects: {obj_name!r}")

    # Idle asset check (optional)
    idle = data.get("idle")
    if idle is not None:
        if not isinstance(idle, dict):
            errors.append("'idle' must be an object or null")
        else:
            for k in ("id", "name", "category", "pose_en", "pose_vi"):
                if not str(idle.get(k) or "").strip():
                    errors.append(f"idle: missing required field '{k}'")
            err = _check_asset_in_pack(pdir, root, idle.get("file"), "idle")
            if err:
                errors.append(err)

    memes = data.get("memes")
    if not isinstance(memes, list) or not memes:
        errors.append("'memes' must be a non-empty list")
        return errors

    has_rules = (pdir / RULES_FILENAME).is_file()
    seen_ids: set[str] = set()
    for idx, meme in enumerate(memes):
        label = f"memes[{idx}]"
        if not isinstance(meme, dict):
            errors.append(f"{label}: entry must be an object")
            continue
        mid = str(meme.get("id") or "").strip()
        if not mid:
            errors.append(f"{label}: missing 'id'")
            continue
        label = f"meme '{mid}'"
        if mid in seen_ids:
            errors.append(f"{label}: duplicate meme id")
        seen_ids.add(mid)

        for k in ("name", "category", "pose_en", "pose_vi"):
            if not str(meme.get(k) or "").strip():
                errors.append(f"{label}: missing required field '{k}'")

        err = _check_asset_in_pack(pdir, root, meme.get("file"), label)
        if err:
            errors.append(err)

        if "kind" in meme and str(meme["kind"]).strip().lower() not in VALID_KINDS:
            errors.append(f"{label}: invalid kind {meme['kind']!r} (expected one of {sorted(VALID_KINDS)})")

        if "sfx_profile" in meme and str(meme["sfx_profile"]).strip().lower() not in VALID_SFX_PROFILES:
            errors.append(
                f"{label}: invalid sfx_profile {meme['sfx_profile']!r} (expected one of {sorted(VALID_SFX_PROFILES)})"
            )

        if "sfx_loop" in meme and not isinstance(meme["sfx_loop"], bool):
            errors.append(f"{label}: 'sfx_loop' must be a boolean")

        raw_triggers = meme.get("triggers")
        if raw_triggers is None:
            if not has_rules:
                errors.append(f"{label}: missing 'triggers' (required when {RULES_FILENAME} is absent)")
            continue
        if not isinstance(raw_triggers, list) or (not has_rules and len(raw_triggers) == 0):
            errors.append(f"{label}: 'triggers' must be a non-empty list")
            continue

        for entry in parse_meme_triggers(meme):
            tid = entry["id"]
            if tid not in TRIGGER_REGISTRY:
                errors.append(f"{label}: unknown trigger '{tid}'")
                continue
            if tid == "holding_object":
                obj_name = normalize_yolo_object_name(str(entry["params"].get("object", "")))
                if not obj_name or not is_valid_yolo_object(obj_name):
                    errors.append(f"{label}: holding_object requires valid params.object (got {obj_name!r})")
            elif tid == "hagrid_gesture":
                cls_val = entry["params"].get("classes")
                if not cls_val:
                    errors.append(f"{label}: hagrid_gesture requires non-empty params.classes")

    if smoke_test and not errors:
        try:
            from meme_filter.detector import FrameSignals

            spec = load_pack(pid, base_dir=root)
            spec.classify_fn(FrameSignals())
        except Exception as exc:
            errors.append(f"smoke test failed: {exc}")

    return errors


def validate_all_packs(
    base_dir: Path | str | None = None,
    *,
    smoke_test: bool = True,
) -> dict[str, list[str]]:
    """Validate every pack under `packs/*/manifest.json` including cross-pack alias uniqueness."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent.parent
    packs_dir = root / "packs"
    if not packs_dir.is_dir():
        return {"packs": [f"packs directory not found: {packs_dir}"]}

    results: dict[str, list[str]] = {}
    alias_owner: dict[str, str] = {}
    manifests = sorted(packs_dir.glob("*/manifest.json"))
    if not manifests:
        return {"packs": ["no pack manifests found under packs/"]}

    for manifest_path in manifests:
        pdir = manifest_path.parent
        pid = pdir.name
        errs = validate_pack(pdir, base_dir=root, smoke_test=smoke_test)
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        if isinstance(data, dict):
            canon = _norm_key(data.get("id") or pid)
            for raw_alias in [canon, *(data.get("aliases") or ())]:
                ak = _norm_key(str(raw_alias))
                if not ak:
                    continue
                prev = alias_owner.get(ak)
                if prev is not None and prev != canon:
                    errs.append(f"alias '{ak}' conflicts with pack '{prev}'")
                else:
                    alias_owner[ak] = canon
        if errs:
            results[pid] = errs
    return results


def main(argv: list[str] | None = None) -> int:
    _ = argv
    errors_by_pack = validate_all_packs(smoke_test=True)
    if errors_by_pack:
        for pid, errs in errors_by_pack.items():
            for err in errs:
                print(f"[FAIL] {pid}: {err}", file=sys.stderr)
        return 1
    root = Path(__file__).resolve().parent.parent.parent
    count = len(list((root / "packs").glob("*/manifest.json")))
    print(f"[ok] Validated {count} meme pack(s) against Pack Spec v2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

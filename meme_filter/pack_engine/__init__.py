"""Meme Pack Registry (Pack Spec v2): auto-discovery, declarative manifests, and optional `rules.py` plugins."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from meme_filter.i18n import get_language, tr
from meme_filter.pack_engine.triggers import (
    TRIGGER_REGISTRY,
    make_declarative_classifier,
    make_declarative_debug_summarizers,
    parse_meme_triggers,
)
from meme_filter.yolo_cup import is_valid_yolo_object, normalize_yolo_object_name

if TYPE_CHECKING:
    from meme_filter.personal_model import PersonalBaseline

DEFAULT_PACK_ID = "classic"
DEFAULT_ORDER = 100
RULES_FILENAME = "rules.py"

_MANIFEST_CACHE: dict[Path, tuple[int, dict[str, Any]]] = {}
_RULES_CACHE: dict[Path, tuple[int, Any]] = {}


@dataclass(frozen=True)
class PackSpec:
    """Loaded pack manifest combined with its classifier engine and debug label formatters."""

    id: str
    name: str
    short_name: str
    brand_name: str
    description: str
    uses_phone: bool
    idle: dict[str, Any] | None
    memes: list[dict[str, Any]]
    face_meme_ids: frozenset[str]
    hand_gesture_labels: dict[str, str]
    classify_fn: Callable
    summarize_debug_gestures_fn: Callable
    summarize_debug_gesture_ascii_fn: Callable
    order: int = DEFAULT_ORDER
    aliases: tuple[str, ...] = ()
    yolo_objects: tuple[str, ...] = ("cup",)
    idle_message: str = ""
    has_custom_rules: bool = False

    def summary_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "short_name": self.short_name,
            "brand_name": self.brand_name,
            "description": self.description,
            "count": len(self.memes),
            "order": self.order,
            "uses_phone": self.uses_phone,
            "yolo_objects": list(self.yolo_objects),
            "idle": self.idle,
        }


def _root_dir(base_dir: Path | str | None = None) -> Path:
    return Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent.parent


def _norm_key(raw: str | None) -> str:
    return (raw or "").strip().lower().replace("-", "_")


def _read_manifest_cached(manifest_path: Path) -> dict[str, Any]:
    resolved = manifest_path.resolve()
    mtime_ns = resolved.stat().st_mtime_ns
    cached = _MANIFEST_CACHE.get(resolved)
    if cached is not None and cached[0] == mtime_ns:
        return json.loads(json.dumps(cached[1]))
    data = json.loads(resolved.read_text(encoding="utf-8"))
    _MANIFEST_CACHE[resolved] = (mtime_ns, data)
    return json.loads(json.dumps(data))


def _scan_manifests(base_dir: Path | str | None = None) -> list[tuple[int, str, Path, dict[str, Any]]]:
    packs_dir = _root_dir(base_dir) / "packs"
    if not packs_dir.is_dir():
        return []
    found: list[tuple[int, str, Path, dict[str, Any]]] = []
    for manifest_path in sorted(packs_dir.glob("*/manifest.json")):
        try:
            data = _read_manifest_cached(manifest_path)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        pid = _norm_key(data.get("id") or manifest_path.parent.name)
        if not pid:
            continue
        raw_order = data.get("order", DEFAULT_ORDER)
        try:
            order = int(raw_order)
        except (TypeError, ValueError):
            order = DEFAULT_ORDER
        found.append((order, pid, manifest_path, data))
    found.sort(key=lambda item: (item[0], item[1]))
    return found


def discover_pack_ids(base_dir: Path | str | None = None) -> list[str]:
    """Discover all valid pack IDs under `packs/*/manifest.json`, ordered by `(order, id)`."""
    return [pid for _, pid, _, _ in _scan_manifests(base_dir)]


def get_pack_order(base_dir: Path | str | None = None) -> list[str]:
    """Return ordered list of discovered pack IDs."""
    return discover_pack_ids(base_dir)


def normalize_pack_id(pack_id: str | None, base_dir: Path | str | None = None) -> str:
    """Resolve a pack ID or manifest-declared alias to its canonical pack ID."""
    entries = _scan_manifests(base_dir)
    alias_map: dict[str, str] = {}
    pack_ids: list[str] = []
    for _, pid, _, data in entries:
        pack_ids.append(pid)
        alias_map[pid] = pid
        for alias in data.get("aliases") or ():
            ak = _norm_key(str(alias))
            if ak and ak not in alias_map:
                alias_map[ak] = pid

    raw = _norm_key(pack_id)
    if raw and raw in alias_map:
        return alias_map[raw]
    if DEFAULT_PACK_ID in alias_map:
        return alias_map[DEFAULT_PACK_ID]
    return pack_ids[0] if pack_ids else DEFAULT_PACK_ID


def resolve_profile_path(pack_id: str, base_dir: Path | str | None = None) -> Path:
    pid = normalize_pack_id(pack_id, base_dir=base_dir)
    return _root_dir(base_dir) / "profiles" / f"{pid}_profile.json"


def _localize_field(obj: dict[str, Any], field: str, lang: str) -> str:
    if lang != "en":
        localized = obj.get(f"{field}_{lang}")
        if localized:
            return str(localized)
    return tr(str(obj.get(field, "")))


def _normalize_asset_path(pack_id: str, file_path: Any) -> str:
    raw = str(file_path or "").strip().replace("\\", "/")
    if not raw:
        return ""
    if raw.startswith("packs/"):
        return raw
    return f"packs/{pack_id}/{raw.lstrip('./')}"


def _infer_meme_kind(meme: dict[str, Any], category_id: str) -> str:
    explicit = str(meme.get("kind") or "").strip().lower()
    if explicit in ("face", "hand", "body", "object"):
        return explicit
    parsed = parse_meme_triggers(meme)
    tiers = [TRIGGER_REGISTRY[e["id"]].tier for e in parsed if e["id"] in TRIGGER_REGISTRY]
    if category_id == "Facial expression" or (tiers and all(t == 6 for t in tiers)):
        return "face"
    if any(t == 1 for t in tiers):
        return "object"
    if category_id == "Full body":
        return "body"
    return "hand"


def _collect_yolo_objects(data: dict[str, Any], memes: list[dict[str, Any]]) -> tuple[str, ...]:
    objs: list[str] = []

    def _add(name: str):
        norm = normalize_yolo_object_name(name)
        if norm and is_valid_yolo_object(norm) and norm not in objs:
            objs.append(norm)

    for raw in data.get("yolo_objects") or ():
        _add(str(raw))
    if bool(data.get("uses_phone", False)):
        _add("phone")
    for meme in memes:
        for entry in parse_meme_triggers(meme):
            tid = entry["id"]
            if tid == "holding_cup":
                _add("cup")
            elif tid == "holding_phone":
                _add("phone")
            elif tid == "holding_object":
                obj_name = str(entry["params"].get("object", ""))
                if obj_name:
                    _add(obj_name)
    return tuple(objs)


def _load_custom_rules_module(pack_id: str, rules_path: Path) -> Any:
    resolved = rules_path.resolve()
    mtime_ns = resolved.stat().st_mtime_ns
    cached = _RULES_CACHE.get(resolved)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1]
    digest = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:10]
    mod_name = f"_meme_pack_rules_{pack_id}_{digest}"
    spec = importlib.util.spec_from_file_location(mod_name, str(resolved))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load pack rules plugin: {resolved}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _RULES_CACHE[resolved] = (mtime_ns, module)
    return module


def _wrap_custom_classify(
    classify_fn: Callable,
    declarative_fn: Callable,
) -> Callable:
    """Adapt custom `rules.py:classify(...)` accepting either 3 args or extended keyword args."""
    sig = inspect.signature(classify_fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    wants_decl = accepts_var_kw or "declarative_classify" in params

    def _wrapped(
        signals,
        baseline: "PersonalBaseline | None" = None,
        face_expressions_enabled: bool = True,
    ):
        if wants_decl:
            return classify_fn(
                signals,
                baseline=baseline,
                face_expressions_enabled=face_expressions_enabled,
                declarative_classify=declarative_fn,
            )
        return classify_fn(
            signals,
            baseline=baseline,
            face_expressions_enabled=face_expressions_enabled,
        )

    return _wrapped


def load_pack(pack_id: str = DEFAULT_PACK_ID, base_dir: Path | str | None = None) -> PackSpec:
    """Load a pack manifest and bind either its custom `rules.py` plugin or the declarative engine."""
    pid = normalize_pack_id(pack_id, base_dir=base_dir)
    root = _root_dir(base_dir)
    pack_dir = root / "packs" / pid
    manifest_path = pack_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Pack manifest not found: {manifest_path}")

    lang = get_language()
    data = _read_manifest_cached(manifest_path)
    memes = [m for m in data.get("memes", []) if isinstance(m, dict) and "id" in m]

    manifest_face_ids: set[str] = set()
    manifest_hand_labels: dict[str, str] = {}
    for item in [*memes, data.get("idle")]:
        if not item:
            continue
        # Filtering and phone captions need stable keys across language changes.
        cat_en = str(item.get("category", ""))
        item["category_id"] = cat_en
        item["name_en"] = str(item.get("name", ""))
        if item.get("file"):
            item["file"] = _normalize_asset_path(pid, item["file"])
        for field in ("name", "category", "rank"):
            if field in item:
                item[field] = _localize_field(item, field, lang)
        item["pose"] = item.get(f"pose_{lang}") or item.get("pose_en") or item.get("pose_vi", "")

    for m in memes:
        kind = _infer_meme_kind(m, m["category_id"])
        m["kind"] = kind
        m["sfx_profile"] = str(m.get("sfx_profile") or "pop").strip().lower()
        m["sfx_loop"] = bool(m.get("sfx_loop", False))
        if kind == "face":
            manifest_face_ids.add(m["id"])
        if m.get("debug_label"):
            manifest_hand_labels[m["id"]] = str(m["debug_label"])

    yolo_objects = _collect_yolo_objects(data, memes)
    uses_phone = bool(data.get("uses_phone", False)) or ("phone" in yolo_objects)
    aliases = tuple(str(a) for a in (data.get("aliases") or ()) if a)
    try:
        order = int(data.get("order", DEFAULT_ORDER))
    except (TypeError, ValueError):
        order = DEFAULT_ORDER

    idle_msg_raw = (
        data.get(f"idle_message_{lang}")
        or data.get("idle_message_en")
        or data.get("idle_message")
        or "Waiting for a gesture, pose, object or facial expression..."
    )
    idle_message = str(idle_msg_raw) if (lang != "en" and data.get(f"idle_message_{lang}")) else tr(str(idle_msg_raw))

    decl_classify = make_declarative_classifier(memes, idle_message)
    decl_dbg, decl_dbg_ascii = make_declarative_debug_summarizers(memes, manifest_hand_labels)

    rules_path = pack_dir / RULES_FILENAME
    has_custom_rules = rules_path.is_file()
    if has_custom_rules:
        mod = _load_custom_rules_module(pid, rules_path)
        custom_classify = getattr(mod, "classify", None)
        classify_fn = _wrap_custom_classify(custom_classify, decl_classify) if callable(custom_classify) else decl_classify
        face_ids = frozenset(getattr(mod, "FACE_MEME_IDS", manifest_face_ids))
        hand_labels = dict(getattr(mod, "HAND_MEME_GESTURE_LABELS", manifest_hand_labels))
        dbg_fn = getattr(mod, "summarize_debug_gestures", decl_dbg)
        dbg_ascii_fn = getattr(mod, "summarize_debug_gesture_ascii", decl_dbg_ascii)
    else:
        classify_fn = decl_classify
        face_ids = frozenset(manifest_face_ids)
        hand_labels = manifest_hand_labels
        dbg_fn = decl_dbg
        dbg_ascii_fn = decl_dbg_ascii

    return PackSpec(
        id=pid,
        name=_localize_field(data, "name", lang) if "name" in data else pid,
        short_name=str(data.get("short_name", pid)),
        brand_name=str(data.get("brand_name", "Meme Booth")),
        description=_localize_field(data, "description", lang),
        uses_phone=uses_phone,
        idle=data.get("idle"),
        memes=memes,
        face_meme_ids=face_ids,
        hand_gesture_labels=hand_labels,
        classify_fn=classify_fn,
        summarize_debug_gestures_fn=dbg_fn,
        summarize_debug_gesture_ascii_fn=dbg_ascii_fn,
        order=order,
        aliases=aliases,
        yolo_objects=yolo_objects,
        idle_message=idle_message,
        has_custom_rules=has_custom_rules,
    )


def list_packs(base_dir: Path | str | None = None) -> list[dict[str, Any]]:
    root = _root_dir(base_dir)
    out: list[dict[str, Any]] = []
    for pid in discover_pack_ids(root):
        out.append(load_pack(pid, root).summary_dict())
    return out


# Backward-compatible snapshot of discovered pack order at import time
PACK_ORDER: list[str] = discover_pack_ids()


def validate_pack(*args, **kwargs):
    from meme_filter.pack_engine.validator import validate_pack as _vp

    return _vp(*args, **kwargs)


def validate_all_packs(*args, **kwargs):
    from meme_filter.pack_engine.validator import validate_all_packs as _vap

    return _vap(*args, **kwargs)

"""Meme Pack Registry: declarative manifests + per-pack rule classifiers & debug labels."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from meme_filter.i18n import get_language, tr
from meme_filter.packs import classic as classic_pack
from meme_filter.packs import thinking_monkey as monkey_pack

if TYPE_CHECKING:
    from meme_filter.detector import DetectionResult, FrameSignals
    from meme_filter.personal_model import PersonalBaseline

DEFAULT_PACK_ID = "classic"
PACK_ORDER = ["classic", "thinking_monkey"]

_PACK_MODULES: dict[str, Any] = {
    "classic": classic_pack,
    "thinking_monkey": monkey_pack,
}

_PACK_CLASSIFIERS: dict[str, Callable] = {
    "classic": classic_pack.classify_classic,
    "thinking_monkey": monkey_pack.classify_thinking_monkey,
}


@dataclass(frozen=True)
class PackSpec:
    """Loaded pack manifest combined with its Python rule engine and debug label formatters."""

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

    def summary_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "short_name": self.short_name,
            "brand_name": self.brand_name,
            "description": self.description,
            "count": len(self.memes),
            "uses_phone": self.uses_phone,
            "idle": self.idle,
        }


def _root_dir(base_dir: Path | str | None = None) -> Path:
    return Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent.parent


def normalize_pack_id(pack_id: str | None) -> str:
    raw = (pack_id or DEFAULT_PACK_ID).strip().lower().replace("-", "_")
    if raw in ("monkey", "thinkingmonkey", "thinking_monkey"):
        return "thinking_monkey"
    if raw in ("classic", "default", "21", "main"):
        return "classic"
    if raw in _PACK_MODULES:
        return raw
    return DEFAULT_PACK_ID


def resolve_profile_path(pack_id: str, base_dir: Path | str | None = None) -> Path:
    pid = normalize_pack_id(pack_id)
    return _root_dir(base_dir) / "profiles" / f"{pid}_profile.json"


def load_pack(pack_id: str = DEFAULT_PACK_ID, base_dir: Path | str | None = None) -> PackSpec:
    pid = normalize_pack_id(pack_id)
    root = _root_dir(base_dir)
    manifest_path = root / "packs" / pid / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Pack manifest not found: {manifest_path}")

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    mod = _PACK_MODULES[pid]
    memes = [m for m in data.get("memes", []) if isinstance(m, dict) and "id" in m]
    for item in [*memes, data.get("idle")]:
        if not item:
            continue
        # Filtering and phone captions need stable keys across language changes.
        item["category_id"] = item["category"]
        item["name_en"] = item["name"]
        for field in ("name", "category", "rank"):
            if field in item:
                item[field] = tr(item[field])
        item["pose"] = item.get(f"pose_{get_language()}") or item.get("pose_en") or item.get("pose_vi", "")
    return PackSpec(
        id=pid,
        name=tr(data.get("name", pid)),
        short_name=str(data.get("short_name", pid)),
        brand_name=str(data.get("brand_name", "Meme Booth")),
        description=tr(data.get("description", "")),
        uses_phone=bool(data.get("uses_phone", False)),
        idle=data.get("idle"),
        memes=memes,
        face_meme_ids=mod.FACE_MEME_IDS,
        hand_gesture_labels=mod.HAND_MEME_GESTURE_LABELS,
        classify_fn=_PACK_CLASSIFIERS[pid],
        summarize_debug_gestures_fn=mod.summarize_debug_gestures,
        summarize_debug_gesture_ascii_fn=mod.summarize_debug_gesture_ascii,
    )


def list_packs(base_dir: Path | str | None = None) -> list[dict[str, Any]]:
    root = _root_dir(base_dir)
    out: list[dict[str, Any]] = []
    for pid in PACK_ORDER:
        if (root / "packs" / pid / "manifest.json").exists():
            out.append(load_pack(pid, root).summary_dict())
    return out

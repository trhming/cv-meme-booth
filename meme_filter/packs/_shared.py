"""Shared 3D face-plane geometry & Debug gesture summary helpers used across all Meme Packs."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from meme_filter.detector import DetectionResult, FrameSignals, HandFeatures


class FacePlaneGeometry:
    """Isotropic 2D face-relative distance + 3D depth separation helpers for one frame."""

    def __init__(self, signals: "FrameSignals"):
        self.face = signals.face
        self.pose = signals.pose
        self.aspect = max(0.5, float(getattr(signals, "aspect_ratio", 1.0) or 1.0))
        self.fw_iso = max(self.face.width * self.aspect, 0.04) if self.face is not None else 0.22

    def d_fw(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot((a[0] - b[0]) * self.aspect, a[1] - b[1]) / self.fw_iso

    def palm_ratio_to_face(self, h: "HandFeatures") -> float:
        face = self.face
        if face is None:
            return 0.5
        if len(h.landmarks) >= 18:
            d1 = math.hypot((h.wrist[0] - h.landmarks[9][0]) * self.aspect, h.wrist[1] - h.landmarks[9][1])
            d2 = math.hypot((h.landmarks[5][0] - h.landmarks[17][0]) * self.aspect, h.landmarks[5][1] - h.landmarks[17][1])
            iso_palm = max(d1, d2)
            if iso_palm > 0.01:
                return iso_palm / self.fw_iso
        return h.palm_size / max(face.width, 0.04)

    def hand_forward_dz_m(self, h: "HandFeatures") -> float:
        from meme_filter.detector import POSE_LEFT_WRIST, POSE_NOSE, POSE_RIGHT_WRIST

        pose = self.pose
        if pose is None or len(pose.world_landmarks) <= POSE_RIGHT_WRIST or len(pose.landmarks) <= POSE_RIGHT_WRIST:
            return 0.0
        nose_w = pose.world_landmarks[POSE_NOSE]
        best_idx = None
        best_d = 0.26
        for idx in (POSE_LEFT_WRIST, POSE_RIGHT_WRIST):
            pl = pose.landmarks[idx]
            if pl[2] < 0.45:
                continue
            d2 = math.hypot((h.wrist[0] - pl[0]) * self.aspect, h.wrist[1] - pl[1])
            if d2 < best_d:
                best_d = d2
                best_idx = idx
        if best_idx is None:
            return 0.0
        ww = pose.world_landmarks[best_idx]
        if ww[3] < 0.45 or nose_w[3] < 0.45:
            return 0.0
        return float(nose_w[2] - ww[2])

    def hand_at_face_plane(
        self,
        h: "HandFeatures",
        max_palm_ratio: float = 0.74,
        max_forward_m: float = 0.24,
    ) -> bool:
        return self.palm_ratio_to_face(h) <= max_palm_ratio and self.hand_forward_dz_m(h) <= max_forward_m


def summarize_pack_debug_gestures(
    result: "DetectionResult",
    resolve_label: Callable[[str | None, str, "FrameSignals"], str | None],
    extra_entries: Callable[["FrameSignals", set[str]], list[str]] | None = None,
) -> tuple[str, bool]:
    """Summarize active pack hand/object/arm gestures in native HaGRIDv2 style for Debug telemetry."""
    from meme_filter.detector import describe_hand_gesture

    sig = result.signals
    matched_parts: list[str] = []
    seen_ids: set[str] = set()

    for mid, conf, rsn in result.candidates[:2]:
        lbl = resolve_label(mid, rsn, sig)
        if mid in seen_ids or lbl is None:
            continue
        seen_ids.add(mid)
        matched_parts.append(f"{lbl} {conf:.0%}")

    for mid in (result.raw_meme_id, result.active_meme_id):
        lbl = resolve_label(mid, result.reason, sig)
        if mid and mid not in seen_ids and lbl is not None:
            seen_ids.add(mid)
            conf = result.confidence
            matched_parts.append(f"{lbl} {conf:.0%}" if conf > 0 else lbl)
            break

    if extra_entries is not None:
        matched_parts.extend(extra_entries(sig, seen_ids))

    if matched_parts:
        return ", ".join(matched_parts), True

    hand_parts: list[str] = [describe_hand_gesture(h) for h in sig.hands]
    return (", ".join(hand_parts) if hand_parts else "—"), False


def summarize_pack_debug_gesture_ascii(
    result: "DetectionResult",
    resolve_label: Callable[[str | None, str, "FrameSignals"], str | None],
    fallback: Callable[["FrameSignals"], str] | None = None,
) -> str:
    """Compact native HaGRIDv2-style gesture badge for OpenCV frame overlay."""
    sig = result.signals
    top_id = result.raw_meme_id or result.active_meme_id
    top_reason = result.reason
    top_conf = result.confidence
    if result.candidates and result.candidates[0][0] == top_id:
        top_conf = result.candidates[0][1]
        top_reason = result.candidates[0][2]
    lbl = resolve_label(top_id, top_reason, sig)
    if lbl:
        return f"{lbl} {top_conf:.0%}" if top_conf > 0 else lbl
    return fallback(sig) if fallback is not None else ""

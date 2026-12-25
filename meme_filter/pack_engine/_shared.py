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


def _is_upright_open_palm(h: "HandFeatures") -> bool:
    """True when an open palm is oriented upright (fingers pointing up, not sideways/downward)."""
    if not h.is_open_palm:
        return False
    dy = h.wrist[1] - h.middle_tip[1]
    dx = abs(h.middle_tip[0] - h.wrist[0])
    return dy > h.palm_size * 0.85 and dx <= dy * 1.05


def _palms_facing_camera_or_inward(h_left: "HandFeatures", h_right: "HandFeatures") -> bool:
    """Check that both upright palms face forward (or slightly inward toward each other), not flipped/crossed.

    In the Scorsese 'Absolute Cinema' pose, thumbs (lm[4]) sit on the inner side (toward the face)
    relative to pinkies (lm[20]) rather than flipped outward. Skipped cleanly when synthetic tests
    leave lm[4]/lm[20] collapsed at palm_center.
    """
    for side, h in (("left", h_left), ("right", h_right)):
        if len(h.landmarks) <= 20:
            continue
        tx, px = h.landmarks[4][0], h.landmarks[20][0]
        if abs(tx - px) < h.palm_size * 0.25:
            continue  # edge-on (angled inward ~45 deg) or synthetic placeholder landmarks
        if side == "left" and tx < px - h.palm_size * 0.35:
            return False
        if side == "right" and tx > px + h.palm_size * 0.35:
            return False
    return True


def detect_absolute_cinema(
    signals: "FrameSignals",
    hands_near_head: bool = False,
) -> tuple[float, str] | None:
    """Detect the true 'Absolute Cinema' W/goalpost pose (\\o/):

    1. Two-hand path: both palms open, upright, facing forward/inward, raised to shoulder/head height,
       spread wide on opposite sides of the face, with uncrossed upright forearms when Pose is present.
    2. Pose-Full fallback (only when < 2 hands are tracked, e.g. far from camera or near frame edge):
       uncrossed wrists raised to shoulder/head height, forearms angled upward (wrists above elbows),
       not folded inward over the chest, and any tracked hand must be an upright open palm.
    """
    from meme_filter.detector import (
        POSE_LEFT_ELBOW,
        POSE_LEFT_SHOULDER,
        POSE_LEFT_WRIST,
        POSE_RIGHT_ELBOW,
        POSE_RIGHT_SHOULDER,
        POSE_RIGHT_WRIST,
        _dist2d,
    )
    from meme_filter.i18n import tr

    face = signals.face
    hands = signals.hands
    pose = signals.pose

    pose_has_sw = False
    pose_uncrossed = True
    pose_forearms_ok = True
    ls = rs = le = re = lw = rw = None
    if pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
        ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
        le, re = pose.landmarks[POSE_LEFT_ELBOW], pose.landmarks[POSE_RIGHT_ELBOW]
        lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
        if all(p[2] > 0.55 for p in (ls, rs, lw, rw)):
            pose_has_sw = True
            pose_uncrossed = (lw[0] - rw[0]) * (ls[0] - rs[0]) > 0.0
            if not pose_uncrossed:
                return None
            if le[2] > 0.55 and re[2] > 0.55:
                forearms_up = (lw[1] < le[1] - 0.04) and (rw[1] < re[1] - 0.04)
                elbow_sep = abs(le[0] - re[0])
                wrist_sep = abs(lw[0] - rw[0])
                not_folded_in = wrist_sep >= elbow_sep * 0.72
                pose_forearms_ok = forearms_up and not_folded_in

    # Branch 1: Both hands tracked -> enforce true upright open-palm Scorsese geometry
    if len(hands) >= 2:
        h_left, h_right = sorted(hands[:2], key=lambda h: h.palm_center[0])
        sep_x = abs(h_right.palm_center[0] - h_left.palm_center[0])
        ref_y = face.chin[1] + (face.height * 0.10) if face else 0.52
        min_sep = (face.width * 1.60) if face else 0.32
        both_high = h_left.palm_center[1] <= ref_y and h_right.palm_center[1] <= ref_y
        both_upright_open = _is_upright_open_palm(h_left) and _is_upright_open_palm(h_right)
        palms_oriented = _palms_facing_camera_or_inward(h_left, h_right)
        opposite_sides = (
            face is None
            or (h_left.palm_center[0] < face.center[0] and h_right.palm_center[0] > face.center[0])
        )
        not_hugging_head = (
            face is None
            or (
                _dist2d(h_left.palm_center, face.center) > face.width * 0.78
                and _dist2d(h_right.palm_center, face.center) > face.width * 0.78
            )
        )
        if (
            both_high
            and both_upright_open
            and palms_oriented
            and opposite_sides
            and sep_x > min_sep
            and not_hugging_head
            and pose_forearms_ok
            and not hands_near_head
        ):
            conf = min(0.98, 0.86 + min(sep_x, 0.6) * 0.18)
            return conf, tr("Both hands raised and spread apart (sep={:.2f})", sep_x)
        # When both hands are clearly visible and fail upright open-palm geometry (e.g. fists/folded/sideways),
        # never let Pose-Full override the hand evidence.
        return None

    # Branch 2: Pose-Full W-pose fallback when < 2 hands are tracked (far from camera / edge of frame)
    if pose_has_sw and pose_uncrossed and pose_forearms_ok and not hands_near_head:
        if hands and not all(_is_upright_open_palm(h) for h in hands):
            return None
        if all(p[2] > 0.60 for p in (ls, rs, lw, rw)):
            shoulder_w = max(abs(ls[0] - rs[0]), 0.12)
            wrist_sep = abs(lw[0] - rw[0])
            wrists_high = lw[1] < ls[1] + 0.02 and rw[1] < rs[1] + 0.02
            if wrists_high and wrist_sep > shoulder_w * 1.45:
                return 0.86, tr("Both hands at shoulder height (Pose Full)")

    return None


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

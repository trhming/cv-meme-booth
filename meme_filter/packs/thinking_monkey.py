"""Thinking Monkey 17+1 Pack rules & Debug gesture labels (2 YOLO objects + 8 hand/pose + 7 faces)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from meme_filter.i18n import tr
from meme_filter.hand_gesture_ml import (
    HAGRID_HOLY_CLASSES,
    HAGRID_MIDDLE_CLASSES,
    HAGRID_MUTE_CLASSES,
    HAGRID_POINT_UP_CLASSES,
    HAGRID_THUMBS_UP_CLASSES,
    HAGRID_VICTORY_CLASSES,
    hagrid_group_score,
)
from meme_filter.personal_model import THINKING_MONKEY_FACE_MEME_IDS, PersonalBaseline

if TYPE_CHECKING:
    from meme_filter.detector import DetectionResult, FrameSignals, HandFeatures

FACE_MEME_IDS = THINKING_MONKEY_FACE_MEME_IDS

# Native HaGRIDv2 class names (and matching snake_case context poses) for Thinking Monkey hand/object/pose memes
HAND_MEME_GESTURE_LABELS: dict[str, str] = {
    "monkey_holding_cup": "holding_cup",
    "monkey_holding_phone": "holding_phone",
    "monkey_absolute_cinema": "hands_up",
    "monkey_shy_polite": "holy",
    "monkey_thinking": "finger_on_chin",
    "monkey_shushing": "mute",
    "monkey_idea": "one",
    "monkey_thumbs_up": "like",
    "monkey_peace_out": "peace",
    "monkey_middle_finger": "middle_finger",
}


def _resolve_hand_gesture_label(mid: str | None, reason: str, sig: "FrameSignals") -> str | None:
    from meme_filter.detector import POSE_LEFT_SHOULDER, POSE_LEFT_WRIST, POSE_RIGHT_SHOULDER, POSE_RIGHT_WRIST

    if not mid:
        return None
    if mid in HAND_MEME_GESTURE_LABELS:
        return HAND_MEME_GESTURE_LABELS[mid]
    if mid == "monkey_angry":
        if "Khoanh" in (reason or ""):
            return "arms_crossed"
        pose = sig.pose
        if pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
            ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
            lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
            if all(p[2] > 0.58 for p in (ls, rs, lw, rw)):
                sw = max(abs(ls[0] - rs[0]), 0.10)
                if (lw[0] - rw[0]) * (ls[0] - rs[0]) < -0.05 * sw:
                    return "arms_crossed"
    return None


def summarize_debug_gestures(result: "DetectionResult") -> tuple[str, bool]:
    """Summarize active Thinking Monkey hand/object/arm gestures in native HaGRIDv2 style for Debug telemetry."""
    from meme_filter.detector import describe_hand_gesture

    sig = result.signals
    matched_parts: list[str] = []
    seen_ids: set[str] = set()

    for mid, conf, rsn in result.candidates[:2]:
        lbl = _resolve_hand_gesture_label(mid, rsn, sig)
        if mid in seen_ids or lbl is None:
            continue
        seen_ids.add(mid)
        matched_parts.append(f"{lbl} {conf:.0%}")

    for mid in (result.raw_meme_id, result.active_meme_id):
        lbl = _resolve_hand_gesture_label(mid, result.reason, sig)
        if mid and mid not in seen_ids and lbl is not None:
            seen_ids.add(mid)
            conf = result.confidence
            matched_parts.append(f"{lbl} {conf:.0%}" if conf > 0 else lbl)
            break

    if matched_parts:
        return ", ".join(matched_parts), True

    hand_parts: list[str] = [describe_hand_gesture(h) for h in sig.hands]
    return (", ".join(hand_parts) if hand_parts else "—"), False


def summarize_debug_gesture_ascii(result: "DetectionResult") -> str:
    """Compact native HaGRIDv2-style gesture badge for OpenCV frame overlay (Thinking Monkey pack)."""
    sig = result.signals
    top_id = result.raw_meme_id or result.active_meme_id
    top_reason = result.reason
    top_conf = result.confidence
    if result.candidates and result.candidates[0][0] == top_id:
        top_conf = result.candidates[0][1]
        top_reason = result.candidates[0][2]
    lbl = _resolve_hand_gesture_label(top_id, top_reason, sig)
    if lbl:
        return f"{lbl} {top_conf:.0%}" if top_conf > 0 else lbl
    return ""


def classify_thinking_monkey(
    signals: "FrameSignals",
    baseline: PersonalBaseline | None = None,
    face_expressions_enabled: bool = True,
) -> tuple[str | None, float, str, list[tuple[str, float, str]]]:
    """Strict Priority-Ordered Classifier for all 17 non-overlapping Thinking Monkey variants."""
    from meme_filter.detector import (
        POSE_LEFT_ELBOW,
        POSE_LEFT_SHOULDER,
        POSE_LEFT_WRIST,
        POSE_NOSE,
        POSE_RIGHT_ELBOW,
        POSE_RIGHT_SHOULDER,
        POSE_RIGHT_WRIST,
        _dist2d,
        is_cup_held,
    )

    base = baseline or PersonalBaseline()
    face = signals.face
    hands = signals.hands
    pose = signals.pose
    cups = signals.cups
    phones = signals.phones
    bs = face.blendshapes if face else {}

    jaw_open = bs.get("jawOpen", 0.0)
    jaw_delta = max(0.0, jaw_open - base.jaw_open)
    mouth_pucker = bs.get("mouthPucker", 0.0)
    pucker_delta = max(0.0, mouth_pucker - base.mouth_pucker)
    mouth_press = max(bs.get("mouthPressLeft", 0.0), bs.get("mouthPressRight", 0.0))
    press_delta = max(0.0, mouth_press - base.mouth_press)
    smile = (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) * 0.5
    smile_delta = max(0.0, smile - base.smile)
    blink_l = bs.get("eyeBlinkLeft", 0.0)
    blink_r = bs.get("eyeBlinkRight", 0.0)
    tongue_out = bs.get("tongueOut", 0.0)

    brow_l_raw = bs.get("browOuterUpLeft", 0.0)
    brow_r_raw = bs.get("browOuterUpRight", 0.0)
    brow_in_raw = bs.get("browInnerUp", 0.0)
    brow_down_raw = (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0)) * 0.5
    brow_l_d = max(0.0, brow_l_raw - base.brow_l)
    brow_r_d = max(0.0, brow_r_raw - base.brow_r)
    brow_in_d = max(0.0, brow_in_raw - base.brow_in)
    brow_down_d = max(0.0, brow_down_raw - base.brow_down)

    eye_look_left = (bs.get("eyeLookOutLeft", 0.0) + bs.get("eyeLookInRight", 0.0)) * 0.5
    eye_look_right = (bs.get("eyeLookOutRight", 0.0) + bs.get("eyeLookInLeft", 0.0)) * 0.5
    gaze_l_d = max(0.0, eye_look_left - base.eye_look_left)
    gaze_r_d = max(0.0, eye_look_right - base.eye_look_right)

    candidates: list[tuple[str, float, str]] = []

    def add(mid: str, score: float, reason: str):
        candidates.append((mid, min(1.0, max(0.0, score)), reason))

    # =========================================================================
    # TIER 1: STRICT HELD-OBJECT TRIGGERS (YOLO11n ONNX: Cup & Cell Phone)
    # =========================================================================
    cup_held = signals.cup_is_held or is_cup_held(cups, hands, pose)
    phone_held = signals.phone_is_held or is_cup_held(phones, hands, pose)
    if cups and cup_held:
        best_cup = max(cups, key=lambda c: c.score)
        conf = min(0.99, 0.76 + best_cup.score * 0.22)
        add("monkey_holding_cup", conf, tr("YOLO detected a cup in hand ({} {:.0%})", best_cup.label, best_cup.score))
    if phones and phone_held:
        best_phone = max(phones, key=lambda p: p.score)
        conf = min(0.99, 0.76 + best_phone.score * 0.22)
        add("monkey_holding_phone", conf, tr("YOLO detected a phone in hand ({:.0%})", best_phone.score))
    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[0]
        return top[0], top[1], top[2], candidates

    aspect = max(0.5, float(getattr(signals, "aspect_ratio", 1.0) or 1.0))
    fw_iso = max(face.width * aspect, 0.04) if face is not None else 0.22

    def d_fw(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot((a[0] - b[0]) * aspect, a[1] - b[1]) / fw_iso

    def palm_ratio_to_face(h: "HandFeatures") -> float:
        if face is None:
            return 0.5
        if len(h.landmarks) >= 18:
            d1 = math.hypot((h.wrist[0] - h.landmarks[9][0]) * aspect, h.wrist[1] - h.landmarks[9][1])
            d2 = math.hypot((h.landmarks[5][0] - h.landmarks[17][0]) * aspect, h.landmarks[5][1] - h.landmarks[17][1])
            iso_palm = max(d1, d2)
            if iso_palm > 0.01:
                return iso_palm / fw_iso
        return h.palm_size / max(face.width, 0.04)

    def hand_forward_dz_m(h: "HandFeatures") -> float:
        if pose is None or len(pose.world_landmarks) <= POSE_RIGHT_WRIST or len(pose.landmarks) <= POSE_RIGHT_WRIST:
            return 0.0
        nose_w = pose.world_landmarks[POSE_NOSE]
        best_idx = None
        best_d = 0.26
        for idx in (POSE_LEFT_WRIST, POSE_RIGHT_WRIST):
            pl = pose.landmarks[idx]
            if pl[2] < 0.45:
                continue
            d2 = math.hypot((h.wrist[0] - pl[0]) * aspect, h.wrist[1] - pl[1])
            if d2 < best_d:
                best_d = d2
                best_idx = idx
        if best_idx is None:
            return 0.0
        ww = pose.world_landmarks[best_idx]
        if ww[3] < 0.45 or nose_w[3] < 0.45:
            return 0.0
        return float(nose_w[2] - ww[2])

    def hand_at_face_plane(h: "HandFeatures", max_palm_ratio: float = 0.74, max_forward_m: float = 0.24) -> bool:
        return palm_ratio_to_face(h) <= max_palm_ratio and hand_forward_dz_m(h) <= max_forward_m

    # =========================================================================
    # TIER 2: TWO-HAND & UPPER-BODY POSES
    # =========================================================================
    if any(h.is_middle_only and h.palm_center[1] <= 0.92 for h in hands):
        mid_hands = [h for h in hands if h.is_middle_only and h.palm_center[1] <= 0.92]
        n_mid = len(mid_hands)
        p_mid = max(hagrid_group_score(h.ml_gesture_scores, HAGRID_MIDDLE_CLASSES) for h in mid_hands)
        conf = max(0.95 if n_mid >= 2 else 0.91, p_mid)
        tag = f" (HaGRIDv2 {p_mid:.0%})" if p_mid >= 0.45 else ""
        add("monkey_middle_finger", conf, tr("Middle fingers raised: {}{}", n_mid, tag))
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[0]
        return top[0], top[1], top[2], candidates

    cinema_hit = False
    if len(hands) >= 2:
        h0, h1 = hands[0], hands[1]
        sep_x = abs(h0.palm_center[0] - h1.palm_center[0])
        ref_y = face.chin[1] + (face.height * 0.10) if face else 0.52
        min_sep = (face.width * 1.60) if face else 0.32
        both_high = h0.palm_center[1] <= ref_y and h1.palm_center[1] <= ref_y
        both_open = h0.is_open_palm and h1.is_open_palm
        not_hugging_head = (
            face is None
            or (
                _dist2d(h0.palm_center, face.center) > face.width * 0.78
                and _dist2d(h1.palm_center, face.center) > face.width * 0.78
            )
        )
        if both_high and both_open and sep_x > min_sep and not_hugging_head:
            cinema_hit = True
            conf = min(0.98, 0.86 + min(sep_x, 0.6) * 0.18)
            add("monkey_absolute_cinema", conf, tr("Both hands raised and spread apart (sep={:.2f})", sep_x))

    if not cinema_hit and pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
        ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
        lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
        if all(p[2] > 0.60 for p in (ls, rs, lw, rw)):
            shoulder_w = max(abs(ls[0] - rs[0]), 0.12)
            wrist_sep = abs(lw[0] - rw[0])
            wrists_high = lw[1] < ls[1] + 0.02 and rw[1] < rs[1] + 0.02
            if wrists_high and wrist_sep > shoulder_w * 1.50:
                add("monkey_absolute_cinema", 0.84, tr("Both hands at shoulder height (Pose Full)"))

    if len(hands) >= 2:
        h0, h1 = hands[0], hands[1]
        palm_d = _dist2d(h0.palm_center, h1.palm_center)
        tip_d = _dist2d(h0.middle_tip, h1.middle_tip)
        avg_palm = (h0.palm_size + h1.palm_size) * 0.5
        below_nose = face is None or (h0.palm_center[1] > face.nose[1] and h1.palm_center[1] > face.nose[1])
        if below_nose and (palm_d < avg_palm * 1.35 or tip_d < avg_palm * 0.88):
            p_holy = max(
                hagrid_group_score(h0.ml_gesture_scores, HAGRID_HOLY_CLASSES),
                hagrid_group_score(h1.ml_gesture_scores, HAGRID_HOLY_CLASSES),
            )
            tag = f" (HaGRIDv2 holy {p_holy:.0%})" if p_holy >= 0.45 else ""
            add("monkey_shy_polite", max(0.90, p_holy), tr("Hands clasped politely in front of chest{}", tag))

    if not candidates and pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
        ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
        le, re = pose.landmarks[POSE_LEFT_ELBOW], pose.landmarks[POSE_RIGHT_ELBOW]
        lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
        if all(p[2] > 0.58 for p in (ls, rs, le, re, lw, rw)):
            sw = max(abs(ls[0] - rs[0]), 0.10)
            sh_y = (ls[1] + rs[1]) * 0.5
            crossed = (lw[0] - rw[0]) * (ls[0] - rs[0]) < -0.05 * sw
            wrists_chest_band = (
                sh_y + 0.04 <= lw[1] <= sh_y + sw * 1.15
                and sh_y + 0.04 <= rw[1] <= sh_y + sw * 1.15
            )
            elbows_below_shoulders = le[1] > ls[1] + 0.08 and re[1] > rs[1] + 0.08
            wrists_above_elbows = lw[1] <= le[1] + 0.06 and rw[1] <= re[1] + 0.06
            if crossed and wrists_chest_band and elbows_below_shoulders and wrists_above_elbows and smile_delta < 0.25:
                add("monkey_angry", 0.88, tr("Arms crossed (Pose Full)"))

    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[0]
        return top[0], top[1], top[2], candidates

    # =========================================================================
    # TIER 3: ONE-HAND + FACE RELATIVE POSES (Thinking vs Shushing)
    # =========================================================================
    if face is not None and hands:
        fw = max(face.width, 0.04)
        fh = max(face.height, 0.04)
        for h in hands:
            if not hand_at_face_plane(h, max_palm_ratio=0.74, max_forward_m=0.24):
                continue
            if d_fw(h.palm_center, face.center) > 1.15:
                continue

            tip = h.index_tip
            d_mouth_center = d_fw(tip, face.mouth_center)
            d_mouth_corner = min(d_fw(tip, face.mouth_left), d_fw(tip, face.mouth_right))
            d_chin = d_fw(tip, face.chin)

            centered_on_lips = abs(tip[0] - face.mouth_center[0]) / fw <= 0.16
            in_lips_band = (face.nose[1] - fh * 0.06) <= tip[1] <= (face.chin[1] + fh * 0.02)
            in_chin_band = (face.nose[1] - fh * 0.02) <= tip[1] <= (face.chin[1] + fh * 0.14)

            p_mute = hagrid_group_score(h.ml_gesture_scores, HAGRID_MUTE_CLASSES)
            shush_angle_lim = 28.0 if p_mute >= 0.55 else 22.0
            if (
                h.is_index_only
                and (h.index_pointing_up or p_mute >= 0.55)
                and h.index_angle_deg < shush_angle_lim
                and d_mouth_center <= 0.26
                and centered_on_lips
                and in_lips_band
            ):
                m_tag = f", HaGRIDv2 mute {p_mute:.0%}" if p_mute >= 0.45 else ""
                add("monkey_shushing", max(0.92, p_mute), tr("Index finger upright against lips ({:.0f}°{})", h.index_angle_deg, m_tag))
            elif (
                (h.is_index_only or (h.index_extended and not h.pinky_extended and not h.ring_extended))
                and (not h.is_peace_sign)
                and (not h.is_ok_pinch)
                and (not h.is_open_palm)
                and min(d_mouth_center, d_mouth_corner, d_chin) <= 0.30
                and in_chin_band
                and (h.index_angle_deg >= 24.0 or not centered_on_lips or d_chin < d_mouth_center)
            ):
                add("monkey_thinking", 0.90, tr("Index finger at mouth or chin ({:.0f}°)", h.index_angle_deg))

    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[0]
        return top[0], top[1], top[2], candidates

    # =========================================================================
    # TIER 4: ONE-HAND DISTINCT GESTURES (Peace, Thumbs Up, Idea Pointing Up)
    # =========================================================================
    for h in hands:
        if h.palm_center[1] > 0.92:
            continue

        if h.is_peace_sign:
            ml_s = hagrid_group_score(h.ml_gesture_scores, HAGRID_VICTORY_CLASSES)
            tag = f"HaGRIDv2 peace {ml_s:.0%}" if ml_s >= 0.45 else "peace"
            add("monkey_peace_out", max(0.90, ml_s), tr("Peace sign ({})", tag))
        if h.is_thumbs_up:
            ml_s = hagrid_group_score(h.ml_gesture_scores, HAGRID_THUMBS_UP_CLASSES)
            tag = f"HaGRIDv2 like {ml_s:.0%}" if ml_s >= 0.45 else "like"
            add("monkey_thumbs_up", max(0.92, ml_s), tr("Thumbs up ({})", tag))
        if h.is_index_only:
            away_from_face = (
                face is None
                or d_fw(h.index_tip, face.center) > 0.72
                or not hand_at_face_plane(h, max_palm_ratio=0.74, max_forward_m=0.24)
            )
            p_up = hagrid_group_score(h.ml_gesture_scores, HAGRID_POINT_UP_CLASSES)
            pointing_skyward = (
                h.index_pointing_up
                or p_up >= 0.50
                or h.index_angle_deg <= 55.0
            )
            if away_from_face and pointing_skyward:
                tag = f" (HaGRIDv2 {p_up:.0%})" if p_up >= 0.45 else ""
                add("monkey_idea", max(0.89, p_up), tr("Index finger pointing up (Eureka!){}", tag))

    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[0]
        return top[0], top[1], top[2], candidates

    # =========================================================================
    # TIER 5: 7 FACIAL EXPRESSION MONKEYS (0 hands + Speech Gate + EmotiEffLib + LibreFace AU)
    # =========================================================================
    if face_expressions_enabled and face is not None and len(hands) == 0:
        if signals.is_talking:
            return None, 0.0, tr("Speaking (expression detection paused)..."), []

        fx = signals.face_expr
        has_emo = fx is not None and fx.has_emotion
        has_au = fx is not None and fx.has_au

        emo_surp = fx.emotions.get("Surprise", 0.0) if has_emo else 0.0
        emo_fear = fx.emotions.get("Fear", 0.0) if has_emo else 0.0
        emo_hap = fx.emotions.get("Happiness", 0.0) if has_emo else 0.0
        emo_ang = fx.emotions.get("Anger", 0.0) if has_emo else 0.0
        emo_disg = fx.emotions.get("Disgust", 0.0) if has_emo else 0.0
        emo_cont = fx.emotions.get("Contempt", 0.0) if has_emo else 0.0
        emo_neu = fx.emotions.get("Neutral", 0.0) if has_emo else 0.0
        arousal = fx.arousal if has_emo else 0.0

        au_pre = fx.au_presence if has_au else {}
        au_int = fx.au_intensity if has_au else {}
        au1_p = au_pre.get(1, 0.0)
        au2_p = au_pre.get(2, 0.0)
        au4_p = au_pre.get(4, 0.0)
        au6_p = au_pre.get(6, 0.0)
        au7_p = au_pre.get(7, 0.0)
        au12_p = au_pre.get(12, 0.0)
        au23_p = au_pre.get(23, 0.0)
        au24_p = au_pre.get(24, 0.0)

        au4_i = au_int.get(4, 0.0)
        au5_i = au_int.get(5, 0.0)
        au25_i = au_int.get(25, 0.0)
        au26_i = au_int.get(26, 0.0)

        squint_l = bs.get("eyeSquintLeft", 0.0)
        squint_r = bs.get("eyeSquintRight", 0.0)
        zoom_ratio = face.height / max(base.face_height, 0.12)
        pitch_delta = face.pitch_deg - base.pitch_deg
        yaw_abs = abs(face.yaw_deg - base.yaw_deg)
        iris_delta = abs(face.iris_gaze_x - base.iris_gaze_x)

        has_tongue = fx is not None and fx.has_tongue
        tongue_ml = fx.tongue_out_score if has_tongue else 0.0
        mouth_dark = fx.mouth_dark_frac if has_tongue else 0.0
        lip_gap = (
            abs(face.landmarks[14][1] - face.landmarks[13][1]) / max(face.height, 0.04)
            if len(face.landmarks) > 14
            else 0.0
        )
        mouth_parted = (jaw_open >= 0.07) or (lip_gap >= 0.04)
        # Guard against wide-open dark shocked/screaming O-mouths (e.g. dark hollow throat cavity)
        is_dark_shock_hole = has_tongue and (
            mouth_dark >= 0.45 or ((emo_surp + emo_fear) >= 0.65 and mouth_dark >= 0.30)
        )
        tongue_active = (
            (has_tongue and mouth_parted and tongue_ml >= 0.65 and not is_dark_shock_hole)
            or (tongue_out >= 0.42)
        )
        if tongue_active:
            t_sc = tongue_ml if (has_tongue and tongue_ml >= 0.65 and not is_dark_shock_hole) else tongue_out
            conf = min(0.97, 0.80 + max(0.0, t_sc - 0.50) * 0.34)
            tag = f"ONNX tongue={t_sc:.0%}" if (has_tongue and not is_dark_shock_hole and tongue_ml >= 0.65) else f"tongueOut={t_sc:.2f}"
            add("monkey_tongue_out", conf, tr("Tongue out ({})", tag))

        close_zoom = (zoom_ratio >= 1.32) if base.calibrated else (face.height >= 0.46)
        demonic_eyes = (
            max(brow_l_d, brow_r_d, brow_in_d) >= 0.22
            or (has_au and (au1_p >= 0.45 or au2_p >= 0.45 or au5_i >= 0.85))
        )
        if close_zoom and demonic_eyes and jaw_open < 0.14 and pitch_delta <= 10.0 and not tongue_active:
            conf = min(0.96, 0.82 + max(0.0, zoom_ratio - 1.25) * 0.25)
            add("monkey_demonic", conf, tr("Close to camera ({:.2f}x) with wide eyes", zoom_ratio))

        blink_max = max(blink_l, blink_r)
        blink_min = min(blink_l, blink_r)
        blink_asym = abs(blink_l - blink_r)
        if (
            blink_max >= 0.56
            and blink_min <= 0.24
            and blink_asym >= 0.34
            and jaw_open < 0.14
            and not tongue_active
        ):
            side = tr("left") if blink_l > blink_r else tr("right")
            conf = min(0.95, 0.80 + min(blink_asym, 0.6) * 0.24)
            add("monkey_winking", conf, tr("Winking {} (asym={:.2f})", side, blink_asym))

        eyes_shut_sustain = (blink_l >= 0.56 and blink_r >= 0.56 and signals.eyes_closed_duration >= 0.24)
        eyes_squint_hard = (squint_l >= 0.48 and squint_r >= 0.48 and blink_l >= 0.45 and blink_r >= 0.45)
        lips_suppressed = (
            pucker_delta >= 0.25
            or press_delta >= 0.22
            or (has_au and (au23_p >= 0.45 or au24_p >= 0.45 or (au12_p >= 0.45 and jaw_open < 0.06)))
        )
        speed_au_ok = (not has_au) or (au7_p >= 0.48 or au6_p >= 0.42)
        speed_emo_ok = (not has_emo) or (emo_neu < 0.58)
        if (
            (eyes_shut_sustain or eyes_squint_hard)
            and lips_suppressed
            and jaw_open < 0.10
            and not tongue_active
            and speed_au_ok
            and speed_emo_ok
        ):
            conf = min(0.95, 0.80 + (au7_p * 0.10 if has_au else 0.06))
            au_tag = f"AU7={au7_p:.2f} AU6={au6_p:.2f}" if has_au else "squint+pucker"
            add("monkey_speed_laugh", conf, tr("Eyes squeezed shut with lips pressed together ({})", au_tag))

        shock_brow = (
            max(brow_in_d, brow_l_d, brow_r_d) >= 0.24
            or (has_au and (au1_p >= 0.50 or au2_p >= 0.50 or au5_i >= 0.75))
        )
        shock_emo_ok = (not has_emo) or ((emo_surp + emo_fear) >= 0.40 and emo_hap < 0.40 and arousal >= 0.18)
        shock_au_ok = (not has_au) or (au1_p >= 0.45 or au2_p >= 0.45 or au5_i >= 0.70 or au25_i >= 0.65 or au26_i >= 0.55)
        if jaw_delta >= 0.24 and jaw_open >= 0.26 and shock_brow and shock_emo_ok and shock_au_ok and not tongue_active:
            conf = min(0.96, 0.76 + (emo_surp + emo_fear) * 0.16 + min(jaw_open, 0.6) * 0.12)
            tag = f"{fx.top_emotion} {fx.top_emotion_score:.0%}, AU5={au5_i:.1f}" if (has_emo and has_au) else f"jaw={jaw_open:.2f}"
            add("monkey_shocked", conf, tr("Shocked O-shaped mouth ({})", tag))

        angry_brow = (brow_down_d >= 0.22 and brow_down_raw >= 0.26) or (
            has_au and (au4_p >= max(0.55, base.au4_pre + 0.32) or au4_i >= 1.25)
        )
        angry_emo_ok = (not has_emo) or (
            (emo_ang + emo_disg + emo_cont * 0.5) >= 0.42 and emo_hap < 0.25 and emo_neu < 0.60
        )
        angry_au_ok = (not has_au) or (au4_p >= 0.45 or au4_i >= 0.90)
        if (
            angry_brow
            and angry_emo_ok
            and angry_au_ok
            and blink_l < 0.45
            and blink_r < 0.45
            and jaw_open < 0.14
            and smile_delta < 0.20
            and not tongue_active
            and not close_zoom
        ):
            conf = min(0.95, 0.77 + min(brow_down_raw, 0.7) * 0.18 + (0.08 if emo_ang >= 0.45 else 0.0))
            tag = f"Anger {emo_ang:.0%}, AU4={au4_p:.2f}" if (has_emo and has_au) else f"browDown={brow_down_raw:.2f}"
            add("monkey_angry", conf, tr("Angry frown ({})", tag))

        gaze_bs_strong = max(gaze_l_d, gaze_r_d) >= 0.34 and max(eye_look_left, eye_look_right) >= 0.46
        gaze_iris_strong = iris_delta >= 0.23 and max(eye_look_left, eye_look_right) >= 0.30
        if (
            yaw_abs <= 18.0
            and (gaze_bs_strong or gaze_iris_strong)
            and blink_l < 0.45
            and blink_r < 0.45
            and jaw_open < 0.12
            and not tongue_active
            and ((not has_emo) or emo_hap < 0.55)
        ):
            side = tr("left") if (eye_look_left > eye_look_right) else tr("right")
            conf = min(0.94, 0.78 + max(max(gaze_l_d, gaze_r_d), iris_delta) * 0.25)
            add("monkey_side_eye", conf, tr("Looking far {} (iris={:.2f})", side, iris_delta))

        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            top = candidates[0]
            return top[0], top[1], top[2], candidates

    return None, 0.0, tr("Staring Monkey (waiting for a gesture, cup, phone or expression)..."), []

"""Classic 21-Meme Pack rules & Debug gesture labels (15 hand/pose/cup + 6 EmotiEffLib/LibreFace AU faces)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from meme_filter.i18n import tr
from meme_filter.hand_gesture_ml import (
    HAGRID_FIST_CLASSES,
    HAGRID_HOLY_CLASSES,
    HAGRID_MUTE_CLASSES,
    HAGRID_OK_CLASSES,
    HAGRID_POINT_CLASSES,
    HAGRID_THUMBS_UP_CLASSES,
    HAGRID_VICTORY_CLASSES,
    hagrid_group_score,
)
from meme_filter.personal_model import CLASSIC_FACE_MEME_IDS, PersonalBaseline

if TYPE_CHECKING:
    from meme_filter.detector import DetectionResult, FrameSignals, HandFeatures

FACE_MEME_IDS = CLASSIC_FACE_MEME_IDS

# Native HaGRIDv2 class names (and matching snake_case context poses) for Classic hand/arm/cup memes
HAND_MEME_GESTURE_LABELS: dict[str, str] = {
    "absolute_cinema": "hands_up",
    "shocked_black_guy": "hands_on_head",
    "thinking_monkey": "finger_on_chin",
    "shushing": "mute",
    "roll_safe": "finger_at_temple",
    "thumbs_up_cat": "like",
    "peace_out": "peace",
    "success_kid": "fist",
    "leo_pointing": "point",
    "one_does_not_simply": "ok",
    "trade_offer": "holy",
    "khaby_lame": "palms_low",
    "six_seven_kid": "six_seven",
    "disappointed_fan": "hands_on_hips",
    "hide_the_pain_harold": "holding_cup",
}


def summarize_debug_gestures(result: "DetectionResult") -> tuple[str, bool]:
    """Summarize active Classic hand/arm/cup meme gestures in native HaGRIDv2 style for Debug telemetry."""
    from meme_filter.detector import describe_hand_gesture

    sig = result.signals
    matched_parts: list[str] = []
    seen_ids: set[str] = set()

    for mid, conf, _ in result.candidates[:2]:
        if mid in seen_ids or mid not in HAND_MEME_GESTURE_LABELS:
            continue
        seen_ids.add(mid)
        matched_parts.append(f"{HAND_MEME_GESTURE_LABELS[mid]} {conf:.0%}")

    for mid in (result.raw_meme_id, result.active_meme_id):
        if mid and mid not in seen_ids and mid in HAND_MEME_GESTURE_LABELS:
            seen_ids.add(mid)
            conf = result.confidence
            lbl = HAND_MEME_GESTURE_LABELS[mid]
            matched_parts.append(f"{lbl} {conf:.0%}" if conf > 0 else lbl)
            break

    if "six_seven_kid" not in seen_ids and sig.six_seven_score >= 0.35:
        matched_parts.append(f"six_seven {sig.six_seven_score:.0%}")

    if matched_parts:
        return ", ".join(matched_parts), True

    hand_parts: list[str] = [describe_hand_gesture(h) for h in sig.hands]
    return (", ".join(hand_parts) if hand_parts else "—"), False


def summarize_debug_gesture_ascii(result: "DetectionResult") -> str:
    """Compact native HaGRIDv2-style gesture badge for OpenCV frame overlay (Classic pack)."""
    sig = result.signals
    top_id = result.raw_meme_id or result.active_meme_id
    if top_id and top_id in HAND_MEME_GESTURE_LABELS:
        lbl = HAND_MEME_GESTURE_LABELS[top_id]
        conf = result.confidence
        if result.candidates and result.candidates[0][0] == top_id:
            conf = result.candidates[0][1]
        return f"{lbl} {conf:.0%}" if conf > 0 else lbl
    if sig.six_seven_score >= 0.35:
        return f"six_seven {sig.six_seven_score:.0%}"
    return ""


def classify_classic(
    signals: "FrameSignals",
    baseline: PersonalBaseline | None = None,
    face_expressions_enabled: bool = True,
) -> tuple[str | None, float, str, list[tuple[str, float, str]]]:
    """V3 Strict Priority-Ordered Classic 21-Meme Classifier."""
    from meme_filter.detector import (
        LM_INNER_LIP_LEFT,
        LM_INNER_LIP_RIGHT,
        LM_MOUTH_BOTTOM,
        LM_MOUTH_TOP,
        POSE_LEFT_EAR,
        POSE_LEFT_ELBOW,
        POSE_LEFT_HIP,
        POSE_LEFT_SHOULDER,
        POSE_LEFT_WRIST,
        POSE_NOSE,
        POSE_RIGHT_EAR,
        POSE_RIGHT_ELBOW,
        POSE_RIGHT_HIP,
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
    bs = face.blendshapes if face else {}

    jaw_open = bs.get("jawOpen", 0.0)
    jaw_delta = max(0.0, jaw_open - base.jaw_open)
    mouth_funnel = bs.get("mouthFunnel", 0.0)
    mouth_pucker = bs.get("mouthPucker", 0.0)
    pucker_delta = max(0.0, mouth_pucker - base.mouth_pucker)
    mouth_press = max(bs.get("mouthPressLeft", 0.0), bs.get("mouthPressRight", 0.0))
    press_delta = max(0.0, mouth_press - base.mouth_press)
    smile = (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) * 0.5
    smile_delta = max(0.0, smile - base.smile)
    blink_l = bs.get("eyeBlinkLeft", 0.0)
    blink_r = bs.get("eyeBlinkRight", 0.0)

    brow_l_raw = bs.get("browOuterUpLeft", 0.0)
    brow_r_raw = bs.get("browOuterUpRight", 0.0)
    brow_in_raw = bs.get("browInnerUp", 0.0)
    brow_l_d = max(0.0, brow_l_raw - base.brow_l)
    brow_r_d = max(0.0, brow_r_raw - base.brow_r)
    brow_in_d = max(0.0, brow_in_raw - base.brow_in)

    eye_look_left = (bs.get("eyeLookOutLeft", 0.0) + bs.get("eyeLookInRight", 0.0)) * 0.5
    eye_look_right = (bs.get("eyeLookOutRight", 0.0) + bs.get("eyeLookInLeft", 0.0)) * 0.5
    gaze_l_d = max(0.0, eye_look_left - base.eye_look_left)
    gaze_r_d = max(0.0, eye_look_right - base.eye_look_right)

    candidates: list[tuple[str, float, str]] = []

    def add(mid: str, score: float, reason: str):
        candidates.append((mid, min(1.0, max(0.0, score)), reason))

    # =========================================================================
    # TIER 1: STRICT HELD-CUP OBJECT TRIGGER — Hide the Pain Harold
    # =========================================================================
    cup_held = signals.cup_is_held or is_cup_held(cups, hands, pose)
    if cups and cup_held:
        best_cup = max(cups, key=lambda c: c.score)
        conf = min(0.99, 0.76 + best_cup.score * 0.22)
        why = tr("YOLO detected a cup in hand ({} {:.0%})", best_cup.label, best_cup.score)
        add("hide_the_pain_harold", conf, why)
        return "hide_the_pain_harold", conf, why, candidates

    # =========================================================================
    # TIER 2: DYNAMIC 2-HAND MOTION — 6-7 Kid
    # =========================================================================
    if signals.six_seven_score >= 0.66:
        conf = min(0.98, 0.76 + signals.six_seven_score * 0.22)
        why = tr("Alternating 6-7 hand motion ({:.0%})", signals.six_seven_score)
        add("six_seven_kid", conf, why)
        return "six_seven_kid", conf, why, candidates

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
    # TIER 3: TWO-HAND & FULL-BODY POSES
    # =========================================================================
    hands_near_head = False
    if face is not None:
        if len(hands) >= 2:
            near_cnt = sum(
                1
                for h in hands
                if d_fw(h.palm_center, face.center) <= 0.92
                and 0.30 <= abs(h.palm_center[0] - face.center[0]) / max(face.width, 0.04) <= 0.90
                and (face.forehead[1] - face.height * 0.14) <= h.palm_center[1] <= (face.chin[1] + face.height * 0.06)
                and hand_at_face_plane(h, max_palm_ratio=0.80, max_forward_m=0.25)
            )
            if near_cnt >= 2:
                hands_near_head = True
        if not hands_near_head and pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
            lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
            le, re = pose.landmarks[POSE_LEFT_EAR], pose.landmarks[POSE_RIGHT_EAR]
            if lw[2] > 0.55 and rw[2] > 0.55 and le[2] > 0.45 and re[2] > 0.45:
                d_l = d_fw((lw[0], lw[1]), (le[0], le[1]))
                d_r = d_fw((rw[0], rw[1]), (re[0], re[1]))
                d_lc = d_fw((lw[0], lw[1]), face.center)
                d_rc = d_fw((rw[0], rw[1]), face.center)
                z_ok = True
                if len(pose.world_landmarks) > POSE_RIGHT_WRIST:
                    nz = pose.world_landmarks[POSE_NOSE][2]
                    lw_fwd = nz - pose.world_landmarks[POSE_LEFT_WRIST][2]
                    rw_fwd = nz - pose.world_landmarks[POSE_RIGHT_WRIST][2]
                    z_ok = (lw_fwd <= 0.25) and (rw_fwd <= 0.25)
                if (
                    d_l <= 0.65
                    and d_r <= 0.65
                    and d_lc <= 0.96
                    and d_rc <= 0.96
                    and lw[1] < face.chin[1]
                    and rw[1] < face.chin[1]
                    and z_ok
                ):
                    hands_near_head = True

    if hands_near_head:
        conf = min(0.98, 0.86 + max(jaw_open, mouth_funnel) * 0.12)
        extra = tr(" + mouth open ({:.2f})", jaw_open) if jaw_open >= 0.25 else ""
        add("shocked_black_guy", conf, tr("Hands on both sides of head{}", extra))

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
            add("absolute_cinema", conf, tr("Both hands raised and spread apart (sep={:.2f})", sep_x))

    if not cinema_hit and pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
        ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
        lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
        if all(p[2] > 0.60 for p in (ls, rs, lw, rw)):
            shoulder_w = max(abs(ls[0] - rs[0]), 0.12)
            wrist_sep = abs(lw[0] - rw[0])
            wrists_high = lw[1] < ls[1] + 0.02 and rw[1] < rs[1] + 0.02
            if wrists_high and wrist_sep > shoulder_w * 1.50 and not hands_near_head:
                add("absolute_cinema", 0.84, tr("Both hands at shoulder height (Pose Full)"))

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
            add("trade_offer", max(0.90, p_holy), tr("Palms together in front of chest{}", tag))

    if len(hands) >= 2 and signals.six_seven_score < 0.35:
        h0, h1 = hands[0], hands[1]
        sep_x = abs(h0.palm_center[0] - h1.palm_center[0])
        avg_palm = (h0.palm_size + h1.palm_size) * 0.5
        low_y = face.chin[1] + (face.height * 0.12) if face else 0.54
        both_lower = h0.palm_center[1] > low_y and h1.palm_center[1] > low_y
        both_open = h0.is_open_palm and h1.is_open_palm
        if both_lower and both_open and sep_x > avg_palm * 1.50:
            add("khaby_lame", 0.86, tr("Both palms open below chest"))

    if pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
        ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
        le, re = pose.landmarks[POSE_LEFT_ELBOW], pose.landmarks[POSE_RIGHT_ELBOW]
        lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
        if all(p[2] > 0.55 for p in (ls, rs, le, re, lw, rw)):
            shoulder_w = max(abs(ls[0] - rs[0]), 0.10)
            elbow_w = abs(le[0] - re[0])
            wrist_w = abs(lw[0] - rw[0])
            wrists_below_shoulders = lw[1] > ls[1] + 0.12 and rw[1] > rs[1] + 0.12
            wrists_below_elbows = lw[1] >= le[1] - 0.01 and rw[1] >= re[1] - 0.01
            elbows_flared = elbow_w > shoulder_w * 1.40 and elbow_w > wrist_w * 1.08
            hips_ok = True
            if len(pose.landmarks) > POSE_RIGHT_HIP:
                lh, rh = pose.landmarks[POSE_LEFT_HIP], pose.landmarks[POSE_RIGHT_HIP]
                if lh[2] > 0.55 and rh[2] > 0.55 and lh[1] < 1.05 and rh[1] < 1.05:
                    hips_ok = (lw[1] <= lh[1] + 0.12) and (rw[1] <= rh[1] + 0.12)
            if wrists_below_shoulders and wrists_below_elbows and elbows_flared and hips_ok and smile_delta < 0.35:
                add("disappointed_fan", 0.88, tr("Hands on hips (Pose Full)"))

    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[0]
        return top[0], top[1], top[2], candidates

    # =========================================================================
    # TIER 4: ONE-HAND + FACE RELATIVE POSES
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

            d_temple = min(
                d_fw(tip, face.left_temple),
                d_fw(tip, face.right_temple),
                d_fw(tip, face.left_eye_outer),
                d_fw(tip, face.right_eye_outer),
            )
            in_temple_band = (face.forehead[1] - fh * 0.12) <= tip[1] <= (face.nose[1] - fh * 0.02)
            if (
                h.index_extended
                and (not h.ring_extended)
                and (not h.pinky_extended)
                and (not h.is_peace_sign)
                and (not h.is_ok_pinch)
                and d_temple <= 0.36
                and in_temple_band
            ):
                conf = min(0.97, 0.85 + max(0.0, (0.36 - d_temple) / 0.36) * 0.12)
                add("roll_safe", conf, tr("Index finger at temple (d={:.2f}fw)", d_temple))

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
                add("shushing", max(0.92, p_mute), tr("Index finger upright against lips ({:.0f}°{})", h.index_angle_deg, m_tag))
            elif (
                (h.is_index_only or (h.index_extended and not h.pinky_extended and not h.ring_extended))
                and (not h.is_peace_sign)
                and (not h.is_ok_pinch)
                and (not h.is_open_palm)
                and min(d_mouth_center, d_mouth_corner, d_chin) <= 0.30
                and in_chin_band
                and (h.index_angle_deg >= 24.0 or not centered_on_lips or d_chin < d_mouth_center)
            ):
                add("thinking_monkey", 0.88, tr("Index finger at mouth or chin ({:.0f}°)", h.index_angle_deg))

    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[0]
        return top[0], top[1], top[2], candidates

    # =========================================================================
    # TIER 5: ONE-HAND DISTINCT GESTURES
    # =========================================================================
    for h in hands:
        if h.palm_center[1] > 0.92:
            continue

        if h.is_ok_pinch:
            p_ok = hagrid_group_score(h.ml_gesture_scores, HAGRID_OK_CLASSES)
            tag = f"HaGRIDv2 ok {p_ok:.0%}" if p_ok >= 0.45 else f"ratio={h.pinch_ratio:.2f}"
            add("one_does_not_simply", max(0.91, p_ok), tr("OK sign with thumb and index finger ({})", tag))
        if h.is_peace_sign:
            ml_s = hagrid_group_score(h.ml_gesture_scores, HAGRID_VICTORY_CLASSES)
            tag = f"HaGRIDv2 peace {ml_s:.0%}" if ml_s >= 0.45 else "peace"
            add("peace_out", max(0.90, ml_s), tr("Peace sign ({})", tag))
        if h.is_thumbs_up:
            ml_s = hagrid_group_score(h.ml_gesture_scores, HAGRID_THUMBS_UP_CLASSES)
            tag = f"HaGRIDv2 like {ml_s:.0%}" if ml_s >= 0.45 else "like"
            add("thumbs_up_cat", max(0.92, ml_s), tr("Thumbs up ({})", tag))
        if h.is_closed_fist and h.palm_center[1] < 0.82:
            ml_s = hagrid_group_score(h.ml_gesture_scores, HAGRID_FIST_CLASSES)
            tag = f"HaGRIDv2 fist {ml_s:.0%}" if ml_s >= 0.45 else "fist"
            add("success_kid", max(0.87, ml_s), tr("Closed fist ({})", tag))
        if h.is_index_only:
            away_from_face = (
                face is None
                or d_fw(h.index_tip, face.center) > 0.78
                or not hand_at_face_plane(h, max_palm_ratio=0.74, max_forward_m=0.24)
            )
            if away_from_face:
                p_pt = hagrid_group_score(h.ml_gesture_scores, HAGRID_POINT_CLASSES)
                tag = f" (HaGRIDv2 {p_pt:.0%})" if p_pt >= 0.45 else ""
                add("leo_pointing", max(0.87, p_pt), tr("Pointing forward{}", tag))

    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[0]
        return top[0], top[1], top[2], candidates

    # =========================================================================
    # TIER 6: DUAL-MODEL FACIAL EXPRESSIONS (6 Classic face memes)
    # =========================================================================
    if face_expressions_enabled and face is not None and len(hands) == 0:
        # Measure the opening inside the lips in face-width units, correcting
        # for the frame aspect ratio so portrait and landscape agree.
        lip_ratio = 0.0
        round_mouth = False
        lm = face.landmarks
        if len(lm) > LM_INNER_LIP_RIGHT and jaw_open >= 0.14 and jaw_delta >= 0.10:
            gap = d_fw(lm[LM_MOUTH_TOP][:2], lm[LM_MOUTH_BOTTOM][:2])
            width = d_fw(lm[LM_INNER_LIP_LEFT][:2], lm[LM_INNER_LIP_RIGHT][:2])
            lip_ratio = gap / max(width, 1e-4)
            rounded_lips = mouth_funnel >= 0.23 or (mouth_pucker >= 0.35 and pucker_delta >= 0.14)
            round_mouth = (
                0.10 <= width <= 0.34
                and gap >= 0.065
                and 0.42 <= lip_ratio <= 1.45
                and (rounded_lips or (width <= 0.24 and 0.65 <= lip_ratio <= 1.20))
                and smile_delta < 0.28
                and abs(face.yaw_deg - base.yaw_deg) <= 35.0
                and signals.eyes_closed_duration < 0.24
            )

        if signals.is_talking and not (round_mouth and signals.jaw_held_open):
            return None, 0.0, tr("Speaking (facial expressions paused)..."), []

        fx = signals.face_expr
        has_emo = fx is not None and fx.has_emotion
        has_au = fx is not None and fx.has_au

        emo_surp = fx.emotions.get("Surprise", 0.0) if has_emo else 0.0
        emo_fear = fx.emotions.get("Fear", 0.0) if has_emo else 0.0
        emo_hap = fx.emotions.get("Happiness", 0.0) if has_emo else 0.0
        emo_cont = fx.emotions.get("Contempt", 0.0) if has_emo else 0.0
        emo_neu = fx.emotions.get("Neutral", 0.0) if has_emo else 0.0
        valence = fx.valence if has_emo else 0.0
        arousal = fx.arousal if has_emo else 0.0

        au_pre = fx.au_presence if has_au else {}
        au_int = fx.au_intensity if has_au else {}
        au1_p = au_pre.get(1, 0.0)
        au2_p = au_pre.get(2, 0.0)
        au4_p = au_pre.get(4, 0.0)
        au6_p = au_pre.get(6, 0.0)
        au7_p = au_pre.get(7, 0.0)
        au12_p = au_pre.get(12, 0.0)
        au14_p = au_pre.get(14, 0.0)
        au23_p = au_pre.get(23, 0.0)
        au24_p = au_pre.get(24, 0.0)

        au4_i = au_int.get(4, 0.0)
        au5_i = au_int.get(5, 0.0)
        au12_i = au_int.get(12, 0.0)
        au25_i = au_int.get(25, 0.0)
        au26_i = au_int.get(26, 0.0)

        squint_l = bs.get("eyeSquintLeft", 0.0)
        squint_r = bs.get("eyeSquintRight", 0.0)
        brow_asym = abs(brow_l_d - brow_r_d)
        brow_max = max(brow_l_d, brow_r_d)
        brow_min = min(brow_l_d, brow_r_d)
        zoom_ratio = face.height / max(base.face_height, 0.12)
        pitch_delta = face.pitch_deg - base.pitch_deg
        yaw_abs = abs(face.yaw_deg - base.yaw_deg)
        iris_delta = abs(face.iris_gaze_x - base.iris_gaze_x)

        close_zoom = (zoom_ratio >= 1.32) if base.calibrated else (face.height >= 0.46)
        megamind_brow = (
            max(brow_l_d, brow_r_d, brow_in_d) >= 0.22
            or (has_au and (au1_p >= 0.45 or au2_p >= 0.45))
        )
        if close_zoom and megamind_brow and jaw_open < 0.14 and pitch_delta <= 8.0:
            conf = min(0.95, 0.80 + max(0.0, zoom_ratio - 1.25) * 0.25)
            add("megamind_no_bitches", conf, tr("Close to camera ({:.2f}x) with raised eyebrows", zoom_ratio))

        rock_au_ok = (not has_au) or (
            au1_p >= 0.35 or au2_p >= 0.35 or (au4_p >= 0.50 and au1_p >= 0.20)
        )
        rock_emo_ok = (not has_emo) or (emo_hap < 0.45 and emo_neu < 0.72)
        if (
            brow_asym >= 0.23
            and brow_max >= 0.24
            and brow_min < 0.18
            and jaw_open < 0.12
            and rock_au_ok
            and rock_emo_ok
        ):
            conf = min(0.96, 0.78 + brow_asym * 0.35 + (0.05 if au1_p >= 0.50 else 0.0))
            au_tag = f"AU1={au1_p:.2f} AU4={au4_p:.2f}" if has_au else f"asym={brow_asym:.2f}"
            add("the_rock_eyebrow", conf, tr("One eyebrow raised ({})", au_tag))

        eyes_shut_sustain = (blink_l >= 0.56 and blink_r >= 0.56 and signals.eyes_closed_duration >= 0.24)
        eyes_squint_hard = (squint_l >= 0.48 and squint_r >= 0.48 and blink_l >= 0.45 and blink_r >= 0.45)
        lips_suppressed = (
            pucker_delta >= 0.25
            or press_delta >= 0.22
            or (has_au and (au23_p >= 0.45 or au24_p >= 0.45 or (au12_p >= 0.45 and jaw_open < 0.06)))
        )
        speed_au_ok = (not has_au) or (au7_p >= 0.48 or au6_p >= 0.42)
        speed_emo_ok = (not has_emo) or (emo_neu < 0.58)
        if (eyes_shut_sustain or eyes_squint_hard) and lips_suppressed and jaw_open < 0.10 and speed_au_ok and speed_emo_ok:
            conf = min(0.95, 0.80 + (au7_p * 0.10 if has_au else 0.06))
            au_tag = f"AU7={au7_p:.2f} AU6={au6_p:.2f}" if has_au else "squint+pucker"
            add("speed_trying_not_to_laugh", conf, tr("Squinting with lips pressed together ({})", au_tag))

        pika_brow = (
            max(brow_in_d, brow_l_d, brow_r_d) >= 0.24
            or (has_au and (au1_p >= 0.50 or au2_p >= 0.50 or au5_i >= 0.75))
        )
        pika_emo_ok = (not has_emo) or ((emo_surp + emo_fear) >= 0.40 and emo_hap < 0.40 and arousal >= 0.18)
        pika_au_ok = (not has_au) or (au1_p >= 0.45 or au2_p >= 0.45 or au5_i >= 0.70 or au25_i >= 0.65 or au26_i >= 0.55)
        if round_mouth:
            conf = min(0.96, 0.86 + 0.05 * pika_brow + 0.08 * (emo_surp + emo_fear))
            tag = f"O={lip_ratio:.2f}, jaw={jaw_open:.2f}"
            add("surprised_pikachu", conf, tr("Surprised O-shaped mouth ({})", tag))
        elif jaw_delta >= 0.24 and jaw_open >= 0.26 and pika_brow and pika_emo_ok and pika_au_ok:
            conf = min(0.96, 0.76 + (emo_surp + emo_fear) * 0.16 + min(jaw_open, 0.6) * 0.12)
            tag = f"{fx.top_emotion} {fx.top_emotion_score:.0%}, AU5={au5_i:.1f}" if (has_emo and has_au) else f"jaw={jaw_open:.2f}"
            add("surprised_pikachu", conf, tr("Surprised O-shaped mouth ({})", tag))

        gaze_bs_strong = max(gaze_l_d, gaze_r_d) >= 0.34 and max(eye_look_left, eye_look_right) >= 0.46
        gaze_iris_strong = iris_delta >= 0.23 and max(eye_look_left, eye_look_right) >= 0.30
        if (
            yaw_abs <= 18.0
            and (gaze_bs_strong or gaze_iris_strong)
            and blink_l < 0.45
            and blink_r < 0.45
            and jaw_open < 0.12
            and ((not has_emo) or emo_hap < 0.55)
        ):
            side = tr("left") if (eye_look_left > eye_look_right) else tr("right")
            conf = min(0.94, 0.78 + max(max(gaze_l_d, gaze_r_d), iris_delta) * 0.25)
            add("monkey_puppet", conf, tr("Looking far {} (iris={:.2f})", side, iris_delta))

        chill_lips_closed = jaw_open < 0.08 and ((not has_au) or (au25_i < 0.60 and au26_i < 0.50))
        chill_emo_ok = (
            (not has_emo)
            or (
                (emo_hap + emo_cont) >= 0.42
                and valence >= 0.10
                and arousal <= 0.48
                and emo_neu < 0.55
            )
        )
        chill_au_ok = (
            (not has_au)
            or (
                (au12_p >= max(0.45, base.au12_pre + 0.25) or au14_p >= 0.45 or au12_i >= 0.60)
                and au4_i < 0.90
            )
        )
        if (
            chill_lips_closed
            and 0.15 <= smile_delta <= 0.68
            and blink_l < 0.40
            and blink_r < 0.40
            and brow_asym < 0.22
            and chill_emo_ok
            and chill_au_ok
        ):
            conf = min(0.92, 0.75 + min(smile_delta, 0.4) * 0.22 + (0.06 if au12_p >= 0.55 else 0.0))
            tag = f"V={valence:+.2f} AU12={au12_p:.2f}" if (has_emo and has_au) else f"smirk={smile_delta:.2f}"
            add("chill_guy", conf, tr("Relaxed closed-mouth smile ({})", tag))

        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            top = candidates[0]
            return top[0], top[1], top[2], candidates

    return None, 0.0, tr("Waiting for a gesture, pose, cup or facial expression..."), []

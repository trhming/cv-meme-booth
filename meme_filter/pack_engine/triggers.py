"""Canonical Trigger Library & Tiered Declarative Classifier for Meme Booth Pack Spec v2.

Packs without a custom `rules.py` evaluate their `manifest.json` triggers directly through
this engine, sharing the exact priority tiers, 3D face-plane geometry, speech gate, and
anti-false-positive guards refined across the built-in Classic and Thinking Monkey packs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from meme_filter.hand_gesture_ml import (
    HAGRID_FIST_CLASSES,
    HAGRID_HAND_HEART_CLASSES,
    HAGRID_HOLY_CLASSES,
    HAGRID_MIDDLE_CLASSES,
    HAGRID_MUTE_CLASSES,
    HAGRID_OK_CLASSES,
    HAGRID_ONE_UP_CLASSES,
    HAGRID_POINT_CLASSES,
    HAGRID_POINT_UP_CLASSES,
    HAGRID_STOP_PALM_CLASSES,
    HAGRID_THUMBS_DOWN_CLASSES,
    HAGRID_THUMBS_UP_CLASSES,
    HAGRID_TIMEOUT_CLASSES,
    HAGRID_VICTORY_CLASSES,
    HAGRID_XSIGN_CLASSES,
    hagrid_group_score,
)
from meme_filter.i18n import tr
from meme_filter.pack_engine._shared import (
    FacePlaneGeometry,
    detect_absolute_cinema,
    summarize_pack_debug_gesture_ascii,
    summarize_pack_debug_gestures,
)
from meme_filter.personal_model import PersonalBaseline
from meme_filter.yolo_cup import normalize_yolo_object_name

if TYPE_CHECKING:
    from meme_filter.detector import DetectionResult, FrameSignals
    from meme_filter.pack_engine import PackSpec

# Canonical priority tiers (evaluated strictly top-to-bottom per frame)
TIER_OBJECT = 1
TIER_URGENT_HAND = 2
TIER_TWO_HAND_BODY = 3
TIER_HAND_FACE = 4
TIER_ONE_HAND = 5
TIER_FACE = 6

# Additional single-hand HaGRIDv2 ONNX class groups exposed for declarative packs
HAGRID_CALL_CLASSES: tuple[str, ...] = ("call",)
HAGRID_ROCK_CLASSES: tuple[str, ...] = ("rock",)
HAGRID_FINGER_GUN_CLASSES: tuple[str, ...] = ("three_gun",)
HAGRID_FINGER_HEART_CLASSES: tuple[str, ...] = ("thumb_index",)
HAGRID_TINY_PINCH_CLASSES: tuple[str, ...] = ("thumb_index2",)
HAGRID_LITTLE_FINGER_CLASSES: tuple[str, ...] = ("little_finger",)
HAGRID_THREE_CLASSES: tuple[str, ...] = ("three", "three2", "three3")
HAGRID_FOUR_CLASSES: tuple[str, ...] = ("four",)
HAGRID_TAKE_PICTURE_CLASSES: tuple[str, ...] = ("take_picture",)
HAGRID_GRABBING_CLASSES: tuple[str, ...] = ("grabbing", "grip")


@dataclass(frozen=True)
class TriggerDef:
    """Definition of one reusable CV trigger in the canonical library."""

    id: str
    tier: int
    kind: str  # "object" | "hand" | "body" | "face"
    default_debug_label: str | None
    fn: Callable[["TriggerContext", dict[str, Any]], tuple[float, str] | None]
    description: str
    default_priority: int = 0
    eval_order: int = 100


@dataclass
class TriggerContext:
    """Precomputed per-frame signals, deltas, and cross-trigger guards."""

    signals: "FrameSignals"
    base: PersonalBaseline
    face_expressions_enabled: bool
    geom: FacePlaneGeometry
    bs: dict[str, float] = field(default_factory=dict)

    # Blendshape values & baseline deltas
    jaw_open: float = 0.0
    jaw_delta: float = 0.0
    mouth_funnel: float = 0.0
    mouth_pucker: float = 0.0
    pucker_delta: float = 0.0
    mouth_press: float = 0.0
    press_delta: float = 0.0
    smile: float = 0.0
    smile_delta: float = 0.0
    blink_l: float = 0.0
    blink_r: float = 0.0
    squint_l: float = 0.0
    squint_r: float = 0.0
    tongue_out: float = 0.0

    brow_l_raw: float = 0.0
    brow_r_raw: float = 0.0
    brow_in_raw: float = 0.0
    brow_down_raw: float = 0.0
    brow_l_d: float = 0.0
    brow_r_d: float = 0.0
    brow_in_d: float = 0.0
    brow_down_d: float = 0.0

    eye_look_left: float = 0.0
    eye_look_right: float = 0.0
    gaze_l_d: float = 0.0
    gaze_r_d: float = 0.0

    # EmotiEffLib + LibreFace AU
    has_emo: bool = False
    has_au: bool = False
    emo_surp: float = 0.0
    emo_fear: float = 0.0
    emo_hap: float = 0.0
    emo_ang: float = 0.0
    emo_disg: float = 0.0
    emo_cont: float = 0.0
    emo_sad: float = 0.0
    emo_neu: float = 0.0
    valence: float = 0.0
    arousal: float = 0.0

    au1_p: float = 0.0
    au2_p: float = 0.0
    au4_p: float = 0.0
    au6_p: float = 0.0
    au7_p: float = 0.0
    au12_p: float = 0.0
    au14_p: float = 0.0
    au23_p: float = 0.0
    au24_p: float = 0.0
    au4_i: float = 0.0
    au5_i: float = 0.0
    au12_i: float = 0.0
    au25_i: float = 0.0
    au26_i: float = 0.0

    # Head pose & scale
    zoom_ratio: float = 1.0
    pitch_delta: float = 0.0
    yaw_abs: float = 0.0
    iris_delta: float = 0.0

    # Cross-trigger exclusion flags
    pose_wrists_crossed: bool = False
    hands_near_head: bool = False
    wakanda_hit: bool = False
    timeout_hit: bool = False
    heart_hit: bool = False
    tongue_active: bool = False
    tongue_score: float = 0.0
    tongue_tag: str = ""
    round_mouth: bool = False
    lip_ratio: float = 0.0
    tier_has_candidates: bool = False

    @classmethod
    def build(
        cls,
        signals: "FrameSignals",
        baseline: PersonalBaseline | None = None,
        face_expressions_enabled: bool = True,
    ) -> "TriggerContext":
        from meme_filter.detector import (
            LM_INNER_LIP_LEFT,
            LM_INNER_LIP_RIGHT,
            LM_MOUTH_BOTTOM,
            LM_MOUTH_TOP,
            POSE_LEFT_EAR,
            POSE_LEFT_SHOULDER,
            POSE_LEFT_WRIST,
            POSE_NOSE,
            POSE_RIGHT_EAR,
            POSE_RIGHT_SHOULDER,
            POSE_RIGHT_WRIST,
        )

        base = baseline or PersonalBaseline()
        face = signals.face
        hands = signals.hands
        pose = signals.pose
        bs = face.blendshapes if face else {}
        geom = FacePlaneGeometry(signals)

        ctx = cls(
            signals=signals,
            base=base,
            face_expressions_enabled=face_expressions_enabled,
            geom=geom,
            bs=bs,
        )

        ctx.jaw_open = bs.get("jawOpen", 0.0)
        ctx.jaw_delta = max(0.0, ctx.jaw_open - base.jaw_open)
        ctx.mouth_funnel = bs.get("mouthFunnel", 0.0)
        ctx.mouth_pucker = bs.get("mouthPucker", 0.0)
        ctx.pucker_delta = max(0.0, ctx.mouth_pucker - base.mouth_pucker)
        ctx.mouth_press = max(bs.get("mouthPressLeft", 0.0), bs.get("mouthPressRight", 0.0))
        ctx.press_delta = max(0.0, ctx.mouth_press - base.mouth_press)
        ctx.smile = (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) * 0.5
        ctx.smile_delta = max(0.0, ctx.smile - base.smile)
        ctx.blink_l = bs.get("eyeBlinkLeft", 0.0)
        ctx.blink_r = bs.get("eyeBlinkRight", 0.0)
        ctx.squint_l = bs.get("eyeSquintLeft", 0.0)
        ctx.squint_r = bs.get("eyeSquintRight", 0.0)
        ctx.tongue_out = bs.get("tongueOut", 0.0)

        ctx.brow_l_raw = bs.get("browOuterUpLeft", 0.0)
        ctx.brow_r_raw = bs.get("browOuterUpRight", 0.0)
        ctx.brow_in_raw = bs.get("browInnerUp", 0.0)
        ctx.brow_down_raw = (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0)) * 0.5
        ctx.brow_l_d = max(0.0, ctx.brow_l_raw - base.brow_l)
        ctx.brow_r_d = max(0.0, ctx.brow_r_raw - base.brow_r)
        ctx.brow_in_d = max(0.0, ctx.brow_in_raw - base.brow_in)
        ctx.brow_down_d = max(0.0, ctx.brow_down_raw - base.brow_down)

        ctx.eye_look_left = (bs.get("eyeLookOutLeft", 0.0) + bs.get("eyeLookInRight", 0.0)) * 0.5
        ctx.eye_look_right = (bs.get("eyeLookOutRight", 0.0) + bs.get("eyeLookInLeft", 0.0)) * 0.5
        ctx.gaze_l_d = max(0.0, ctx.eye_look_left - base.eye_look_left)
        ctx.gaze_r_d = max(0.0, ctx.eye_look_right - base.eye_look_right)

        fx = signals.face_expr
        ctx.has_emo = fx is not None and fx.has_emotion
        ctx.has_au = fx is not None and fx.has_au
        if ctx.has_emo and fx is not None:
            ctx.emo_surp = fx.emotions.get("Surprise", 0.0)
            ctx.emo_fear = fx.emotions.get("Fear", 0.0)
            ctx.emo_hap = fx.emotions.get("Happiness", 0.0)
            ctx.emo_ang = fx.emotions.get("Anger", 0.0)
            ctx.emo_disg = fx.emotions.get("Disgust", 0.0)
            ctx.emo_cont = fx.emotions.get("Contempt", 0.0)
            ctx.emo_sad = fx.emotions.get("Sadness", 0.0)
            ctx.emo_neu = fx.emotions.get("Neutral", 0.0)
            ctx.valence = fx.valence
            ctx.arousal = fx.arousal
        if ctx.has_au and fx is not None:
            au_pre = fx.au_presence
            au_int = fx.au_intensity
            ctx.au1_p = au_pre.get(1, 0.0)
            ctx.au2_p = au_pre.get(2, 0.0)
            ctx.au4_p = au_pre.get(4, 0.0)
            ctx.au6_p = au_pre.get(6, 0.0)
            ctx.au7_p = au_pre.get(7, 0.0)
            ctx.au12_p = au_pre.get(12, 0.0)
            ctx.au14_p = au_pre.get(14, 0.0)
            ctx.au23_p = au_pre.get(23, 0.0)
            ctx.au24_p = au_pre.get(24, 0.0)
            ctx.au4_i = au_int.get(4, 0.0)
            ctx.au5_i = au_int.get(5, 0.0)
            ctx.au12_i = au_int.get(12, 0.0)
            ctx.au25_i = au_int.get(25, 0.0)
            ctx.au26_i = au_int.get(26, 0.0)

        if face is not None:
            ctx.zoom_ratio = face.height / max(base.face_height, 0.12)
            ctx.pitch_delta = face.pitch_deg - base.pitch_deg
            ctx.yaw_abs = abs(face.yaw_deg - base.yaw_deg)
            ctx.iris_delta = abs(face.iris_gaze_x - base.iris_gaze_x)

            # Rounded O-mouth geometry (evaluated BEFORE tongue so O-face guards can prevent hijacking)
            lm = face.landmarks
            if len(lm) > LM_INNER_LIP_RIGHT and ctx.jaw_open >= 0.14 and ctx.jaw_delta >= 0.10:
                gap = geom.d_fw(lm[LM_MOUTH_TOP][:2], lm[LM_MOUTH_BOTTOM][:2])
                width = geom.d_fw(lm[LM_INNER_LIP_LEFT][:2], lm[LM_INNER_LIP_RIGHT][:2])
                ctx.lip_ratio = gap / max(width, 1e-4)
                rounded_lips = ctx.mouth_funnel >= 0.23 or (ctx.mouth_pucker >= 0.35 and ctx.pucker_delta >= 0.14)
                ctx.round_mouth = (
                    0.10 <= width <= 0.34
                    and gap >= 0.065
                    and 0.42 <= ctx.lip_ratio <= 1.45
                    and (rounded_lips or (width <= 0.24 and 0.65 <= ctx.lip_ratio <= 1.20))
                    and ctx.smile_delta < 0.28
                    and ctx.yaw_abs <= 35.0
                    and signals.eyes_closed_duration < 0.24
                )

            # Tongue-out signal with CIE-Lab dark hollow cavity & rounded O-mouth guards
            has_tongue = fx is not None and fx.has_tongue
            tongue_ml = fx.tongue_out_score if (has_tongue and fx is not None) else 0.0
            mouth_dark = fx.mouth_dark_frac if (has_tongue and fx is not None) else 0.0
            lip_gap = (
                abs(face.landmarks[LM_MOUTH_BOTTOM][1] - face.landmarks[LM_MOUTH_TOP][1]) / max(face.height, 0.04)
                if len(face.landmarks) > LM_MOUTH_BOTTOM
                else 0.0
            )
            mouth_parted = (ctx.jaw_open >= 0.08) or (lip_gap >= 0.045)
            is_dark_shock_hole = has_tongue and (
                mouth_dark >= 0.38
                or ((ctx.emo_surp + ctx.emo_fear) >= 0.45 and mouth_dark >= 0.24)
                or (ctx.round_mouth and mouth_dark >= 0.20)
            )
            # Rounded/puckered O-face (Huh?/Pikachu) often triggers false face-lens scores (~0.70..0.90);
            # require unmistakable tongue evidence when lips are rounded into an O.
            round_o_blocks_ml = ctx.round_mouth and not (
                ctx.tongue_out >= 0.35
                or (
                    tongue_ml >= 0.94
                    and mouth_dark < 0.16
                    and ctx.mouth_funnel < 0.35
                    and ctx.mouth_pucker < 0.45
                )
            )
            ml_tongue_ok = (
                has_tongue
                and mouth_parted
                and tongue_ml >= 0.82
                and not is_dark_shock_hole
                and not round_o_blocks_ml
            )
            ctx.tongue_active = ml_tongue_ok or (ctx.tongue_out >= 0.50)
            if ctx.tongue_active:
                ctx.tongue_score = tongue_ml if ml_tongue_ok else ctx.tongue_out
                ctx.tongue_tag = f"ONNX tongue={ctx.tongue_score:.0%}" if ml_tongue_ok else f"tongueOut={ctx.tongue_score:.2f}"

        # Crossed-wrists check (shared across Wakanda / Shocked / Absolute Cinema)
        if pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
            ls_c, rs_c = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
            lw_c, rw_c = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
            shoulders_ok = ls_c[2] > 0.55 and rs_c[2] > 0.55
            wrists_ok = lw_c[2] > 0.30 and rw_c[2] > 0.30 and lw_c[1] <= 1.08 and rw_c[1] <= 1.08
            if shoulders_ok and wrists_ok:
                sw_c = max(abs(ls_c[0] - rs_c[0]), 0.10)
                cross_margin = -0.04 if (lw_c[2] > 0.55 and rw_c[2] > 0.55) else -0.08
                ctx.pose_wrists_crossed = (lw_c[0] - rw_c[0]) * (ls_c[0] - rs_c[0]) < cross_margin * sw_c

        if face is not None and not ctx.pose_wrists_crossed:
            d_fw = geom.d_fw
            if len(hands) >= 2:
                near_cnt = sum(
                    1
                    for h in hands
                    if d_fw(h.palm_center, face.center) <= 0.92
                    and 0.30 <= abs(h.palm_center[0] - face.center[0]) / max(face.width, 0.04) <= 0.90
                    and (face.forehead[1] - face.height * 0.14) <= h.palm_center[1] <= (face.chin[1] + face.height * 0.06)
                    and geom.hand_at_face_plane(h, max_palm_ratio=0.80, max_forward_m=0.25)
                )
                if near_cnt >= 2:
                    ctx.hands_near_head = True
            if not ctx.hands_near_head and pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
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
                        ctx.hands_near_head = True

        return ctx


def detect_arms_crossed_pose(signals: "FrameSignals") -> bool:
    """Return True when upper-body pose landmarks show arms crossed in front of the chest."""
    from meme_filter.detector import (
        POSE_LEFT_SHOULDER,
        POSE_LEFT_WRIST,
        POSE_RIGHT_SHOULDER,
        POSE_RIGHT_WRIST,
    )

    pose = signals.pose
    if pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
        ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
        lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
        shoulders_ok = ls[2] > 0.55 and rs[2] > 0.55
        wrists_ok = lw[2] > 0.35 and rw[2] > 0.35 and lw[1] <= 1.08 and rw[1] <= 1.08
        if shoulders_ok and wrists_ok:
            sw = max(abs(ls[0] - rs[0]), 0.10)
            cross_margin = -0.05 if (lw[2] > 0.55 and rw[2] > 0.55) else -0.08
            return (lw[0] - rw[0]) * (ls[0] - rs[0]) < cross_margin * sw
    return False


# =============================================================================
# TIER 1: HELD YOLO OBJECT TRIGGERS
# =============================================================================

def _trig_holding_cup(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    from meme_filter.detector import is_cup_held

    sig = ctx.signals
    cup_held = sig.cup_is_held or is_cup_held(sig.cups, sig.hands, sig.pose)
    if sig.cups and cup_held:
        best = max(sig.cups, key=lambda c: c.score)
        min_score = float(params.get("min_score", 0.0))
        if best.score >= min_score:
            return min(0.99, 0.76 + best.score * 0.22), tr(
                "YOLO detected a cup in hand ({} {:.0%})", best.label, best.score
            )
    return None


def _trig_holding_phone(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    from meme_filter.detector import is_cup_held

    sig = ctx.signals
    phone_held = sig.phone_is_held or is_cup_held(sig.phones, sig.hands, sig.pose)
    if sig.phones and phone_held:
        best = max(sig.phones, key=lambda p: p.score)
        min_score = float(params.get("min_score", 0.0))
        if best.score >= min_score:
            return min(0.99, 0.76 + best.score * 0.22), tr(
                "YOLO detected a phone in hand ({:.0%})", best.score
            )
    return None


def _trig_holding_object(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    from meme_filter.detector import is_cup_held

    obj_name = normalize_yolo_object_name(str(params.get("object", "")))
    if obj_name == "cup":
        return _trig_holding_cup(ctx, params)
    if obj_name == "phone":
        return _trig_holding_phone(ctx, params)
    if not obj_name:
        return None
    sig = ctx.signals
    boxes = (sig.objects or {}).get(obj_name, [])
    if not boxes:
        return None
    held = bool((sig.objects_held or {}).get(obj_name, False)) or is_cup_held(boxes, sig.hands, sig.pose)
    if not held:
        return None
    best = max(boxes, key=lambda b: b.score)
    min_score = float(params.get("min_score", 0.0))
    if best.score < min_score:
        return None
    return min(0.99, 0.76 + best.score * 0.22), tr(
        "YOLO detected {} in hand ({:.0%})", best.label, best.score
    )


# =============================================================================
# TIER 2: URGENT MOTION & PRIORITY HAND GESTURES
# =============================================================================

def _trig_six_seven(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    min_score = float(params.get("min_score", 0.66))
    sc = ctx.signals.six_seven_score
    if sc >= min_score:
        return min(0.98, 0.76 + sc * 0.22), tr("Alternating 6-7 hand motion ({:.0%})", sc)
    return None


def _trig_middle_finger(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    max_y = float(params.get("max_palm_y", 0.92))
    mid_hands = [h for h in ctx.signals.hands if h.is_middle_only and h.palm_center[1] <= max_y]
    if not mid_hands:
        return None
    n_mid = len(mid_hands)
    p_mid = max(hagrid_group_score(h.ml_gesture_scores, HAGRID_MIDDLE_CLASSES) for h in mid_hands)
    conf = max(0.95 if n_mid >= 2 else 0.91, p_mid)
    tag = f" (HaGRIDv2 {p_mid:.0%})" if p_mid >= 0.45 else ""
    return conf, tr("Middle fingers raised: {}{}", n_mid, tag)


# =============================================================================
# TIER 3: TWO-HAND & UPPER-BODY POSES
# =============================================================================

def _trig_hands_on_head(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    if not ctx.hands_near_head:
        return None
    conf = min(0.98, 0.86 + max(ctx.jaw_open, ctx.mouth_funnel) * 0.12)
    extra = tr(" + mouth open ({:.2f})", ctx.jaw_open) if ctx.jaw_open >= 0.25 else ""
    return conf, tr("Hands on both sides of head{}", extra)


def _trig_wakanda_xsign(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    from meme_filter.detector import (
        POSE_LEFT_ELBOW,
        POSE_LEFT_SHOULDER,
        POSE_LEFT_WRIST,
        POSE_RIGHT_ELBOW,
        POSE_RIGHT_SHOULDER,
        POSE_RIGHT_WRIST,
        _dist2d,
    )

    sig = ctx.signals
    face = sig.face
    hands = sig.hands
    pose = sig.pose

    if ctx.pose_wrists_crossed and pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
        ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
        le, re = pose.landmarks[POSE_LEFT_ELBOW], pose.landmarks[POSE_RIGHT_ELBOW]
        lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
        sw = max(abs(ls[0] - rs[0]), 0.10)
        sh_y = (ls[1] + rs[1]) * 0.5
        top_y_lim = min(sh_y - sw * 0.55, face.forehead[1]) if face is not None else (sh_y - sw * 0.55)
        aspect_scale = max(1.0, min(ctx.geom.aspect, 1.85))
        bot_y_lim = min(1.08, sh_y + sw * max(1.50, aspect_scale * 1.25))
        wrists_x_band = (
            top_y_lim <= lw[1] <= bot_y_lim
            and top_y_lim <= rw[1] <= bot_y_lim
        )
        elbows_visible = (le[2] > 0.45 and re[2] > 0.45)
        elbows_ok = (
            (le[1] > ls[1] + 0.04 and re[1] > rs[1] + 0.04 and lw[1] <= le[1] + 0.16 and rw[1] <= re[1] + 0.16)
            if elbows_visible
            else True
        )
        wrists_near_torso = (
            min(ls[0], rs[0]) - sw * 0.42 <= lw[0] <= max(ls[0], rs[0]) + sw * 0.42
            and min(ls[0], rs[0]) - sw * 0.42 <= rw[0] <= max(ls[0], rs[0]) + sw * 0.42
        )
        if wrists_x_band and elbows_ok and wrists_near_torso:
            ctx.wakanda_hit = True
            return 0.92, tr("Arms crossed in an X over chest (Pose Full)")

    if len(hands) >= 2:
        h0, h1 = hands[0], hands[1]
        palm_d = _dist2d(h0.palm_center, h1.palm_center)
        avg_palm = (h0.palm_size + h1.palm_size) * 0.5
        below_forehead_x = face is None or (h0.palm_center[1] > face.forehead[1] and h1.palm_center[1] > face.forehead[1])
        p_xsign = max(
            hagrid_group_score(h0.ml_gesture_scores, HAGRID_XSIGN_CLASSES),
            hagrid_group_score(h1.ml_gesture_scores, HAGRID_XSIGN_CLASSES),
        )
        p_heart_pair = max(
            hagrid_group_score(h0.ml_gesture_scores, HAGRID_HAND_HEART_CLASSES),
            hagrid_group_score(h1.ml_gesture_scores, HAGRID_HAND_HEART_CLASSES),
        )
        if below_forehead_x and palm_d < avg_palm * 1.85 and p_xsign >= 0.52 and p_xsign > p_heart_pair:
            ctx.wakanda_hit = True
            return max(0.92, p_xsign), tr("Hands crossed in an X (HaGRIDv2 xsign {:.0%})", p_xsign)
        if (
            below_forehead_x
            and h0.is_closed_fist
            and h1.is_closed_fist
            and ctx.pose_wrists_crossed
            and p_heart_pair < 0.45
        ):
            ctx.wakanda_hit = True
            return 0.91, tr("Arms crossed in an X over chest (Pose Full)")

    return None


def _trig_absolute_cinema(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    if ctx.wakanda_hit:
        return None
    respect_head = bool(params.get("block_near_head", False))
    return detect_absolute_cinema(ctx.signals, hands_near_head=(ctx.hands_near_head if respect_head else False))


def _eval_timeout_t(ctx: TriggerContext) -> tuple[float, str] | None:
    from meme_filter.detector import _dist2d

    hands = ctx.signals.hands
    face = ctx.signals.face
    if len(hands) < 2 or ctx.wakanda_hit:
        return None
    h0, h1 = hands[0], hands[1]
    palm_d = _dist2d(h0.palm_center, h1.palm_center)
    avg_palm = (h0.palm_size + h1.palm_size) * 0.5
    below_forehead = face is None or (h0.palm_center[1] > face.forehead[1] and h1.palm_center[1] > face.forehead[1])
    p_timeout = max(
        hagrid_group_score(h0.ml_gesture_scores, HAGRID_TIMEOUT_CLASSES),
        hagrid_group_score(h1.ml_gesture_scores, HAGRID_TIMEOUT_CLASSES),
    )
    p_holy = max(
        hagrid_group_score(h0.ml_gesture_scores, HAGRID_HOLY_CLASSES),
        hagrid_group_score(h1.ml_gesture_scores, HAGRID_HOLY_CLASSES),
    )
    ar = max(float(ctx.signals.aspect_ratio or 1.0), 0.25)

    def _axis_vec(h) -> tuple[float, float]:
        return (h.middle_tip[0] - h.wrist[0]) * ar, (h.middle_tip[1] - h.wrist[1])

    v0x, v0y = _axis_vec(h0)
    v1x, v1y = _axis_vec(h1)
    n0, n1 = math.hypot(v0x, v0y), math.hypot(v1x, v1y)
    abs_cos = abs(v0x * v1x + v0y * v1y) / max(n0 * n1, 1e-6) if (n0 > 1e-4 and n1 > 1e-4) else 1.0
    t_orthogonal = abs_cos <= 0.67
    dx0, dy0 = abs(v0x), abs(v0y)
    dx1, dy1 = abs(v1x), abs(v1y)
    one_horiz_one_vert = (dx0 > dy0 and dy1 > dx1) or (dx1 > dy1 and dy0 > dx0)
    palm_y_diff = abs(h0.palm_center[1] - h1.palm_center[1])
    t_layout_ok = one_horiz_one_vert or (palm_y_diff >= avg_palm * 0.25)

    t_geom = False
    for top_h, top_dx, top_dy, bot_h, bot_dx, bot_dy in (
        (h0, dx0, dy0, h1, dx1, dy1),
        (h1, dx1, dy1, h0, dx0, dy0),
    ):
        top_horiz = top_dx > max(top_dy * 1.30, top_h.palm_size * 0.85)
        bot_vert = bot_dy > max(bot_dx * 1.30, bot_h.palm_size * 0.85)
        bot_below_top = bot_h.palm_center[1] > top_h.palm_center[1] + avg_palm * 0.25
        tip_touches_top = _dist2d(bot_h.middle_tip, top_h.palm_center) < avg_palm * 1.15
        if top_horiz and bot_vert and bot_below_top and tip_touches_top and top_h.is_open_palm and bot_h.is_open_palm:
            t_geom = True
            break

    close_for_t = (
        palm_d < avg_palm * 2.15
        or min(_dist2d(h0.middle_tip, h1.palm_center), _dist2d(h1.middle_tip, h0.palm_center)) < avg_palm * 1.35
    )
    if below_forehead and close_for_t and t_orthogonal and (
        (p_timeout >= 0.52 and p_timeout >= p_holy and t_layout_ok) or (t_geom and p_holy < 0.55)
    ):
        ctx.timeout_hit = True
        tag = f" (HaGRIDv2 timeout {p_timeout:.0%})" if p_timeout >= 0.45 else ""
        return max(0.93, p_timeout), tr("Hands forming a T timeout sign{}", tag)
    return None


def _trig_timeout_t_hands(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    return _eval_timeout_t(ctx)


def _trig_two_hand_heart(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    from meme_filter.detector import (
        POSE_LEFT_SHOULDER,
        POSE_RIGHT_SHOULDER,
        POSE_RIGHT_WRIST,
        POSE_LEFT_WRIST,
        _dist2d,
    )

    hands = ctx.signals.hands
    face = ctx.signals.face
    pose = ctx.signals.pose
    if ctx.wakanda_hit or ctx.timeout_hit:
        return None

    if len(hands) >= 2:
        h0, h1 = hands[0], hands[1]
        palm_d = _dist2d(h0.palm_center, h1.palm_center)
        tip_d = _dist2d(h0.middle_tip, h1.middle_tip)
        idx_tip_d = _dist2d(h0.index_tip, h1.index_tip)
        thumb_tip_d = _dist2d(h0.thumb_tip, h1.thumb_tip)
        wrist_d = _dist2d(h0.wrist, h1.wrist)
        avg_palm = (h0.palm_size + h1.palm_size) * 0.5
        below_forehead = face is None or (h0.palm_center[1] > face.forehead[1] and h1.palm_center[1] > face.forehead[1])
        p_timeout = max(
            hagrid_group_score(h0.ml_gesture_scores, HAGRID_TIMEOUT_CLASSES),
            hagrid_group_score(h1.ml_gesture_scores, HAGRID_TIMEOUT_CLASSES),
        )
        p_heart0 = hagrid_group_score(h0.ml_gesture_scores, HAGRID_HAND_HEART_CLASSES)
        p_heart1 = hagrid_group_score(h1.ml_gesture_scores, HAGRID_HAND_HEART_CLASSES)
        p_heart = max(p_heart0, p_heart1)
        p_holy = max(
            hagrid_group_score(h0.ml_gesture_scores, HAGRID_HOLY_CLASSES),
            hagrid_group_score(h1.ml_gesture_scores, HAGRID_HOLY_CLASSES),
        )
        close_for_heart = palm_d < avg_palm * 2.35 or idx_tip_d < avg_palm * 1.15 or thumb_tip_d < avg_palm * 1.15
        wrists_apart_for_heart = (wrist_d >= avg_palm * 1.05) and (wrist_d > min(idx_tip_d, thumb_tip_d) * 1.15)
        not_flat_prayer = not (h0.is_open_palm and h1.is_open_palm and tip_d < avg_palm * 0.95)
        heart_geom = (
            idx_tip_d < avg_palm * 0.72
            and thumb_tip_d < avg_palm * 0.72
            and wrists_apart_for_heart
            and not (h0.is_open_palm and h1.is_open_palm)
        )
        heart_ml = (
            (p_heart >= 0.45 or (p_heart0 + p_heart1) * 0.5 >= 0.30)
            and p_heart >= p_holy
            and p_heart >= p_timeout
            and wrists_apart_for_heart
            and not_flat_prayer
        )
        if below_forehead and close_for_heart and (heart_ml or (heart_geom and p_holy < 0.50)):
            ctx.heart_hit = True
            tag = f" (HaGRIDv2 hand_heart {p_heart:.0%})" if p_heart >= 0.45 else ""
            return max(0.92, p_heart), tr("Both hands forming a heart{}", tag)
        return None

    if len(hands) == 1 and not ctx.pose_wrists_crossed and not ctx.tier_has_candidates:
        h = hands[0]
        p_heart = hagrid_group_score(h.ml_gesture_scores, HAGRID_HAND_HEART_CLASSES)
        p_fist = hagrid_group_score(h.ml_gesture_scores, HAGRID_FIST_CLASSES)
        p_holy_single = hagrid_group_score(h.ml_gesture_scores, HAGRID_HOLY_CLASSES)
        both_wrists_heart_arch = False
        if pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
            ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
            lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
            if all(p[2] > 0.55 for p in (ls, rs, lw, rw)):
                sw = max(abs(ls[0] - rs[0]), 0.10)
                sh_y = (ls[1] + rs[1]) * 0.5
                pose_wrist_d = _dist2d((lw[0], lw[1]), (rw[0], rw[1]))
                both_wrists_heart_arch = (
                    sw * 0.22 <= pose_wrist_d <= sw * 1.05
                    and sh_y - sw * 0.20 <= lw[1] <= sh_y + sw * 1.15
                    and sh_y - sw * 0.20 <= rw[1] <= sh_y + sw * 1.15
                )
        if (
            p_heart >= 0.62
            and p_heart > p_fist
            and p_heart > p_holy_single
            and both_wrists_heart_arch
            and not h.is_open_palm
            and not h.is_ok_pinch
        ):
            ctx.heart_hit = True
            return max(0.91, p_heart), tr("Both hands forming a heart{}", f" (HaGRIDv2 hand_heart {p_heart:.0%})")
    return None


def _trig_hands_clasped(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    from meme_filter.detector import _dist2d

    hands = ctx.signals.hands
    face = ctx.signals.face
    if len(hands) < 2 or ctx.wakanda_hit or ctx.timeout_hit or ctx.heart_hit:
        return None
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
        return max(0.90, p_holy), tr("Hands clasped politely in front of chest{}", tag)
    return None


def _trig_arms_crossed(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    if ctx.tier_has_candidates:
        return None
    from meme_filter.detector import (
        POSE_LEFT_ELBOW,
        POSE_LEFT_SHOULDER,
        POSE_LEFT_WRIST,
        POSE_RIGHT_ELBOW,
        POSE_RIGHT_SHOULDER,
        POSE_RIGHT_WRIST,
    )

    pose = ctx.signals.pose
    if pose is None or len(pose.landmarks) <= POSE_RIGHT_WRIST:
        return None
    ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
    le, re = pose.landmarks[POSE_LEFT_ELBOW], pose.landmarks[POSE_RIGHT_ELBOW]
    lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
    if not (ls[2] > 0.55 and rs[2] > 0.55 and le[2] > 0.45 and re[2] > 0.45 and lw[2] > 0.35 and rw[2] > 0.35):
        return None
    if lw[1] > 1.08 or rw[1] > 1.08:
        return None
    sw = max(abs(ls[0] - rs[0]), 0.10)
    sh_y = (ls[1] + rs[1]) * 0.5
    aspect_scale = max(1.0, min(ctx.geom.aspect, 1.85))
    bot_y_lim = min(1.08, sh_y + sw * max(1.50, aspect_scale * 1.25))
    cross_margin = -0.05 if (lw[2] > 0.55 and rw[2] > 0.55) else -0.08
    crossed = (lw[0] - rw[0]) * (ls[0] - rs[0]) < cross_margin * sw
    wrists_chest_band = (
        sh_y + 0.04 <= lw[1] <= bot_y_lim
        and sh_y + 0.04 <= rw[1] <= bot_y_lim
    )
    elbows_below_shoulders = le[1] > ls[1] + 0.08 and re[1] > rs[1] + 0.08
    wrists_above_elbows = lw[1] <= le[1] + 0.16 and rw[1] <= re[1] + 0.16
    if crossed and wrists_chest_band and elbows_below_shoulders and wrists_above_elbows and ctx.smile_delta < 0.25:
        return 0.88, tr("Arms crossed (Pose Full)")
    return None


def _trig_both_palms_open_low(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    sig = ctx.signals
    hands = sig.hands
    face = sig.face
    if len(hands) < 2 or sig.six_seven_score >= 0.35:
        return None
    h0, h1 = hands[0], hands[1]
    sep_x = abs(h0.palm_center[0] - h1.palm_center[0])
    avg_palm = (h0.palm_size + h1.palm_size) * 0.5
    low_y = face.chin[1] + (face.height * 0.12) if face else 0.54
    both_lower = h0.palm_center[1] > low_y and h1.palm_center[1] > low_y
    if both_lower and h0.is_open_palm and h1.is_open_palm and sep_x > avg_palm * 1.50:
        return 0.86, tr("Both palms open below chest")
    return None


def _trig_hands_on_hips(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    from meme_filter.detector import (
        POSE_LEFT_ELBOW,
        POSE_LEFT_HIP,
        POSE_LEFT_SHOULDER,
        POSE_LEFT_WRIST,
        POSE_RIGHT_ELBOW,
        POSE_RIGHT_HIP,
        POSE_RIGHT_SHOULDER,
        POSE_RIGHT_WRIST,
    )

    pose = ctx.signals.pose
    if pose is None or len(pose.landmarks) <= POSE_RIGHT_WRIST:
        return None
    ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
    le, re = pose.landmarks[POSE_LEFT_ELBOW], pose.landmarks[POSE_RIGHT_ELBOW]
    lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
    if not all(p[2] > 0.55 for p in (ls, rs, le, re, lw, rw)):
        return None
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
    if wrists_below_shoulders and wrists_below_elbows and elbows_flared and hips_ok and ctx.smile_delta < 0.35:
        return 0.88, tr("Hands on hips (Pose Full)")
    return None


# =============================================================================
# TIER 4: ONE-HAND + FACE RELATIVE POSES
# =============================================================================

def _trig_index_at_temple(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    face = ctx.signals.face
    hands = ctx.signals.hands
    if face is None or not hands:
        return None
    fh = max(face.height, 0.04)
    d_fw = ctx.geom.d_fw
    best: tuple[float, str] | None = None
    for h in hands:
        if not ctx.geom.hand_at_face_plane(h, max_palm_ratio=0.74, max_forward_m=0.24):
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
            cand = (conf, tr("Index finger at temple (d={:.2f}fw)", d_temple))
            if best is None or cand[0] > best[0]:
                best = cand
    return best


def _trig_shush_on_lips(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    face = ctx.signals.face
    hands = ctx.signals.hands
    if face is None or not hands:
        return None
    fw = max(face.width, 0.04)
    fh = max(face.height, 0.04)
    d_fw = ctx.geom.d_fw
    best: tuple[float, str] | None = None
    for h in hands:
        if not ctx.geom.hand_at_face_plane(h, max_palm_ratio=0.74, max_forward_m=0.24):
            continue
        if d_fw(h.palm_center, face.center) > 1.15:
            continue
        tip = h.index_tip
        d_mouth_center = d_fw(tip, face.mouth_center)
        centered_on_lips = abs(tip[0] - face.mouth_center[0]) / fw <= 0.16
        in_lips_band = (face.nose[1] - fh * 0.06) <= tip[1] <= (face.chin[1] + fh * 0.02)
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
            cand = (max(0.92, p_mute), tr("Index finger upright against lips ({:.0f}°{})", h.index_angle_deg, m_tag))
            if best is None or cand[0] > best[0]:
                best = cand
    return best


def _trig_index_mouth_or_chin(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    face = ctx.signals.face
    hands = ctx.signals.hands
    if face is None or not hands:
        return None
    fw = max(face.width, 0.04)
    fh = max(face.height, 0.04)
    d_fw = ctx.geom.d_fw
    best: tuple[float, str] | None = None
    for h in hands:
        if not ctx.geom.hand_at_face_plane(h, max_palm_ratio=0.74, max_forward_m=0.24):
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
        is_shush = (
            h.is_index_only
            and (h.index_pointing_up or p_mute >= 0.55)
            and h.index_angle_deg < shush_angle_lim
            and d_mouth_center <= 0.26
            and centered_on_lips
            and in_lips_band
        )
        if is_shush:
            continue
        if (
            (h.is_index_only or (h.index_extended and not h.pinky_extended and not h.ring_extended))
            and (not h.is_peace_sign)
            and (not h.is_ok_pinch)
            and (not h.is_open_palm)
            and min(d_mouth_center, d_mouth_corner, d_chin) <= 0.30
            and in_chin_band
            and (h.index_angle_deg >= 24.0 or not centered_on_lips or d_chin < d_mouth_center)
        ):
            cand = (0.90, tr("Index finger at mouth or chin ({:.0f}°)", h.index_angle_deg))
            if best is None or cand[0] > best[0]:
                best = cand
    return best


def _trig_chin_v_thinking(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    face = ctx.signals.face
    hands = ctx.signals.hands
    if face is None or not hands:
        return None
    fw = max(face.width, 0.04)
    fh = max(face.height, 0.04)
    d_fw = ctx.geom.d_fw
    aspect = ctx.geom.aspect
    y_min = face.nose[1] - fh * 0.12
    y_max = face.chin[1] + fh * 0.32

    def _d2(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _v_cradles_chin(
        tip_a: tuple[float, float],
        tip_b: tuple[float, float],
        v_base: tuple[float, float],
        min_spread: float,
    ) -> float | None:
        if not (y_min <= tip_a[1] <= y_max and y_min <= tip_b[1] <= y_max):
            return None
        if d_fw(tip_a, tip_b) < min_spread:
            return None
        mid_tips = ((tip_a[0] + tip_b[0]) * 0.5, (tip_a[1] + tip_b[1]) * 0.5)
        mid_v = ((v_base[0] + mid_tips[0]) * 0.5, (v_base[1] + mid_tips[1]) * 0.5)
        d_a = d_fw(tip_a, face.chin)
        d_b = d_fw(tip_b, face.chin)
        d_tips = min(d_a, d_b, d_fw(mid_tips, face.chin))
        # Path A: V fingertips touching the chin directly
        if d_tips <= 0.38 and d_a <= 0.65 and d_b <= 0.65:
            return d_tips
        # Path B: Chin resting inside the V cradle (base/mid-V at chin, tips bracketing jaw upward)
        d_cradle = min(d_fw(v_base, face.chin), d_fw(mid_v, face.chin))
        x_lo, x_hi = min(tip_a[0], tip_b[0]), max(tip_a[0], tip_b[0])
        brackets_x = (x_lo - fw * 0.22) <= face.chin[0] <= (x_hi + fw * 0.22)
        tips_above_base = min(tip_a[1], tip_b[1]) <= v_base[1] - fh * 0.05
        if d_cradle <= 0.42 and brackets_x and tips_above_base and d_a <= 0.85 and d_b <= 0.85:
            return d_cradle
        return None

    best: tuple[float, str] | None = None
    for h in hands:
        if not ctx.geom.hand_at_face_plane(h, max_palm_ratio=0.82, max_forward_m=0.24):
            continue
        if d_fw(h.palm_center, face.center) > 1.38:
            continue
        tip = h.index_tip
        d_mouth_center = d_fw(tip, face.mouth_center)
        centered_on_lips = abs(tip[0] - face.mouth_center[0]) / fw <= 0.16
        in_lips_band = (face.nose[1] - fh * 0.06) <= tip[1] <= (face.chin[1] + fh * 0.02)
        p_mute = hagrid_group_score(h.ml_gesture_scores, HAGRID_MUTE_CLASSES)
        shush_angle_lim = 28.0 if p_mute >= 0.55 else 22.0
        is_shush = (
            h.is_index_only
            and (h.index_pointing_up or p_mute >= 0.55)
            and h.index_angle_deg < shush_angle_lim
            and d_mouth_center <= 0.26
            and centered_on_lips
            and in_lips_band
        )
        if is_shush:
            continue

        has_real_lms = (
            len(h.landmarks) >= 21
            and _d2((h.landmarks[8][0], h.landmarks[8][1]), (h.landmarks[5][0], h.landmarks[5][1])) > 1e-4
        )
        p_non_v_chin = max(
            float(h.ml_gesture_scores.get("like", 0.0)),
            float(h.ml_gesture_scores.get("dislike", 0.0)),
            float(h.ml_gesture_scores.get("fist", 0.0)),
        )
        if has_real_lms:
            iso2 = [(p[0] * aspect, p[1]) for p in h.landmarks]
            iso_palm = max(_d2(iso2[0], iso2[9]), _d2(iso2[5], iso2[17]), 0.025 * aspect)
            idx_open_from_mid = (_d2(iso2[8], iso2[12]) > iso_palm * 0.45) and (_d2(iso2[8], iso2[5]) > iso_palm * 0.50)
            thumb_open_for_v = (
                (_d2(iso2[4], iso2[8]) > iso_palm * 0.50)
                and (_d2(iso2[4], iso2[2]) > iso_palm * 0.35)
                and (_d2(iso2[4], iso2[10]) > iso_palm * 0.35)
            )
            im_open_from_ring = (
                (_d2(iso2[8], iso2[16]) > iso_palm * 0.45)
                and (_d2(iso2[12], iso2[16]) > iso_palm * 0.45)
                and (_d2(iso2[8], iso2[5]) > iso_palm * 0.48)
                and (_d2(iso2[12], iso2[9]) > iso_palm * 0.48)
            )
            ti_base = ((h.landmarks[2][0] + h.landmarks[5][0]) * 0.5, (h.landmarks[2][1] + h.landmarks[5][1]) * 0.5)
            im_base = ((h.landmarks[5][0] + h.landmarks[9][0]) * 0.5, (h.landmarks[5][1] + h.landmarks[9][1]) * 0.5)
        else:
            idx_open_from_mid = h.index_extended
            thumb_open_for_v = h.thumb_extended
            im_open_from_ring = h.index_extended and h.middle_extended
            ti_base = h.palm_center
            im_base = h.palm_center

        d_chin: float | None = None
        # Mode 2: index + middle V cradling the chin (✌️ at chin)
        if (
            (
                h.is_peace_sign
                or (h.index_extended and h.middle_extended)
                or (im_open_from_ring and p_non_v_chin < 0.65)
            )
            and (not h.ring_extended)
            and (not h.pinky_extended)
            and (not h.is_open_palm)
            and (not h.is_ok_pinch)
            and (not h.is_closed_fist)
        ):
            d_chin = _v_cradles_chin(h.index_tip, h.middle_tip, im_base, min_spread=0.12)

        # Mode 1: thumb + index V cradling the chin (🤔)
        if (
            d_chin is None
            and (not h.middle_extended)
            and (not h.ring_extended)
            and (not h.pinky_extended)
            and (not h.is_ok_pinch)
            and (not h.is_open_palm)
            and (not h.is_closed_fist)
            and (h.pinch_ratio >= 0.45)
            and (
                (h.index_extended and h.thumb_extended)
                or (idx_open_from_mid and thumb_open_for_v and p_non_v_chin < 0.65)
            )
        ):
            d_chin = _v_cradles_chin(h.thumb_tip, h.index_tip, ti_base, min_spread=0.16)

        if d_chin is not None:
            conf = min(0.94, 0.89 + max(0.0, (0.42 - d_chin) / 0.42) * 0.05)
            cand = (conf, tr("V-shaped hand resting under chin"))
            if best is None or cand[0] > best[0]:
                best = cand
    return best


# =============================================================================
# TIER 5: ONE-HAND DISTINCT GESTURES (incl. newly exposed HaGRIDv2 classes)
# =============================================================================

def _best_hand_match(
    hands: list,
    max_y: float,
    matcher: Callable[[Any], tuple[float, str] | None],
) -> tuple[float, str] | None:
    best: tuple[float, str] | None = None
    for h in hands:
        if h.palm_center[1] > max_y:
            continue
        cand = matcher(h)
        if cand is not None and (best is None or cand[0] > best[0]):
            best = cand
    return best


def _trig_ok_pinch(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    def _m(h):
        if not h.is_ok_pinch:
            return None
        p_ok = hagrid_group_score(h.ml_gesture_scores, HAGRID_OK_CLASSES)
        tag = f"HaGRIDv2 ok {p_ok:.0%}" if p_ok >= 0.45 else f"ratio={h.pinch_ratio:.2f}"
        return max(0.91, p_ok), tr("OK sign with thumb and index finger ({})", tag)

    return _best_hand_match(ctx.signals.hands, float(params.get("max_palm_y", 0.92)), _m)


def _trig_peace_sign(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    def _m(h):
        if not h.is_peace_sign:
            return None
        ml_s = hagrid_group_score(h.ml_gesture_scores, HAGRID_VICTORY_CLASSES)
        tag = f"HaGRIDv2 peace {ml_s:.0%}" if ml_s >= 0.45 else "peace"
        return max(0.90, ml_s), tr("Peace sign ({})", tag)

    return _best_hand_match(ctx.signals.hands, float(params.get("max_palm_y", 0.92)), _m)


def _trig_thumbs_up(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    def _m(h):
        if not h.is_thumbs_up:
            return None
        ml_s = hagrid_group_score(h.ml_gesture_scores, HAGRID_THUMBS_UP_CLASSES)
        tag = f"HaGRIDv2 like {ml_s:.0%}" if ml_s >= 0.45 else "like"
        return max(0.92, ml_s), tr("Thumbs up ({})", tag)

    return _best_hand_match(ctx.signals.hands, float(params.get("max_palm_y", 0.92)), _m)


def _trig_thumbs_down(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    def _m(h):
        if not h.is_thumbs_down:
            return None
        ml_s = hagrid_group_score(h.ml_gesture_scores, HAGRID_THUMBS_DOWN_CLASSES)
        tag = f"HaGRIDv2 dislike {ml_s:.0%}" if ml_s >= 0.45 else "dislike"
        return max(0.92, ml_s), tr("Thumbs down ({})", tag)

    return _best_hand_match(ctx.signals.hands, float(params.get("max_palm_y", 0.92)), _m)


def _trig_closed_fist(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    max_y = float(params.get("max_palm_y", 0.88))

    def _m(h):
        if not h.is_closed_fist:
            return None
        ml_s = hagrid_group_score(h.ml_gesture_scores, HAGRID_FIST_CLASSES)
        tag = f"HaGRIDv2 fist {ml_s:.0%}" if ml_s >= 0.45 else "fist"
        return max(0.87, ml_s), tr("Closed fist ({})", tag)

    return _best_hand_match(ctx.signals.hands, max_y, _m)


def _trig_index_pointing_up(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    face = ctx.signals.face
    d_fw = ctx.geom.d_fw
    strict_erm = bool(params.get("strict_erm", False))

    def _m(h):
        if not h.is_index_only:
            return None
        at_face_depth = ctx.geom.hand_at_face_plane(h, max_palm_ratio=0.74, max_forward_m=0.24)
        if strict_erm:
            far_2d = face is None or d_fw(h.index_tip, face.center) > 0.78
            if not (far_2d or not at_face_depth):
                return None
            p_one = hagrid_group_score(h.ml_gesture_scores, HAGRID_ONE_UP_CLASSES)
            p_point_raw = h.ml_gesture_scores.get("point", 0.0)
            pointing_skyward = (
                (far_2d and h.index_pointing_up and h.index_angle_deg <= 32.0 and p_point_raw < 0.55)
                or (p_one >= 0.62 and h.index_angle_deg <= 40.0 and p_point_raw < 0.45)
            )
            if pointing_skyward:
                tag = f" (HaGRIDv2 one {p_one:.0%})" if p_one >= 0.45 else ""
                return max(0.89, p_one), tr("Index finger raised straight up{}", tag)
            return None

        away_from_face = face is None or d_fw(h.index_tip, face.center) > 0.72 or not at_face_depth
        p_up = hagrid_group_score(h.ml_gesture_scores, HAGRID_POINT_UP_CLASSES)
        pointing_skyward = h.index_pointing_up or p_up >= 0.50 or h.index_angle_deg <= 55.0
        if away_from_face and pointing_skyward:
            tag = f" (HaGRIDv2 {p_up:.0%})" if p_up >= 0.45 else ""
            return max(0.89, p_up), tr("Index finger pointing up (Eureka!){}", tag)
        return None

    return _best_hand_match(ctx.signals.hands, float(params.get("max_palm_y", 0.92)), _m)


def _trig_pointing_forward(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    face = ctx.signals.face
    d_fw = ctx.geom.d_fw

    def _m(h):
        if not h.is_index_only:
            return None
        at_face_depth = ctx.geom.hand_at_face_plane(h, max_palm_ratio=0.74, max_forward_m=0.24)
        far_2d = face is None or d_fw(h.index_tip, face.center) > 0.78
        if not (far_2d or not at_face_depth):
            return None
        p_one = hagrid_group_score(h.ml_gesture_scores, HAGRID_ONE_UP_CLASSES)
        p_point_raw = h.ml_gesture_scores.get("point", 0.0)
        pointing_skyward = (
            (far_2d and h.index_pointing_up and h.index_angle_deg <= 32.0 and p_point_raw < 0.55)
            or (p_one >= 0.62 and h.index_angle_deg <= 40.0 and p_point_raw < 0.45)
        )
        if pointing_skyward:
            return None
        p_pt = hagrid_group_score(h.ml_gesture_scores, HAGRID_POINT_CLASSES)
        tag = f" (HaGRIDv2 {p_pt:.0%})" if p_pt >= 0.45 else ""
        return max(0.87, p_pt), tr("Pointing forward{}", tag)

    return _best_hand_match(ctx.signals.hands, float(params.get("max_palm_y", 0.92)), _m)


def _trig_single_stop_palm(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    if ctx.tier_has_candidates:
        return None
    hands = ctx.signals.hands
    face = ctx.signals.face
    if len(hands) != 1:
        return None
    h = hands[0]
    p_stop = hagrid_group_score(h.ml_gesture_scores, HAGRID_STOP_PALM_CLASSES)
    all_four_ext = h.index_extended and h.middle_extended and h.ring_extended and h.pinky_extended
    upright_palm = (h.middle_tip[1] < h.wrist[1] - h.palm_size * 1.10) and (h.index_angle_deg <= 38.0)
    away_from_head = face is None or ctx.geom.d_fw(h.palm_center, face.center) > 0.65
    max_y = float(params.get("max_palm_y", 0.80))
    if h.is_open_palm and all_four_ext and upright_palm and away_from_head and h.palm_center[1] < max_y:
        if p_stop >= 0.58 or (p_stop == 0.0 and h.ml_gesture == "None"):
            tag = f" (HaGRIDv2 stop {p_stop:.0%})" if p_stop >= 0.45 else ""
            return 0.84, tr("Single open palm held up to stop{}", tag)
    return None


def _make_hagrid_trigger(classes: tuple[str, ...], display_label: str) -> Callable[[TriggerContext, dict[str, Any]], tuple[float, str] | None]:
    def _fn(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
        min_score = float(params.get("min_score", 0.62))
        max_y = float(params.get("max_palm_y", 0.92))
        best: tuple[float, str] | None = None
        for h in ctx.signals.hands:
            if h.palm_center[1] > max_y:
                continue
            sc = hagrid_group_score(h.ml_gesture_scores, classes)
            if sc >= min_score and (best is None or sc > best[0]):
                best = (max(0.84, sc), tr("HaGRIDv2 {} ({:.0%})", display_label, sc))
        return best

    return _fn


def _trig_hagrid_gesture(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    raw_classes = params.get("classes", ())
    if isinstance(raw_classes, str):
        classes = (raw_classes,)
    else:
        classes = tuple(str(c) for c in raw_classes if c)
    if not classes:
        return None
    label = str(params.get("label") or classes[0])
    return _make_hagrid_trigger(classes, label)(ctx, params)


# =============================================================================
# TIER 6: FACIAL EXPRESSION TRIGGERS (0 hands + speech gate)
# =============================================================================

def _trig_tongue_out(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    if not ctx.tongue_active:
        return None
    conf = min(0.97, 0.80 + max(0.0, ctx.tongue_score - 0.50) * 0.34)
    return conf, tr("Tongue out ({})", ctx.tongue_tag)


def _trig_close_zoom_wide_eyes(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    face = ctx.signals.face
    if face is None:
        return None
    if bool(params.get("block_on_tongue", True)) and ctx.tongue_active:
        return None
    min_zoom = float(params.get("min_zoom_ratio", 1.32))
    min_face_h = float(params.get("min_face_height", 0.46))
    max_pitch = float(params.get("max_pitch_delta", 10.0))
    check_au5 = bool(params.get("check_au5", True))
    close_zoom = (ctx.zoom_ratio >= min_zoom) if ctx.base.calibrated else (face.height >= min_face_h)
    wide_eyes = (
        max(ctx.brow_l_d, ctx.brow_r_d, ctx.brow_in_d) >= 0.22
        or (ctx.has_au and (ctx.au1_p >= 0.45 or ctx.au2_p >= 0.45 or (check_au5 and ctx.au5_i >= 0.85)))
    )
    if close_zoom and wide_eyes and ctx.jaw_open < 0.14 and ctx.pitch_delta <= max_pitch:
        conf = min(0.96, 0.82 + max(0.0, ctx.zoom_ratio - 1.25) * 0.25)
        return conf, tr("Close to camera ({:.2f}x) with wide eyes", ctx.zoom_ratio)
    return None


def _trig_asymmetric_eyebrow_raise(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    brow_asym = abs(ctx.brow_l_d - ctx.brow_r_d)
    brow_max = max(ctx.brow_l_d, ctx.brow_r_d)
    brow_min = min(ctx.brow_l_d, ctx.brow_r_d)
    rock_au_ok = (not ctx.has_au) or (
        ctx.au1_p >= 0.35 or ctx.au2_p >= 0.35 or (ctx.au4_p >= 0.50 and ctx.au1_p >= 0.20)
    )
    rock_emo_ok = (not ctx.has_emo) or (ctx.emo_hap < 0.45 and ctx.emo_neu < 0.72)
    if brow_asym >= 0.23 and brow_max >= 0.24 and brow_min < 0.18 and ctx.jaw_open < 0.12 and rock_au_ok and rock_emo_ok:
        conf = min(0.96, 0.78 + brow_asym * 0.35 + (0.05 if ctx.au1_p >= 0.50 else 0.0))
        au_tag = f"AU1={ctx.au1_p:.2f} AU4={ctx.au4_p:.2f}" if ctx.has_au else f"asym={brow_asym:.2f}"
        return conf, tr("One eyebrow raised ({})", au_tag)
    return None


def _trig_asymmetric_eye_wink(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    if bool(params.get("block_on_tongue", True)) and ctx.tongue_active:
        return None
    blink_max = max(ctx.blink_l, ctx.blink_r)
    blink_min = min(ctx.blink_l, ctx.blink_r)
    blink_asym = abs(ctx.blink_l - ctx.blink_r)
    if blink_max >= 0.56 and blink_min <= 0.24 and blink_asym >= 0.34 and ctx.jaw_open < 0.14:
        side = tr("left") if ctx.blink_l > ctx.blink_r else tr("right")
        conf = min(0.95, 0.80 + min(blink_asym, 0.6) * 0.24)
        return conf, tr("Winking {} (asym={:.2f})", side, blink_asym)
    return None


def _trig_eyes_squint_press_lips(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    if bool(params.get("block_on_tongue", True)) and ctx.tongue_active:
        return None
    eyes_shut_sustain = (
        ctx.blink_l >= 0.56 and ctx.blink_r >= 0.56 and ctx.signals.eyes_closed_duration >= 0.24
    )
    eyes_squint_hard = (
        ctx.squint_l >= 0.48 and ctx.squint_r >= 0.48 and ctx.blink_l >= 0.45 and ctx.blink_r >= 0.45
    )
    lips_suppressed = (
        ctx.pucker_delta >= 0.25
        or ctx.press_delta >= 0.22
        or (ctx.has_au and (ctx.au23_p >= 0.45 or ctx.au24_p >= 0.45 or (ctx.au12_p >= 0.45 and ctx.jaw_open < 0.06)))
    )
    speed_au_ok = (not ctx.has_au) or (ctx.au7_p >= 0.48 or ctx.au6_p >= 0.42)
    speed_emo_ok = (not ctx.has_emo) or (ctx.emo_neu < 0.58)
    if (eyes_shut_sustain or eyes_squint_hard) and lips_suppressed and ctx.jaw_open < 0.10 and speed_au_ok and speed_emo_ok:
        conf = min(0.95, 0.80 + (ctx.au7_p * 0.10 if ctx.has_au else 0.06))
        au_tag = f"AU7={ctx.au7_p:.2f} AU6={ctx.au6_p:.2f}" if ctx.has_au else "squint+pucker"
        return conf, tr("Eyes squeezed shut with lips pressed together ({})", au_tag)
    return None


def _trig_shocked_o_mouth(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    if bool(params.get("block_on_tongue", True)) and ctx.tongue_active:
        return None
    use_round_mouth = bool(params.get("use_round_mouth", False))
    shock_brow = (
        max(ctx.brow_in_d, ctx.brow_l_d, ctx.brow_r_d) >= 0.24
        or (ctx.has_au and (ctx.au1_p >= 0.50 or ctx.au2_p >= 0.50 or ctx.au5_i >= 0.75))
    )
    if use_round_mouth and ctx.round_mouth:
        conf = min(0.96, 0.86 + 0.05 * shock_brow + 0.08 * (ctx.emo_surp + ctx.emo_fear))
        tag = f"O={ctx.lip_ratio:.2f}, jaw={ctx.jaw_open:.2f}"
        return conf, tr("Surprised O-shaped mouth ({})", tag)

    shock_emo_ok = (not ctx.has_emo) or ((ctx.emo_surp + ctx.emo_fear) >= 0.40 and ctx.emo_hap < 0.40 and ctx.arousal >= 0.18)
    shock_au_ok = (not ctx.has_au) or (
        ctx.au1_p >= 0.45 or ctx.au2_p >= 0.45 or ctx.au5_i >= 0.70 or ctx.au25_i >= 0.65 or ctx.au26_i >= 0.55
    )
    if ctx.jaw_delta >= 0.24 and ctx.jaw_open >= 0.26 and shock_brow and shock_emo_ok and shock_au_ok:
        fx = ctx.signals.face_expr
        conf = min(0.96, 0.76 + (ctx.emo_surp + ctx.emo_fear) * 0.16 + min(ctx.jaw_open, 0.6) * 0.12)
        tag = (
            f"{fx.top_emotion} {fx.top_emotion_score:.0%}, AU5={ctx.au5_i:.1f}"
            if (ctx.has_emo and ctx.has_au and fx is not None)
            else f"jaw={ctx.jaw_open:.2f}"
        )
        return conf, tr("Shocked O-shaped mouth ({})", tag)
    return None


def _trig_angry_frown(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    face = ctx.signals.face
    if face is None:
        return None
    if bool(params.get("block_on_tongue", True)) and ctx.tongue_active:
        return None
    close_zoom = (ctx.zoom_ratio >= 1.32) if ctx.base.calibrated else (face.height >= 0.46)
    angry_brow = (ctx.brow_down_d >= 0.22 and ctx.brow_down_raw >= 0.26) or (
        ctx.has_au and (ctx.au4_p >= max(0.55, ctx.base.au4_pre + 0.32) or ctx.au4_i >= 1.25)
    )
    angry_emo_ok = (not ctx.has_emo) or (
        (ctx.emo_ang + ctx.emo_disg + ctx.emo_cont * 0.5) >= 0.42 and ctx.emo_hap < 0.25 and ctx.emo_neu < 0.60
    )
    angry_au_ok = (not ctx.has_au) or (ctx.au4_p >= 0.45 or ctx.au4_i >= 0.90)
    if (
        angry_brow
        and angry_emo_ok
        and angry_au_ok
        and ctx.blink_l < 0.45
        and ctx.blink_r < 0.45
        and ctx.jaw_open < 0.14
        and ctx.smile_delta < 0.20
        and not close_zoom
    ):
        conf = min(0.95, 0.77 + min(ctx.brow_down_raw, 0.7) * 0.18 + (0.08 if ctx.emo_ang >= 0.45 else 0.0))
        tag = f"Anger {ctx.emo_ang:.0%}, AU4={ctx.au4_p:.2f}" if (ctx.has_emo and ctx.has_au) else f"browDown={ctx.brow_down_raw:.2f}"
        return conf, tr("Angry frown ({})", tag)
    return None


def _trig_extreme_side_eye_gaze(ctx: TriggerContext, params: dict[str, Any]) -> tuple[float, str] | None:
    if bool(params.get("block_on_tongue", True)) and ctx.tongue_active:
        return None
    gaze_bs_strong = max(ctx.gaze_l_d, ctx.gaze_r_d) >= 0.34 and max(ctx.eye_look_left, ctx.eye_look_right) >= 0.46
    gaze_iris_strong = ctx.iris_delta >= 0.23 and max(ctx.eye_look_left, ctx.eye_look_right) >= 0.30
    if (
        ctx.yaw_abs <= 18.0
        and (gaze_bs_strong or gaze_iris_strong)
        and ctx.blink_l < 0.45
        and ctx.blink_r < 0.45
        and ctx.jaw_open < 0.12
        and ((not ctx.has_emo) or ctx.emo_hap < 0.55)
    ):
        side = tr("left") if (ctx.eye_look_left > ctx.eye_look_right) else tr("right")
        conf = min(0.94, 0.78 + max(max(ctx.gaze_l_d, ctx.gaze_r_d), ctx.iris_delta) * 0.25)
        return conf, tr("Looking far {} (iris={:.2f})", side, ctx.iris_delta)
    return None


def _trig_closed_lip_smirk(ctx: TriggerContext, _params: dict[str, Any]) -> tuple[float, str] | None:
    brow_asym = abs(ctx.brow_l_d - ctx.brow_r_d)
    chill_lips_closed = ctx.jaw_open < 0.11 and ((not ctx.has_au) or (ctx.au25_i < 0.85 and ctx.au26_i < 0.65))
    chill_emo_ok = (not ctx.has_emo) or (
        (ctx.emo_ang + ctx.emo_disg) < 0.35
        and ctx.arousal <= 0.54
        and (
            ((ctx.emo_hap + ctx.emo_cont) >= 0.22 and ctx.valence >= 0.02 and ctx.emo_neu < 0.80)
            or (ctx.smile_delta >= 0.22 and ctx.emo_neu < 0.85 and ctx.valence >= -0.02)
        )
    )
    chill_au_ok = (not ctx.has_au) or (
        (
            ctx.au12_p >= max(0.32, ctx.base.au12_pre + 0.16)
            or ctx.au14_p >= 0.35
            or ctx.au12_i >= 0.42
            or ctx.smile_delta >= 0.24
        )
        and ctx.au4_i < 0.95
    )
    if (
        chill_lips_closed
        and 0.13 <= ctx.smile_delta <= 0.68
        and ctx.blink_l < 0.42
        and ctx.blink_r < 0.42
        and brow_asym < 0.22
        and chill_emo_ok
        and chill_au_ok
    ):
        conf = min(0.93, 0.78 + min(ctx.smile_delta, 0.4) * 0.25 + (0.05 if (ctx.au12_p >= 0.40 or ctx.au14_p >= 0.40) else 0.0))
        tag = f"V={ctx.valence:+.2f} AU12={ctx.au12_p:.2f}" if (ctx.has_emo and ctx.has_au) else f"smirk={ctx.smile_delta:.2f}"
        return conf, tr("Relaxed closed-mouth smile ({})", tag)
    return None


# =============================================================================
# CANONICAL TRIGGER REGISTRY
# =============================================================================

TRIGGER_REGISTRY: dict[str, TriggerDef] = {
    # Tier 1: YOLO held objects
    "holding_cup": TriggerDef("holding_cup", TIER_OBJECT, "object", "holding_cup", _trig_holding_cup, "Held cup or wine glass (YOLO11n)."),
    "holding_phone": TriggerDef("holding_phone", TIER_OBJECT, "object", "holding_phone", _trig_holding_phone, "Held cell phone (YOLO11n)."),
    "holding_object": TriggerDef("holding_object", TIER_OBJECT, "object", None, _trig_holding_object, "Any held COCO object specified via params.object."),

    # Tier 2: Urgent motion / priority hand gestures
    "six_seven_motion": TriggerDef("six_seven_motion", TIER_URGENT_HAND, "hand", "six_seven", _trig_six_seven, "Alternating up/down two-hand 6-7 motion."),
    "middle_finger_up": TriggerDef("middle_finger_up", TIER_URGENT_HAND, "hand", "middle_finger", _trig_middle_finger, "Middle finger raised (1 or 2 hands)."),

    # Tier 3: Two-hand & upper-body poses
    "hands_on_head": TriggerDef("hands_on_head", TIER_TWO_HAND_BODY, "hand", "hands_on_head", _trig_hands_on_head, "Both hands on the sides of the head.", eval_order=10),
    "wakanda_xsign": TriggerDef("wakanda_xsign", TIER_TWO_HAND_BODY, "hand", "xsign", _trig_wakanda_xsign, "Arms/hands crossed into an X over the chest.", eval_order=20),
    "absolute_cinema": TriggerDef("absolute_cinema", TIER_TWO_HAND_BODY, "hand", "hands_up", _trig_absolute_cinema, "Both open palms raised high and spread apart.", eval_order=30),
    "timeout_t_hands": TriggerDef("timeout_t_hands", TIER_TWO_HAND_BODY, "hand", "timeout", _trig_timeout_t_hands, "Hands forming a T timeout sign.", eval_order=40),
    "two_hand_heart": TriggerDef("two_hand_heart", TIER_TWO_HAND_BODY, "hand", "hand_heart", _trig_two_hand_heart, "Two hands curved together into a heart.", eval_order=50),
    "hands_clasped": TriggerDef("hands_clasped", TIER_TWO_HAND_BODY, "hand", "holy", _trig_hands_clasped, "Palms pressed or clasped together in front of chest.", eval_order=60),
    "arms_crossed": TriggerDef("arms_crossed", TIER_TWO_HAND_BODY, "body", "arms_crossed", _trig_arms_crossed, "Arms crossed in front of chest (Pose Full).", default_priority=-1, eval_order=70),
    "both_palms_open_low": TriggerDef("both_palms_open_low", TIER_TWO_HAND_BODY, "hand", "palms_low", _trig_both_palms_open_low, "Both open palms held low below the chin.", eval_order=80),
    "hands_on_hips": TriggerDef("hands_on_hips", TIER_TWO_HAND_BODY, "body", "hands_on_hips", _trig_hands_on_hips, "Hands on hips with flared elbows (Pose Full).", eval_order=90),

    # Tier 4: One-hand + face relative poses
    "index_at_temple": TriggerDef("index_at_temple", TIER_HAND_FACE, "hand", "finger_at_temple", _trig_index_at_temple, "Index finger touching temple.", eval_order=10),
    "shush_finger_on_lips": TriggerDef("shush_finger_on_lips", TIER_HAND_FACE, "hand", "mute", _trig_shush_on_lips, "Index finger upright at center of lips.", eval_order=20),
    "index_near_mouth_or_chin": TriggerDef("index_near_mouth_or_chin", TIER_HAND_FACE, "hand", "finger_on_chin", _trig_index_mouth_or_chin, "Index finger resting near mouth corner or chin.", eval_order=30),
    "chin_v_thinking": TriggerDef("chin_v_thinking", TIER_HAND_FACE, "hand", "chin_v", _trig_chin_v_thinking, "Thumb+index or index+middle V cradling the chin.", eval_order=35),

    # Tier 5: One-hand distinct gestures
    "ok_pinch": TriggerDef("ok_pinch", TIER_ONE_HAND, "hand", "ok", _trig_ok_pinch, "Thumb-index OK pinch."),
    "peace_sign": TriggerDef("peace_sign", TIER_ONE_HAND, "hand", "peace", _trig_peace_sign, "Victory / peace sign."),
    "thumbs_up": TriggerDef("thumbs_up", TIER_ONE_HAND, "hand", "like", _trig_thumbs_up, "Thumbs up."),
    "thumbs_down": TriggerDef("thumbs_down", TIER_ONE_HAND, "hand", "dislike", _trig_thumbs_down, "Thumbs down."),
    "closed_fist": TriggerDef("closed_fist", TIER_ONE_HAND, "hand", "fist", _trig_closed_fist, "Closed fist raised."),
    "index_pointing_up": TriggerDef("index_pointing_up", TIER_ONE_HAND, "hand", "one", _trig_index_pointing_up, "Index finger pointing upward away from face."),
    "pointing_forward": TriggerDef("pointing_forward", TIER_ONE_HAND, "hand", "point", _trig_pointing_forward, "Index finger pointing forward/sideways."),
    "single_stop_palm": TriggerDef("single_stop_palm", TIER_ONE_HAND, "hand", "stop", _trig_single_stop_palm, "Single upright open palm facing camera.", default_priority=-1, eval_order=200),

    # Tier 5 (newly exposed HaGRIDv2 34-class ONNX single-hand triggers)
    "hagrid_gesture": TriggerDef("hagrid_gesture", TIER_ONE_HAND, "hand", None, _trig_hagrid_gesture, "Any native HaGRIDv2 class(es) via params.classes."),
    "call_me": TriggerDef("call_me", TIER_ONE_HAND, "hand", "call", _make_hagrid_trigger(HAGRID_CALL_CLASSES, "call"), "HaGRIDv2 'call' / shaka gesture."),
    "rock_on": TriggerDef("rock_on", TIER_ONE_HAND, "hand", "rock", _make_hagrid_trigger(HAGRID_ROCK_CLASSES, "rock"), "HaGRIDv2 'rock' / horns gesture."),
    "finger_gun": TriggerDef("finger_gun", TIER_ONE_HAND, "hand", "three_gun", _make_hagrid_trigger(HAGRID_FINGER_GUN_CLASSES, "three_gun"), "HaGRIDv2 'three_gun' / finger gun gesture."),
    "finger_heart": TriggerDef("finger_heart", TIER_ONE_HAND, "hand", "thumb_index", _make_hagrid_trigger(HAGRID_FINGER_HEART_CLASSES, "thumb_index"), "HaGRIDv2 'thumb_index' finger heart gesture."),
    "tiny_pinch": TriggerDef("tiny_pinch", TIER_ONE_HAND, "hand", "thumb_index2", _make_hagrid_trigger(HAGRID_TINY_PINCH_CLASSES, "thumb_index2"), "HaGRIDv2 'thumb_index2' tiny pinch gesture."),
    "little_finger": TriggerDef("little_finger", TIER_ONE_HAND, "hand", "little_finger", _make_hagrid_trigger(HAGRID_LITTLE_FINGER_CLASSES, "little_finger"), "HaGRIDv2 'little_finger' pinky gesture."),
    "three_fingers": TriggerDef("three_fingers", TIER_ONE_HAND, "hand", "three", _make_hagrid_trigger(HAGRID_THREE_CLASSES, "three"), "HaGRIDv2 three-finger gesture (three/three2/three3)."),
    "four_fingers": TriggerDef("four_fingers", TIER_ONE_HAND, "hand", "four", _make_hagrid_trigger(HAGRID_FOUR_CLASSES, "four"), "HaGRIDv2 four-finger gesture."),
    "take_picture": TriggerDef("take_picture", TIER_ONE_HAND, "hand", "take_picture", _make_hagrid_trigger(HAGRID_TAKE_PICTURE_CLASSES, "take_picture"), "HaGRIDv2 'take_picture' camera frame gesture."),
    "grabbing": TriggerDef("grabbing", TIER_ONE_HAND, "hand", "grabbing", _make_hagrid_trigger(HAGRID_GRABBING_CLASSES, "grabbing"), "HaGRIDv2 grabbing/grip gesture."),

    # Tier 6: Facial expressions (0 hands + speech gate)
    "tongue_out": TriggerDef("tongue_out", TIER_FACE, "face", None, _trig_tongue_out, "Tongue protruding (face-lens ONNX + dark-cavity guard)."),
    "close_zoom_wide_eyes": TriggerDef("close_zoom_wide_eyes", TIER_FACE, "face", None, _trig_close_zoom_wide_eyes, "Face leaned close to camera with wide eyes/raised brows."),
    "asymmetric_eyebrow_raise": TriggerDef("asymmetric_eyebrow_raise", TIER_FACE, "face", None, _trig_asymmetric_eyebrow_raise, "One eyebrow raised sharply while the other stays down."),
    "asymmetric_eye_wink": TriggerDef("asymmetric_eye_wink", TIER_FACE, "face", None, _trig_asymmetric_eye_wink, "One eye tightly closed while the other remains open."),
    "eyes_squint_press_lips": TriggerDef("eyes_squint_press_lips", TIER_FACE, "face", None, _trig_eyes_squint_press_lips, "Eyes squinted/shut with pressed lips (trying not to laugh)."),
    "shocked_o_mouth": TriggerDef("shocked_o_mouth", TIER_FACE, "face", None, _trig_shocked_o_mouth, "Shocked O-shaped open mouth + surprise/AU5/AU26."),
    "angry_frown": TriggerDef("angry_frown", TIER_FACE, "face", None, _trig_angry_frown, "Angry furrowed brows (AU4 / Anger emotion)."),
    "extreme_side_eye_gaze": TriggerDef("extreme_side_eye_gaze", TIER_FACE, "face", None, _trig_extreme_side_eye_gaze, "Straight head with strong horizontal side-eye gaze."),
    "closed_lip_smirk": TriggerDef("closed_lip_smirk", TIER_FACE, "face", None, _trig_closed_lip_smirk, "Relaxed closed-lip smirk (low AU12, calm arousal)."),
}


def parse_meme_triggers(meme: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize a meme's `triggers` entries (strings or dicts) into canonical dicts."""
    raw = meme.get("triggers")
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for entry in raw:
        if isinstance(entry, str) and entry.strip():
            out.append({"id": entry.strip(), "params": {}, "priority": None, "debug_label": None})
        elif isinstance(entry, dict) and entry.get("id"):
            out.append(
                {
                    "id": str(entry["id"]).strip(),
                    "params": dict(entry.get("params") or {}),
                    "priority": int(entry["priority"]) if entry.get("priority") is not None else None,
                    "debug_label": str(entry["debug_label"]).strip() if entry.get("debug_label") else None,
                }
            )
    return out


def compile_declarative_bindings(memes: list[dict[str, Any]]) -> tuple[dict[int, list[tuple[str, TriggerDef, dict[str, Any], int]]], bool, bool]:
    """Group pack triggers by priority tier and detect special flags (round_mouth, six_seven)."""
    by_tier: dict[int, list[tuple[str, TriggerDef, dict[str, Any], int]]] = {
        t: [] for t in (TIER_OBJECT, TIER_URGENT_HAND, TIER_TWO_HAND_BODY, TIER_HAND_FACE, TIER_ONE_HAND, TIER_FACE)
    }
    uses_round_mouth = False
    uses_six_seven = False
    for meme in memes:
        mid = meme["id"]
        for entry in parse_meme_triggers(meme):
            tdef = TRIGGER_REGISTRY.get(entry["id"])
            if tdef is None:
                continue
            prio = entry["priority"] if entry["priority"] is not None else tdef.default_priority
            by_tier[tdef.tier].append((mid, tdef, entry["params"], prio))
            if tdef.id == "shocked_o_mouth" and bool(entry["params"].get("use_round_mouth", False)):
                uses_round_mouth = True
            if tdef.id == "six_seven_motion":
                uses_six_seven = True
    for tier in by_tier:
        by_tier[tier].sort(key=lambda item: item[1].eval_order)
    return by_tier, uses_round_mouth, uses_six_seven


def make_declarative_classifier(
    memes: list[dict[str, Any]],
    idle_message: str,
) -> Callable[..., tuple[str | None, float, str, list[tuple[str, float, str]]]]:
    """Build a priority-tiered classifier function purely from a pack manifest's triggers."""
    by_tier, uses_round_mouth, _ = compile_declarative_bindings(memes)

    def _classify(
        signals: "FrameSignals",
        baseline: PersonalBaseline | None = None,
        face_expressions_enabled: bool = True,
    ) -> tuple[str | None, float, str, list[tuple[str, float, str]]]:
        ctx = TriggerContext.build(signals, baseline=baseline, face_expressions_enabled=face_expressions_enabled)

        for tier in (TIER_OBJECT, TIER_URGENT_HAND, TIER_TWO_HAND_BODY, TIER_HAND_FACE, TIER_ONE_HAND):
            bindings = by_tier[tier]
            if not bindings:
                continue
            ranked: list[tuple[int, float, str, str]] = []
            ctx.tier_has_candidates = False
            for mid, tdef, params, prio in bindings:
                hit = tdef.fn(ctx, params)
                if hit is not None:
                    score = min(1.0, max(0.0, float(hit[0])))
                    ranked.append((prio, score, mid, hit[1]))
                    ctx.tier_has_candidates = True
            if ranked:
                ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
                candidates = [(mid, score, rsn) for _, score, mid, rsn in ranked]
                top = candidates[0]
                return top[0], top[1], top[2], candidates

        # Tier 6: Facial expressions (0 hands + speech gate)
        face_bindings = by_tier[TIER_FACE]
        if face_bindings and face_expressions_enabled and signals.face is not None and len(signals.hands) == 0:
            talking_bypass = uses_round_mouth and ctx.round_mouth and signals.jaw_held_open
            if signals.is_talking and not talking_bypass:
                return None, 0.0, tr("Speaking (expression detection paused)..."), []
            ranked_face: list[tuple[int, float, str, str]] = []
            for mid, tdef, params, prio in face_bindings:
                hit = tdef.fn(ctx, params)
                if hit is not None:
                    score = min(1.0, max(0.0, float(hit[0])))
                    ranked_face.append((prio, score, mid, hit[1]))
            if ranked_face:
                ranked_face.sort(key=lambda item: (item[0], item[1]), reverse=True)
                candidates = [(mid, score, rsn) for _, score, mid, rsn in ranked_face]
                top = candidates[0]
                return top[0], top[1], top[2], candidates

        return None, 0.0, idle_message, []

    return _classify


def make_declarative_debug_summarizers(
    memes: list[dict[str, Any]],
    hand_labels: dict[str, str],
) -> tuple[Callable[["DetectionResult"], tuple[str, bool]], Callable[["DetectionResult"], str]]:
    """Build Debug telemetry & OpenCV ASCII badge formatters from manifest labels & triggers."""
    _, _, uses_six_seven = compile_declarative_bindings(memes)
    arms_crossed_ids: dict[str, str] = {}
    for meme in memes:
        mid = meme["id"]
        if mid in hand_labels:
            continue
        for entry in parse_meme_triggers(meme):
            if entry["id"] == "arms_crossed" and entry["debug_label"]:
                arms_crossed_ids[mid] = entry["debug_label"]

    def _resolve_label(mid: str | None, reason: str, sig: "FrameSignals") -> str | None:
        if not mid:
            return None
        if mid in hand_labels:
            return hand_labels[mid]
        if mid in arms_crossed_ids:
            rsn = reason or ""
            if "Arms crossed" in rsn or "Khoanh" in rsn or detect_arms_crossed_pose(sig):
                return arms_crossed_ids[mid]
        return None

    extra_fn = (
        (
            lambda sig, seen: (
                [f"six_seven {sig.six_seven_score:.0%}"]
                if not any(hand_labels.get(s) == "six_seven" for s in seen) and sig.six_seven_score >= 0.35
                else []
            )
        )
        if uses_six_seven
        else None
    )
    fallback_fn = (
        (lambda sig: f"six_seven {sig.six_seven_score:.0%}" if sig.six_seven_score >= 0.35 else "")
        if uses_six_seven
        else None
    )

    def _summarize(result: "DetectionResult") -> tuple[str, bool]:
        return summarize_pack_debug_gestures(result, _resolve_label, extra_entries=extra_fn)

    def _summarize_ascii(result: "DetectionResult") -> str:
        return summarize_pack_debug_gesture_ascii(result, _resolve_label, fallback=fallback_fn)

    return _summarize, _summarize_ascii

"""V3 Multi-Pack Hybrid Computer Vision Engine:
MediaPipe FaceLandmarker (478 pts + 52 Blendshapes + Iris Gaze) + GestureRecognizer (ML Hand Gestures)
+ PoseLandmarker Full + YOLO11n ONNX Cup & Cell Phone Detector
+ Option 1: EmotiEffLib ONNX (8 AffectNet Emotions + Valence/Arousal)
+ Option 2: LibreFace 2.0 ONNX (12 FACS AU Presence + 12 AU Intensities + 512-dim AU Embedding)
+ Speech/Blink Rejection Gate + Pack-Aware Personal Few-Shot ML Classifier.
"""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from meme_filter.face_expression import DualFaceExpressionAnalyzer, FaceExpressionSignals
from meme_filter.packs import DEFAULT_PACK_ID, PackSpec, load_pack, normalize_pack_id, resolve_profile_path
from meme_filter.packs.classic import HAND_MEME_GESTURE_LABELS as CLASSIC_HAND_GESTURE_LABELS
from meme_filter.personal_model import (
    FACE_MEME_IDS,
    NEUTRAL_CLASS,
    PersonalBaseline,
    PersonalMemeClassifier,
)
from meme_filter.yolo_cup import YoloCupBox, YoloCupDetector

# Backward-compatible aliases
CupBox = YoloCupBox
HAND_MEME_GESTURE_LABELS = CLASSIC_HAND_GESTURE_LABELS

# MediaPipe FaceLandmarker key indices (478-point mesh)
LM_NOSE_TIP = 1
LM_CHIN = 152
LM_FOREHEAD = 10
LM_LEFT_CHEEK = 234
LM_RIGHT_CHEEK = 454
LM_MOUTH_TOP = 13
LM_MOUTH_BOTTOM = 14
LM_MOUTH_LEFT = 61
LM_MOUTH_RIGHT = 291
LM_LEFT_EYE_OUTER = 33
LM_LEFT_EYE_INNER = 133
LM_RIGHT_EYE_INNER = 362
LM_RIGHT_EYE_OUTER = 263
LM_LEFT_TEMPLE = 127
LM_RIGHT_TEMPLE = 356
LM_LEFT_IRIS = 468
LM_RIGHT_IRIS = 473

# MediaPipe PoseLandmarker indices
POSE_NOSE = 0
POSE_LEFT_EAR = 7
POSE_RIGHT_EAR = 8
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_ELBOW = 13
POSE_RIGHT_ELBOW = 14
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16
POSE_LEFT_HIP = 23
POSE_RIGHT_HIP = 24


@dataclass
class HandFeatures:
    """Geometric + Google ML GestureRecognizer features for one detected hand."""

    landmarks: list[tuple[float, float, float]]
    handedness: str
    wrist: tuple[float, float]
    palm_center: tuple[float, float]
    palm_size: float
    thumb_tip: tuple[float, float]
    index_tip: tuple[float, float]
    index_mcp: tuple[float, float]
    middle_tip: tuple[float, float]
    thumb_up: bool
    thumb_extended: bool
    index_extended: bool
    middle_extended: bool
    ring_extended: bool
    pinky_extended: bool
    pinch_ratio: float
    index_angle_deg: float
    index_pointing_up: bool
    is_open_palm: bool
    is_closed_fist: bool
    is_peace_sign: bool
    is_thumbs_up: bool
    is_ok_pinch: bool
    is_index_only: bool
    is_middle_only: bool = False
    ml_gesture: str = "None"
    ml_gesture_score: float = 0.0
    ml_gesture_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class FaceFeatures:
    """Extracted facial anchor geometry, 3D head orientation, and 52 ARKit blendshapes."""

    landmarks: list[tuple[float, float, float]]
    blendshapes: dict[str, float]
    center: tuple[float, float]
    width: float
    height: float
    nose: tuple[float, float]
    mouth_center: tuple[float, float]
    mouth_left: tuple[float, float]
    mouth_right: tuple[float, float]
    chin: tuple[float, float]
    left_temple: tuple[float, float]
    right_temple: tuple[float, float]
    left_eye_outer: tuple[float, float]
    right_eye_outer: tuple[float, float]
    forehead: tuple[float, float]
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    iris_gaze_x: float = 0.0


@dataclass
class PoseFeatures:
    """Extracted body landmarks (normalized x, y, visibility) + optional 3D world landmarks (meters)."""

    landmarks: list[tuple[float, float, float]]
    world_landmarks: list[tuple[float, float, float, float]] = field(default_factory=list)


@dataclass
class FrameSignals:
    """All CV signals extracted for one frame (shared superset across all packs)."""

    face: FaceFeatures | None = None
    hands: list[HandFeatures] = field(default_factory=list)
    pose: PoseFeatures | None = None
    cups: list[CupBox] = field(default_factory=list)
    cup_is_held: bool = False
    phones: list[CupBox] = field(default_factory=list)
    phone_is_held: bool = False
    six_seven_score: float = 0.0
    eyes_closed_duration: float = 0.0
    face_expr: FaceExpressionSignals | None = None
    is_talking: bool = False
    jaw_motion_std: float = 0.0
    aspect_ratio: float = 1.0


@dataclass
class DetectionResult:
    """Final per-frame detection result passed to the UI renderer."""

    active_meme_id: str | None
    raw_meme_id: str | None
    confidence: float
    reason: str
    signals: FrameSignals
    candidates: list[tuple[str, float, str]] = field(default_factory=list)
    fps: float = 0.0
    hold_progress: float = 0.0
    source: str = "auto"  # "auto" or "personal"
    pack_id: str = DEFAULT_PACK_ID


def describe_hand_gesture(hand: HandFeatures) -> str:
    """Return a concise Open_Palm-style fused geometric + ML label with confidence % for one detected hand."""
    ps = max(hand.palm_size, 0.025)

    if hand.is_middle_only:
        mid_mcp_y = hand.landmarks[9][1] if len(hand.landmarks) > 9 else hand.palm_center[1]
        mid_up = max(0.0, (mid_mcp_y - hand.middle_tip[1]) / ps)
        geom_sc = min(0.97, 0.78 + min(0.19, max(0.0, mid_up - 0.35) * 0.18))
        return f"Middle_Finger {geom_sc:.0%}"

    if hand.is_ok_pinch:
        ext_others = sum([hand.middle_extended, hand.ring_extended, hand.pinky_extended])
        pinch_tight = max(0.0, min(1.0, (0.36 - hand.pinch_ratio) / 0.28))
        geom_sc = min(0.97, 0.74 + pinch_tight * 0.16 + (0.06 if ext_others >= 3 else 0.02))
        return f"OK_Pinch {geom_sc:.0%}"

    if hand.is_peace_sign:
        v_spread = _dist2d(hand.index_tip, hand.middle_tip) / ps
        geom_sc = min(0.93, 0.78 + min(0.15, max(0.0, v_spread - 0.20) * 0.30))
        sc = max(hand.ml_gesture_scores.get("Victory", 0.0), geom_sc)
        return f"Victory {sc:.0%}"

    if hand.is_thumbs_up:
        th_up = max(0.0, (hand.palm_center[1] - hand.thumb_tip[1]) / ps)
        geom_sc = min(0.93, 0.80 + min(0.13, th_up * 0.12))
        sc = max(hand.ml_gesture_scores.get("Thumb_Up", 0.0), geom_sc)
        return f"Thumb_Up {sc:.0%}"

    if hand.is_closed_fist:
        geom_sc = 0.85
        if len(hand.landmarks) >= 21:
            avg_d = sum(_dist2d((hand.landmarks[t][0], hand.landmarks[t][1]), hand.palm_center) for t in (8, 12, 16, 20)) / (4.0 * ps)
            geom_sc = min(0.93, max(0.76, 0.96 - max(0.0, avg_d - 0.45) * 0.30))
        sc = max(hand.ml_gesture_scores.get("Closed_Fist", 0.0), geom_sc)
        return f"Closed_Fist {sc:.0%}"

    if hand.is_index_only:
        if hand.index_pointing_up:
            geom_sc = min(0.94, 0.80 + max(0.0, (50.0 - hand.index_angle_deg) / 50.0) * 0.14)
            sc = max(hand.ml_gesture_scores.get("Pointing_Up", 0.0), geom_sc)
            return f"Pointing_Up {sc:.0%}"
        idx_reach = _dist2d(hand.index_mcp, hand.index_tip) / ps
        geom_sc = min(0.95, 0.78 + min(0.17, idx_reach * 0.14))
        return f"Pointing {geom_sc:.0%}"

    if hand.is_open_palm:
        ext_cnt = sum([hand.thumb_extended, hand.index_extended, hand.middle_extended, hand.ring_extended, hand.pinky_extended])
        geom_sc = 0.88 if ext_cnt >= 5 else (0.83 if ext_cnt == 4 else 0.78)
        sc = max(hand.ml_gesture_scores.get("Open_Palm", 0.0), geom_sc)
        return f"Open_Palm {sc:.0%}"

    if hand.ml_gesture and hand.ml_gesture != "None":
        return f"{hand.ml_gesture} {hand.ml_gesture_score:.0%}"
    return "Cupped_Hand"


def summarize_debug_gestures(result: DetectionResult, pack_id: str | None = None) -> tuple[str, bool]:
    """Summarize active hand/object/arm meme gestures in Open_Palm style for the active pack."""
    pid = normalize_pack_id(pack_id or result.pack_id)
    spec = load_pack(pid)
    return spec.summarize_debug_gestures_fn(result)


def summarize_debug_gesture_ascii(result: DetectionResult, pack_id: str | None = None) -> str:
    """Compact Open_Palm-style gesture badge for OpenCV frame overlay for the active pack."""
    pid = normalize_pack_id(pack_id or result.pack_id)
    spec = load_pack(pid)
    return spec.summarize_debug_gesture_ascii_fn(result)


def _dist2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_at_joint(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> float:
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_val = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_val))


def _dist3d(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _angle_at_joint_3d(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> float:
    v1x, v1y, v1z = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    v2x, v2y, v2z = c[0] - b[0], c[1] - b[1], c[2] - b[2]
    n1 = math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
    n2 = math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_val = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2)))
    return math.degrees(math.acos(cos_val))


def extract_hand_features(
    raw_landmarks: list[tuple[float, float, float]],
    handedness: str = "Unknown",
    ml_gesture: str = "None",
    ml_gesture_score: float = 0.0,
    ml_gesture_scores: dict[str, float] | None = None,
) -> HandFeatures:
    """Combine 3D geometric landmark analysis with MediaPipe ML GestureRecognizer output."""
    pts = [(p[0], p[1]) for p in raw_landmarks]
    wrist = pts[0]
    wrist3 = raw_landmarks[0]
    palm_center = (
        (pts[0][0] + pts[5][0] + pts[9][0] + pts[13][0] + pts[17][0]) / 5.0,
        (pts[0][1] + pts[5][1] + pts[9][1] + pts[13][1] + pts[17][1]) / 5.0,
    )
    palm_center3 = (
        palm_center[0],
        palm_center[1],
        (raw_landmarks[0][2] + raw_landmarks[5][2] + raw_landmarks[9][2] + raw_landmarks[13][2] + raw_landmarks[17][2]) / 5.0,
    )
    palm_size = max(_dist2d(wrist, pts[9]), _dist2d(pts[5], pts[17]), 0.025)
    palm_size3 = max(_dist3d(wrist3, raw_landmarks[9]), _dist3d(raw_landmarks[5], raw_landmarks[17]), palm_size)
    g_scores = dict(ml_gesture_scores or {})
    if ml_gesture and ml_gesture != "None":
        g_scores.setdefault(ml_gesture, ml_gesture_score)

    def finger_extended(mcp: int, pip: int, dip: int, tip: int) -> bool:
        d_tip2 = _dist2d(wrist, pts[tip])
        d_pip2 = _dist2d(wrist, pts[pip])
        ang_pip2 = _angle_at_joint(raw_landmarks[mcp], raw_landmarks[pip], raw_landmarks[dip])
        ang_dip2 = _angle_at_joint(raw_landmarks[pip], raw_landmarks[dip], raw_landmarks[tip])
        ext_2d = (d_tip2 > d_pip2 * 1.14) and (ang_pip2 > 140.0) and (ang_dip2 > 135.0)

        d_tip3 = _dist3d(wrist3, raw_landmarks[tip])
        d_pip3 = _dist3d(wrist3, raw_landmarks[pip])
        ang_pip3 = _angle_at_joint_3d(raw_landmarks[mcp], raw_landmarks[pip], raw_landmarks[dip])
        ang_dip3 = _angle_at_joint_3d(raw_landmarks[pip], raw_landmarks[dip], raw_landmarks[tip])
        ext_3d = (d_tip3 > d_pip3 * 1.12) and (ang_pip3 > 138.0) and (ang_dip3 > 132.0)
        return ext_2d or ext_3d

    index_ext = finger_extended(5, 6, 7, 8)
    middle_ext = finger_extended(9, 10, 11, 12)
    ring_ext = finger_extended(13, 14, 15, 16)
    pinky_ext = finger_extended(17, 18, 19, 20)

    # Extra foreshortening detector for index finger pointing dead-straight at the webcam lens (-z protrusion)
    idx_z_protrude = (
        (raw_landmarks[8][2] < raw_landmarks[5][2] - 0.032)
        and (raw_landmarks[8][2] < raw_landmarks[6][2] - 0.012)
        and (_angle_at_joint_3d(raw_landmarks[5], raw_landmarks[6], raw_landmarks[7]) > 125.0)
    )
    ml_pointing = g_scores.get("Pointing_Up", 0.0) >= 0.55
    if (idx_z_protrude or ml_pointing) and (not middle_ext) and (not ring_ext) and (not pinky_ext):
        index_ext = True

    d_thumb_tip_pinky = _dist2d(pts[4], pts[17])
    d_thumb_ip_pinky = _dist2d(pts[3], pts[17])
    thumb_angle = _angle_at_joint(raw_landmarks[2], raw_landmarks[3], raw_landmarks[4])
    thumb_ext = (d_thumb_tip_pinky > d_thumb_ip_pinky * 1.10) and (thumb_angle > 135.0)

    thumb_dy = pts[2][1] - pts[4][1]
    thumb_dx = abs(pts[4][0] - pts[2][0])
    thumb_up = thumb_ext and (thumb_dy > palm_size * 0.48) and (thumb_dy > thumb_dx * 1.05)

    pinch_ratio = _dist2d(pts[4], pts[8]) / palm_size

    idx_dx = pts[8][0] - pts[5][0]
    idx_dy = pts[5][1] - pts[8][1]
    index_angle_deg = math.degrees(math.atan2(abs(idx_dx), max(idx_dy, 1e-6))) if idx_dy > -0.02 else 135.0
    index_pointing_up = index_ext and (idx_dy > palm_size * 0.50)

    non_thumb_ext = sum([index_ext, middle_ext, ring_ext, pinky_ext])

    ml_open = g_scores.get("Open_Palm", 0.0) >= 0.55
    ml_fist = g_scores.get("Closed_Fist", 0.0) >= 0.62
    ml_victory = g_scores.get("Victory", 0.0) >= 0.60
    ml_thumbs = g_scores.get("Thumb_Up", 0.0) >= 0.60

    geom_open = non_thumb_ext >= 3 and index_ext and middle_ext and ring_ext
    is_open_palm = ml_open or geom_open

    idx_pip_ang3 = _angle_at_joint_3d(raw_landmarks[5], raw_landmarks[6], raw_landmarks[7])
    idx_curled_3d = (idx_pip_ang3 < 130.0) and (not idx_z_protrude) and (not ml_pointing)
    tips_near_palm3 = all(_dist3d(raw_landmarks[t], palm_center3) < palm_size3 * 0.96 for t in (8, 12, 16, 20))
    geom_fist = (non_thumb_ext == 0) and tips_near_palm3 and idx_curled_3d and (not thumb_up)
    is_closed_fist = (ml_fist and non_thumb_ext == 0 and idx_curled_3d and not thumb_up) or geom_fist

    v_spread = _dist2d(pts[8], pts[12]) / palm_size
    geom_peace = index_ext and middle_ext and (not ring_ext) and (not pinky_ext) and (v_spread > 0.25)
    is_peace_sign = (ml_victory and not ring_ext and not pinky_ext) or geom_peace

    geom_thumbs = thumb_up and (not index_ext) and (not middle_ext) and (not ring_ext) and (not pinky_ext)
    is_thumbs_up = (ml_thumbs and not index_ext and not middle_ext) or geom_thumbs

    is_ok_pinch = (pinch_ratio < 0.34) and (sum([middle_ext, ring_ext, pinky_ext]) >= 2) and (not ml_fist)

    is_index_only = index_ext and (not middle_ext) and (not ring_ext) and (not pinky_ext)

    # Strict middle-finger-only check (upward/clear middle finger, other 3 fingers curled)
    mid_dy = pts[9][1] - pts[12][1]
    is_middle_only = (
        middle_ext
        and (not index_ext)
        and (not ring_ext)
        and (not pinky_ext)
        and (not is_peace_sign)
        and (not is_closed_fist)
        and (mid_dy > palm_size * 0.35)
    )

    return HandFeatures(
        landmarks=raw_landmarks,
        handedness=handedness,
        wrist=wrist,
        palm_center=palm_center,
        palm_size=palm_size,
        thumb_tip=pts[4],
        index_tip=pts[8],
        index_mcp=pts[5],
        middle_tip=pts[12],
        thumb_up=thumb_up,
        thumb_extended=thumb_ext,
        index_extended=index_ext,
        middle_extended=middle_ext,
        ring_extended=ring_ext,
        pinky_extended=pinky_ext,
        pinch_ratio=pinch_ratio,
        index_angle_deg=index_angle_deg,
        index_pointing_up=index_pointing_up,
        is_open_palm=is_open_palm,
        is_closed_fist=is_closed_fist,
        is_peace_sign=is_peace_sign,
        is_thumbs_up=is_thumbs_up,
        is_ok_pinch=is_ok_pinch,
        is_index_only=is_index_only,
        is_middle_only=is_middle_only,
        ml_gesture=ml_gesture,
        ml_gesture_score=ml_gesture_score,
        ml_gesture_scores=g_scores,
    )


def _rotation_matrix_to_euler_deg(mat4: np.ndarray) -> tuple[float, float, float]:
    r = mat4[:3, :3]
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
        yaw = math.degrees(math.atan2(-r[2, 0], sy))
        roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-r[1, 2], r[1, 1]))
        yaw = math.degrees(math.atan2(-r[2, 0], sy))
        roll = 0.0
    return yaw, pitch, roll


def extract_face_features(
    raw_landmarks: list[tuple[float, float, float]],
    blendshapes: dict[str, float],
    transform_matrix: np.ndarray | None = None,
) -> FaceFeatures:
    xs = [p[0] for p in raw_landmarks]
    ys = [p[1] for p in raw_landmarks]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    width = max(max_x - min_x, 0.04)
    height = max(max_y - min_y, 0.04)

    def pt(idx: int) -> tuple[float, float]:
        p = raw_landmarks[idx]
        return (p[0], p[1])

    mouth_center = (
        (raw_landmarks[LM_MOUTH_TOP][0] + raw_landmarks[LM_MOUTH_BOTTOM][0]) * 0.5,
        (raw_landmarks[LM_MOUTH_TOP][1] + raw_landmarks[LM_MOUTH_BOTTOM][1]) * 0.5,
    )

    if transform_matrix is not None:
        yaw, pitch, roll = _rotation_matrix_to_euler_deg(transform_matrix)
    else:
        nose_x = raw_landmarks[LM_NOSE_TIP][0]
        left_x = raw_landmarks[LM_LEFT_CHEEK][0]
        right_x = raw_landmarks[LM_RIGHT_CHEEK][0]
        mid_x = (left_x + right_x) * 0.5
        yaw = ((nose_x - mid_x) / max(width * 0.5, 1e-4)) * 45.0
        pitch, roll = 0.0, 0.0

    iris_gaze_x = 0.0
    if len(raw_landmarks) > LM_RIGHT_IRIS:
        def _eye_ratio(outer_i: int, inner_i: int, iris_i: int) -> float | None:
            x_a = raw_landmarks[outer_i][0]
            x_b = raw_landmarks[inner_i][0]
            span = abs(x_b - x_a)
            if span < 0.008:
                return None
            mid = (x_a + x_b) * 0.5
            return float(np.clip((raw_landmarks[iris_i][0] - mid) / (span * 0.5), -1.0, 1.0))

        r_l = _eye_ratio(LM_LEFT_EYE_OUTER, LM_LEFT_EYE_INNER, LM_LEFT_IRIS)
        r_r = _eye_ratio(LM_RIGHT_EYE_OUTER, LM_RIGHT_EYE_INNER, LM_RIGHT_IRIS)
        valid_r = [v for v in (r_l, r_r) if v is not None]
        if valid_r:
            iris_gaze_x = float(np.mean(valid_r))

    return FaceFeatures(
        landmarks=raw_landmarks,
        blendshapes=blendshapes,
        center=((min_x + max_x) * 0.5, (min_y + max_y) * 0.5),
        width=width,
        height=height,
        nose=pt(LM_NOSE_TIP),
        mouth_center=mouth_center,
        mouth_left=pt(LM_MOUTH_LEFT),
        mouth_right=pt(LM_MOUTH_RIGHT),
        chin=pt(LM_CHIN),
        left_temple=pt(LM_LEFT_TEMPLE),
        right_temple=pt(LM_RIGHT_TEMPLE),
        left_eye_outer=pt(LM_LEFT_EYE_OUTER),
        right_eye_outer=pt(LM_RIGHT_EYE_OUTER),
        forehead=pt(LM_FOREHEAD),
        yaw_deg=yaw,
        pitch_deg=pitch,
        roll_deg=roll,
        iris_gaze_x=iris_gaze_x,
    )


def _hand_near_box(hand: HandFeatures, box: CupBox, margin: float = 0.11) -> bool:
    """Strict proximity check: hand must actually be holding / gripping the object."""
    x1, y1 = box.x1 - margin, box.y1 - margin
    x2, y2 = box.x2 + margin, box.y2 + margin
    for pt in (hand.palm_center, hand.wrist, hand.index_tip, hand.thumb_tip, hand.middle_tip):
        if x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2:
            return True
    return False


def _pose_wrist_near_box(pose: PoseFeatures | None, box: CupBox, margin: float = 0.12) -> bool:
    if pose is None or len(pose.landmarks) <= POSE_RIGHT_WRIST:
        return False
    x1, y1 = box.x1 - margin, box.y1 - margin
    x2, y2 = box.x2 + margin, box.y2 + margin
    for idx in (POSE_LEFT_WRIST, POSE_RIGHT_WRIST):
        lx, ly, vis = pose.landmarks[idx]
        if vis > 0.45 and x1 <= lx <= x2 and y1 <= ly <= y2:
            return True
    return False


def is_cup_held(boxes: list[CupBox], hands: list[HandFeatures], pose: PoseFeatures | None) -> bool:
    """Return True ONLY when a detected object (cup or phone) is actively held by a hand or wrist."""
    any_held = False
    for box in boxes:
        held = any(_hand_near_box(h, box) for h in hands) or _pose_wrist_near_box(pose, box)
        box.is_held = held
        if held:
            any_held = True
    return any_held


def classify_meme(
    signals: FrameSignals,
    baseline: PersonalBaseline | None = None,
    face_expressions_enabled: bool = True,
    pack_id: str = DEFAULT_PACK_ID,
) -> tuple[str | None, float, str, list[tuple[str, float, str]]]:
    """Dispatch frame classification to the requested Meme Pack ('classic' or 'thinking_monkey')."""
    spec = load_pack(pack_id)
    return spec.classify_fn(signals, baseline=baseline, face_expressions_enabled=face_expressions_enabled)


class SpeechMotionTracker:
    """Detects active talking via rolling jaw/mouth motion variance to block face-expression false triggers."""

    def __init__(self, window_sec: float = 0.42):
        self.window_sec = window_sec
        self.samples: deque[tuple[float, float]] = deque(maxlen=30)

    def update(self, now: float, face: FaceFeatures | None) -> tuple[bool, float]:
        while self.samples and (now - self.samples[0][0]) > self.window_sec:
            self.samples.popleft()
        if face is None:
            return False, 0.0

        jaw = face.blendshapes.get("jawOpen", 0.0)
        self.samples.append((now, jaw))
        if len(self.samples) < 5:
            return False, 0.0

        vals = [s[1] for s in self.samples]
        std = float(np.std(vals))
        span = max(vals) - min(vals)

        reversals = 0
        last_dir = 0
        for i in range(1, len(vals)):
            d = vals[i] - vals[i - 1]
            if abs(d) < 0.015:
                continue
            cur_dir = 1 if d > 0 else -1
            if last_dir != 0 and cur_dir != last_dir:
                reversals += 1
            last_dir = cur_dir

        is_talking = (std >= 0.045 and span >= 0.11) or (reversals >= 2 and span >= 0.09)
        return is_talking, std


class SixSevenMotionTracker:
    """Detects alternating up-and-down hand motion ('6-7' weighing-scales gesture)."""

    def __init__(self, window_sec: float = 1.15, latch_sec: float = 0.58):
        self.window_sec = window_sec
        self.latch_sec = latch_sec
        self.samples: deque[tuple[float, float, float]] = deque(maxlen=48)
        self._last_hit_ts: float = -999.0
        self._last_score: float = 0.0
        self._last_valid_ts: float = -999.0

    @staticmethod
    def _hand_incompatible(h: HandFeatures) -> bool:
        return h.is_closed_fist or h.is_peace_sign or h.is_thumbs_up or h.is_index_only

    def _reset_latch(self):
        self._last_hit_ts = -999.0
        self._last_score = 0.0

    def update(
        self,
        now: float,
        hands: list[HandFeatures],
        pose: PoseFeatures | None = None,
        face: FaceFeatures | None = None,
    ) -> float:
        while self.samples and (now - self.samples[0][0]) > self.window_sec:
            self.samples.popleft()

        if any(self._hand_incompatible(h) for h in hands):
            self.samples.clear()
            self._reset_latch()
            return 0.0

        min_y_allowed = (face.forehead[1] - face.height * 0.12) if face is not None else 0.12

        coords: tuple[float, float, float, float] | None = None
        if len(hands) >= 2:
            h_sorted = sorted(hands[:2], key=lambda h: h.wrist[0])
            h_l, h_r = h_sorted[0], h_sorted[1]
            coords = (h_l.wrist[0], h_l.wrist[1], h_r.wrist[0], h_r.wrist[1])
        elif pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
            lw = pose.landmarks[POSE_LEFT_WRIST]
            rw = pose.landmarks[POSE_RIGHT_WRIST]
            if (
                lw[2] >= 0.45
                and rw[2] >= 0.45
                and 0.02 <= lw[0] <= 0.98
                and 0.02 <= rw[0] <= 0.98
                and lw[1] <= 0.95
                and rw[1] <= 0.95
            ):
                if lw[0] <= rw[0]:
                    coords = (lw[0], lw[1], rw[0], rw[1])
                else:
                    coords = (rw[0], rw[1], lw[0], lw[1])

        if coords is None:
            if (now - self._last_hit_ts) <= 0.25 and (now - self._last_valid_ts) <= 0.18:
                return max(0.66, self._last_score * 0.92)
            self._reset_latch()
            return 0.0

        x_l, y_l, x_r, y_r = coords
        sep_x = x_r - x_l
        if sep_x < 0.13 or min(y_l, y_r) < min_y_allowed or max(y_l, y_r) > 0.96:
            self.samples.clear()
            self._reset_latch()
            return 0.0

        self._last_valid_ts = now
        self.samples.append((now, y_l, y_r))

        if len(self.samples) < 5 or (self.samples[-1][0] - self.samples[0][0]) < 0.14:
            if (now - self._last_hit_ts) <= self.latch_sec:
                return max(0.68, self._last_score * 0.94)
            return 0.0

        ys_l = [s[1] for s in self.samples]
        ys_r = [s[2] for s in self.samples]
        diffs = [s[1] - s[2] for s in self.samples]
        sums = [s[1] + s[2] for s in self.samples]

        amp_l = max(ys_l) - min(ys_l)
        amp_r = max(ys_r) - min(ys_r)
        amp_diff = max(diffs) - min(diffs)
        amp_sum = max(sums) - min(sums)

        both_moving = min(amp_l, amp_r) >= 0.030
        anti_phase = (amp_diff >= max(amp_l, amp_r) * 1.12) and (amp_diff >= amp_sum * 0.72)

        reversals = 0
        last_dir = 0
        for i in range(1, len(diffs)):
            step = diffs[i] - diffs[i - 1]
            if abs(step) < 0.008:
                continue
            cur_dir = 1 if step > 0 else -1
            if last_dir != 0 and cur_dir != last_dir:
                reversals += 1
            last_dir = cur_dir

        if both_moving and anti_phase and (
            (reversals >= 1 and amp_diff >= 0.10) or (reversals >= 2 and amp_diff >= 0.072)
        ):
            score = min(1.0, 0.72 + amp_diff * 1.8 + min(reversals, 4) * 0.06)
            self._last_hit_ts = now
            self._last_score = score
            return score

        if (now - self._last_hit_ts) <= self.latch_sec and amp_diff >= 0.045:
            return max(0.68, self._last_score * 0.94)

        if both_moving and anti_phase and amp_diff >= 0.055:
            return min(0.55, 0.35 + amp_diff * 1.8)

        return 0.0


_FAST_DYNAMIC_MEMES = frozenset({"six_seven_kid"})


class MemeSmoother:
    """Rolling majority-vote + temporal hysteresis filter to eliminate false flashes."""

    def __init__(
        self,
        enter_sec: float = 0.28,
        exit_grace_sec: float = 0.36,
        vote_window: int = 7,
        min_votes: int = 5,
    ):
        self.enter_sec = enter_sec
        self.exit_grace_sec = exit_grace_sec
        self.vote_window = vote_window
        self.min_votes = min_votes
        self.votes: deque[str | None] = deque(maxlen=vote_window)

        self.active_id: str | None = None
        self.active_conf: float = 0.0
        self.active_reason: str = "Đang chờ tạo dáng..."
        self.active_source: str = "auto"
        self.last_active_seen: float = 0.0
        self.pending_id: str | None = None
        self.pending_since: float = 0.0

    def update(
        self,
        now: float,
        raw_id: str | None,
        conf: float,
        reason: str,
        source: str = "auto",
    ) -> tuple[str | None, float, str, float, str]:
        self.votes.append(raw_id)

        non_none = [v for v in self.votes if v is not None]
        voted_id: str | None = None
        voted_count = 0
        if non_none:
            voted_id, voted_count = Counter(non_none).most_common(1)[0]

        active_grace = (
            max(self.exit_grace_sec, 0.62)
            if self.active_id in _FAST_DYNAMIC_MEMES
            else self.exit_grace_sec
        )

        if raw_id is None:
            if voted_id != self.active_id:
                self.pending_id = None
            if self.active_id is not None and (now - self.last_active_seen) > active_grace:
                self.active_id = None
                self.active_conf = 0.0
                self.active_reason = "Đang chờ tạo dáng..."
                self.active_source = "auto"
            return self.active_id, self.active_conf, self.active_reason, 0.0, self.active_source

        if raw_id == self.active_id:
            self.last_active_seen = now
            self.active_conf = conf
            self.active_reason = reason
            self.active_source = source
            self.pending_id = None
            return self.active_id, self.active_conf, self.active_reason, 1.0, self.active_source

        if raw_id != self.pending_id:
            self.pending_id = raw_id
            self.pending_since = now

        elapsed = now - self.pending_since
        if raw_id in _FAST_DYNAMIC_MEMES:
            needed = 0.03
            req_votes = 2
        else:
            needed = self.enter_sec if conf >= 0.85 else self.enter_sec * 1.2
            req_votes = self.min_votes

        cand_votes = sum(1 for v in self.votes if v == raw_id)
        time_prog = min(1.0, elapsed / max(needed, 1e-3))
        vote_prog = min(1.0, cand_votes / max(req_votes, 1))
        progress = min(time_prog, vote_prog)

        if raw_id in _FAST_DYNAMIC_MEMES:
            votes_ok = cand_votes >= req_votes
        else:
            votes_ok = (voted_id == raw_id) and (
                voted_count >= req_votes or (len(self.votes) < req_votes and voted_count == len(self.votes))
            )
        if elapsed >= needed and votes_ok:
            self.active_id = raw_id
            self.active_conf = conf
            self.active_reason = reason
            self.active_source = source
            self.last_active_seen = now
            self.pending_id = None
            return self.active_id, self.active_conf, self.active_reason, 1.0, self.active_source

        return self.active_id, self.active_conf, self.active_reason, progress, self.active_source


class MemeDetector:
    """V3 Multi-Pack Hybrid Real-Time Pipeline with live hot-switch between Meme Packs."""

    def __init__(
        self,
        models_dir: Path | str | None = None,
        profile_path: Path | str | None = None,
        pack_id: str = DEFAULT_PACK_ID,
        base_dir: Path | str | None = None,
        cup_detect_every: int = 4,
        cup_persist_sec: float = 0.50,
        face_expr_every: int = 2,
        video_mode: bool = True,
        detection_mode: str = "hybrid",  # "hybrid", "personal", "auto"
        face_expressions_enabled: bool = True,
    ):
        self.base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
        self.models_dir = Path(models_dir) if models_dir is not None else self.base_dir / "models"
        self._explicit_profile_path = Path(profile_path) if profile_path is not None else None
        self.pack_id = normalize_pack_id(pack_id)
        self.pack: PackSpec = load_pack(self.pack_id, base_dir=self.base_dir)

        self.cup_detect_every = max(1, cup_detect_every)
        self.cup_persist_sec = cup_persist_sec
        self.face_expr_every = max(1, face_expr_every)
        self.video_mode = video_mode
        self.detection_mode = detection_mode
        self.face_expressions_enabled = face_expressions_enabled

        cpu_delegate = mp_python.BaseOptions.Delegate.CPU
        run_mode = vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE

        self.face_landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(self.models_dir / "face_landmarker.task"),
                    delegate=cpu_delegate,
                ),
                running_mode=run_mode,
                num_faces=1,
                min_face_detection_confidence=0.50,
                min_face_presence_confidence=0.50,
                min_tracking_confidence=0.50,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )

        self.gesture_recognizer = vision.GestureRecognizer.create_from_options(
            vision.GestureRecognizerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(self.models_dir / "gesture_recognizer.task"),
                    delegate=cpu_delegate,
                ),
                running_mode=run_mode,
                num_hands=2,
                min_hand_detection_confidence=0.58,
                min_hand_presence_confidence=0.55,
                min_tracking_confidence=0.50,
            )
        )

        pose_path = self.models_dir / "pose_landmarker_full.task"
        if not pose_path.exists():
            pose_path = self.models_dir / "pose_landmarker_lite.task"
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(pose_path),
                    delegate=cpu_delegate,
                ),
                running_mode=run_mode,
                num_poses=1,
                min_pose_detection_confidence=0.50,
                min_pose_presence_confidence=0.50,
                min_tracking_confidence=0.50,
            )
        )

        # Upgraded: YOLO11n ONNX detects COCO cup, wine glass, and cell phone in 1 pass
        self.cup_detector = YoloCupDetector(
            model_path=self.models_dir / "yolo11n.onnx",
            score_threshold=0.44,
            phone_threshold=0.40,
            num_threads=2,
        )

        self.face_expr_analyzer = DualFaceExpressionAnalyzer(models_dir=self.models_dir, num_threads=2)

        prof_path = self._explicit_profile_path or resolve_profile_path(self.pack_id, self.base_dir)
        self.personal = PersonalMemeClassifier(profile_path=prof_path, face_meme_ids=self.pack.face_meme_ids)

        self._pool = ThreadPoolExecutor(max_workers=3)
        self._bg_pool = ThreadPoolExecutor(max_workers=2)
        self._bg_cup_fut = None
        self._bg_fx_fut = None
        self.motion_tracker = SixSevenMotionTracker()
        self.speech_tracker = SpeechMotionTracker()
        self.smoother = MemeSmoother(enter_sec=0.28, exit_grace_sec=0.36, vote_window=7, min_votes=5)

        self._frame_idx = 0
        self._last_ts_ms = 0
        self._last_cups: list[CupBox] = []
        self._last_cup_time = 0.0
        self._cup_streak = 0
        self._last_phones: list[CupBox] = []
        self._last_phone_time = 0.0
        self._phone_streak = 0
        self._last_face_expr: FaceExpressionSignals | None = None
        self._eyes_closed_since: float | None = None
        self._fps_times: deque[float] = deque(maxlen=25)

    def set_pack(self, pack_id: str) -> PackSpec:
        """Hot-switch active Meme Pack without reloading any AI weights or restarting camera."""
        pid = normalize_pack_id(pack_id)
        self.pack_id = pid
        self.pack = load_pack(pid, base_dir=self.base_dir)
        prof_path = self._explicit_profile_path or resolve_profile_path(pid, self.base_dir)
        self.personal = PersonalMemeClassifier(profile_path=prof_path, face_meme_ids=self.pack.face_meme_ids)
        self.reset_temporal_state()
        return self.pack

    def reset_temporal_state(self):
        self.motion_tracker = SixSevenMotionTracker()
        self.speech_tracker = SpeechMotionTracker()
        self.smoother = MemeSmoother(enter_sec=0.28, exit_grace_sec=0.36, vote_window=7, min_votes=5)
        self._last_cups = []
        self._last_cup_time = 0.0
        self._cup_streak = 0
        self._last_phones = []
        self._last_phone_time = 0.0
        self._phone_streak = 0
        self._last_face_expr = None
        self._eyes_closed_since = None
        self._bg_cup_fut = None
        self._bg_fx_fut = None

    def extract_signals(
        self,
        bgr_frame: np.ndarray,
        now: float | None = None,
        force_cup_check: bool = False,
        force_face_expr_check: bool = False,
    ) -> FrameSignals:
        if now is None:
            now = time.monotonic()
        self._frame_idx += 1

        h_img, w_img = bgr_frame.shape[:2]
        mp_target_w = 480 if self.video_mode else 640
        if w_img > mp_target_w:
            scale = mp_target_w / float(w_img)
            mp_bgr = cv2.resize(bgr_frame, (mp_target_w, max(1, int(h_img * scale))), interpolation=cv2.INTER_AREA)
        else:
            mp_bgr = bgr_frame
        rgb = cv2.cvtColor(mp_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        run_cup = force_cup_check or (self.cup_detect_every <= 1) or (self._frame_idx % self.cup_detect_every == 1)

        if self.video_mode:
            ts_ms = max(self._last_ts_ms + 1, int(now * 1000.0))
            self._last_ts_ms = ts_ms
            fut_face = self._pool.submit(self.face_landmarker.detect_for_video, mp_img, ts_ms)
            fut_hand = self._pool.submit(self.gesture_recognizer.recognize_for_video, mp_img, ts_ms)
            fut_pose = self._pool.submit(self.pose_landmarker.detect_for_video, mp_img, ts_ms)
        else:
            fut_face = self._pool.submit(self.face_landmarker.detect, mp_img)
            fut_hand = self._pool.submit(self.gesture_recognizer.recognize, mp_img)
            fut_pose = self._pool.submit(self.pose_landmarker.detect, mp_img)

        def _update_obj_cache(detected_cups: list[CupBox], detected_phones: list[CupBox], force: bool = False):
            if detected_cups:
                self._cup_streak += 1
                if force or self._cup_streak >= 2:
                    self._last_cups = detected_cups
                    self._last_cup_time = now
            else:
                self._cup_streak = 0
                if (now - self._last_cup_time) > self.cup_persist_sec:
                    self._last_cups = []

            if detected_phones:
                self._phone_streak += 1
                if force or self._phone_streak >= 2:
                    self._last_phones = detected_phones
                    self._last_phone_time = now
            else:
                self._phone_streak = 0
                if (now - self._last_phone_time) > self.cup_persist_sec:
                    self._last_phones = []

        sync_cup_fut = None
        if force_cup_check or not self.video_mode:
            if run_cup:
                cup_bgr = (
                    cv2.resize(bgr_frame, (640, max(1, int(h_img * 640.0 / w_img))), interpolation=cv2.INTER_AREA)
                    if w_img > 640
                    else bgr_frame
                )
                sync_cup_fut = self._bg_pool.submit(self.cup_detector.detect_objects, cup_bgr)
        else:
            if self._bg_cup_fut is not None and self._bg_cup_fut.done():
                try:
                    det_cups, det_phones = self._bg_cup_fut.result()
                except Exception:
                    det_cups, det_phones = [], []
                self._bg_cup_fut = None
                _update_obj_cache(det_cups, det_phones, force=False)
            if run_cup and self._bg_cup_fut is None:
                cup_bgr = (
                    cv2.resize(bgr_frame, (640, max(1, int(h_img * 640.0 / w_img))), interpolation=cv2.INTER_AREA)
                    if w_img > 640
                    else bgr_frame.copy()
                )
                self._bg_cup_fut = self._bg_pool.submit(self.cup_detector.detect_objects, cup_bgr)

        # 1. Face + 52 Blendshapes
        face_feat: FaceFeatures | None = None
        face_res = fut_face.result()
        if face_res.face_landmarks:
            raw_lms = [(lm.x, lm.y, lm.z) for lm in face_res.face_landmarks[0]]
            bs: dict[str, float] = {}
            if face_res.face_blendshapes:
                bs = {cat.category_name: float(cat.score) for cat in face_res.face_blendshapes[0]}
            mat = (
                np.asarray(face_res.facial_transformation_matrixes[0], dtype=np.float64)
                if face_res.facial_transformation_matrixes
                else None
            )
            face_feat = extract_face_features(raw_lms, bs, mat)

            if bs.get("eyeBlinkLeft", 0.0) >= 0.64 and bs.get("eyeBlinkRight", 0.0) >= 0.64:
                if self._eyes_closed_since is None:
                    self._eyes_closed_since = now
            else:
                self._eyes_closed_since = None
        else:
            self._eyes_closed_since = None

        eyes_closed_dur = (now - self._eyes_closed_since) if self._eyes_closed_since is not None else 0.0

        # 2. Hands + ML GestureRecognizer
        hands_feat: list[HandFeatures] = []
        hand_res = fut_hand.result()
        if hand_res.hand_landmarks:
            for i, h_lms in enumerate(hand_res.hand_landmarks):
                raw_h = [(lm.x, lm.y, lm.z) for lm in h_lms]
                label = "Unknown"
                if hand_res.handedness and i < len(hand_res.handedness) and hand_res.handedness[i]:
                    label = hand_res.handedness[i][0].category_name
                g_name = "None"
                g_score = 0.0
                g_scores: dict[str, float] = {}
                if hand_res.gestures and i < len(hand_res.gestures) and hand_res.gestures[i]:
                    top_g = hand_res.gestures[i][0]
                    g_name = top_g.category_name or "None"
                    g_score = float(top_g.score)
                    for g in hand_res.gestures[i]:
                        if g.category_name:
                            g_scores[g.category_name] = float(g.score)
                hands_feat.append(extract_hand_features(raw_h, label, g_name, g_score, g_scores))

        # 3. Pose Full
        pose_feat: PoseFeatures | None = None
        pose_res = fut_pose.result()
        if pose_res.pose_landmarks:
            world_lms: list[tuple[float, float, float, float]] = []
            if getattr(pose_res, "pose_world_landmarks", None):
                world_lms = [
                    (lm.x, lm.y, lm.z, float(lm.visibility)) for lm in pose_res.pose_world_landmarks[0]
                ]
            pose_feat = PoseFeatures(
                landmarks=[(lm.x, lm.y, float(lm.visibility)) for lm in pose_res.pose_landmarks[0]],
                world_landmarks=world_lms,
            )

        # 4. YOLO11n Cup & Cell Phone detection
        if sync_cup_fut is not None:
            det_cups, det_phones = sync_cup_fut.result()
            _update_obj_cache(det_cups, det_phones, force=force_cup_check)

        active_cups = self._last_cups if (now - self._last_cup_time) <= self.cup_persist_sec else []
        active_phones = self._last_phones if (now - self._last_phone_time) <= self.cup_persist_sec else []
        held_cup = is_cup_held(active_cups, hands_feat, pose_feat)
        held_phone = is_cup_held(active_phones, hands_feat, pose_feat)

        # 5. Dynamic 6-7 motion tracker + Speech/Jaw-Motion rejection gate
        six_seven_score = self.motion_tracker.update(now, hands_feat, pose=pose_feat, face=face_feat)
        is_talking, jaw_std = self.speech_tracker.update(now, face_feat)

        # 6. Option 1 (EmotiEffLib) + Option 2 (LibreFace FACS AU)
        if face_feat is None or not self.face_expressions_enabled:
            self._last_face_expr = None
        elif force_face_expr_check or not self.video_mode:
            self._last_face_expr = self.face_expr_analyzer.analyze(bgr_frame, face_feat.landmarks)
        else:
            if self._bg_fx_fut is not None and self._bg_fx_fut.done():
                try:
                    self._last_face_expr = self._bg_fx_fut.result()
                except Exception:
                    pass
                self._bg_fx_fut = None
            want_fx = (
                self._last_face_expr is None
                or self.face_expr_every <= 1
                or (self._frame_idx % self.face_expr_every == 1)
            )
            if want_fx and self._bg_fx_fut is None:
                self._bg_fx_fut = self._bg_pool.submit(
                    self.face_expr_analyzer.analyze,
                    mp_bgr.copy(),
                    face_feat.landmarks,
                )

        return FrameSignals(
            face=face_feat,
            hands=hands_feat,
            pose=pose_feat,
            cups=active_cups,
            cup_is_held=held_cup,
            phones=active_phones,
            phone_is_held=held_phone,
            six_seven_score=six_seven_score,
            eyes_closed_duration=eyes_closed_dur,
            face_expr=self._last_face_expr,
            is_talking=is_talking,
            jaw_motion_std=jaw_std,
            aspect_ratio=float(w_img) / max(float(h_img), 1.0),
        )

    def process_frame(self, bgr_frame: np.ndarray, now: float | None = None) -> DetectionResult:
        if now is None:
            now = time.monotonic()

        self._fps_times.append(now)
        fps = 0.0
        if len(self._fps_times) >= 2:
            dt = self._fps_times[-1] - self._fps_times[0]
            if dt > 1e-3:
                fps = (len(self._fps_times) - 1) / dt

        signals = self.extract_signals(bgr_frame, now=now)

        raw_id: str | None = None
        raw_conf = 0.0
        raw_reason = "Đang chờ tạo dáng..."
        candidates: list[tuple[str, float, str]] = []
        src = "auto"

        if self.detection_mode in ("hybrid", "personal") and self.personal.trained_meme_ids():
            p_id, p_conf, p_reason = self.personal.predict(
                signals,
                face_expressions_enabled=self.face_expressions_enabled,
            )
            if p_id is not None:
                raw_id, raw_conf, raw_reason = p_id, p_conf, p_reason
                candidates = [(p_id, p_conf, p_reason)]
                src = "personal"

        if raw_id is None and self.detection_mode in ("hybrid", "auto"):
            auto_id, auto_conf, auto_reason, auto_cands = self.pack.classify_fn(
                signals,
                baseline=self.personal.baseline,
                face_expressions_enabled=self.face_expressions_enabled,
            )
            if (
                self.detection_mode == "hybrid"
                and auto_id is not None
                and auto_id in self.personal.trained_meme_ids()
                and self.personal.sample_count(NEUTRAL_CLASS) >= 8
            ):
                auto_id, auto_conf, auto_reason = None, 0.0, "Đang chờ tạo dáng..."
            raw_id, raw_conf, raw_reason, candidates = auto_id, auto_conf, auto_reason, auto_cands
            src = "auto"

        active_id, active_conf, active_reason, progress, active_src = self.smoother.update(
            now, raw_id, raw_conf, raw_reason, src
        )

        return DetectionResult(
            active_meme_id=active_id,
            raw_meme_id=raw_id,
            confidence=active_conf if active_id else raw_conf,
            reason=active_reason if active_id else raw_reason,
            signals=signals,
            candidates=candidates,
            fps=fps,
            hold_progress=progress,
            source=active_src if active_id else src,
            pack_id=self.pack_id,
        )

    def close(self):
        self._pool.shutdown(wait=True)
        self._bg_pool.shutdown(wait=True)
        self.face_landmarker.close()
        self.gesture_recognizer.close()
        self.pose_landmarker.close()
        self.cup_detector.close()

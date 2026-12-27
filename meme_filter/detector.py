"""V3 Multi-Pack Hybrid Computer Vision Engine:
MediaPipe FaceLandmarker (478 pts + 52 Blendshapes + Iris Gaze)
+ HandLandmarker (21 3D landmarks) + HaGRIDv2 34-class ONNX Landmark Classifier (< 0.3 ms/hand CPU)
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

from meme_filter.i18n import tr
from meme_filter.onnx_utils import InferenceBackend
from meme_filter.face_expression import DualFaceExpressionAnalyzer, FaceExpressionSignals
from meme_filter.hand_gesture_ml import (
    HAGRID_FIST_CLASSES,
    HAGRID_HAND_HEART_CLASSES,
    HAGRID_MIDDLE_CLASSES,
    HAGRID_OK_CLASSES,
    HAGRID_OPEN_PALM_CLASSES,
    HAGRID_POINT_CLASSES,
    HAGRID_POINT_UP_CLASSES,
    HAGRID_THUMBS_DOWN_CLASSES,
    HAGRID_THUMBS_UP_CLASSES,
    HAGRID_VICTORY_CLASSES,
    HaGridHandGestureClassifier,
    format_hagrid_label,
    hagrid_group_score,
)
from meme_filter.pack_engine import DEFAULT_PACK_ID, PackSpec, load_pack, normalize_pack_id, resolve_profile_path
from meme_filter.personal_model import (
    NEUTRAL_CLASS,
    PersonalBaseline,
    PersonalMemeClassifier,
)
from meme_filter.yolo_cup import YoloCupBox, YoloCupDetector

# Backward-compatible aliases
CupBox = YoloCupBox
CLASSIC_HAND_GESTURE_LABELS: dict[str, str] = load_pack(DEFAULT_PACK_ID).hand_gesture_labels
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
LM_INNER_LIP_LEFT = 78
LM_INNER_LIP_RIGHT = 308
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
    """Geometric 3D landmark features + HaGRIDv2 34-class ONNX softmax classification for one hand."""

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
    thumb_down: bool = False
    is_thumbs_down: bool = False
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
    objects: dict[str, list[CupBox]] = field(default_factory=dict)
    objects_held: dict[str, bool] = field(default_factory=dict)
    six_seven_score: float = 0.0
    eyes_closed_duration: float = 0.0
    face_expr: FaceExpressionSignals | None = None
    is_talking: bool = False
    jaw_motion_std: float = 0.0
    aspect_ratio: float = 1.0
    extra_faces: list[FaceFeatures] = field(default_factory=list)
    extra_hands: list[HandFeatures] = field(default_factory=list)
    extra_poses: list[PoseFeatures] = field(default_factory=list)
    people_count: int = 0
    jaw_held_open: bool = False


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
    secondary_meme_id: str | None = None
    secondary_raw_meme_id: str | None = None
    secondary_confidence: float = 0.0
    secondary_reason: str = ""
    secondary_hold_progress: float = 0.0
    secondary_source: str = "auto"
    people_count: int = 0


def describe_hand_gesture(hand: HandFeatures) -> str:
    """Return the native HaGRIDv2 ONNX class name & real softmax % for one detected hand."""
    return format_hagrid_label(hand.ml_gesture, hand.ml_gesture_score)


def summarize_debug_gestures(
    result: DetectionResult,
    pack_id: str | None = None,
    base_dir: Path | str | None = None,
) -> tuple[str, bool]:
    """Summarize active hand/object/arm meme gestures in native HaGRIDv2 snake_case for the active pack."""
    pid = normalize_pack_id(pack_id or result.pack_id, base_dir=base_dir)
    spec = load_pack(pid, base_dir=base_dir)
    return spec.summarize_debug_gestures_fn(result)


def summarize_debug_gesture_ascii(
    result: DetectionResult,
    pack_id: str | None = None,
    base_dir: Path | str | None = None,
) -> str:
    """Compact native HaGRIDv2-style gesture badge for OpenCV frame overlay for the active pack."""
    pid = normalize_pack_id(pack_id or result.pack_id, base_dir=base_dir)
    spec = load_pack(pid, base_dir=base_dir)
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


class _HandScores:
    """HaGRID probabilities grouped by gesture for a single hand."""

    def __init__(self, g_scores: dict[str, float]):
        self.raw = g_scores
        self.open = hagrid_group_score(g_scores, HAGRID_OPEN_PALM_CLASSES)
        self.fist = hagrid_group_score(g_scores, HAGRID_FIST_CLASSES)
        self.heart = hagrid_group_score(g_scores, HAGRID_HAND_HEART_CLASSES)
        self.heart_only = float(g_scores.get("hand_heart", 0.0))
        self.victory = hagrid_group_score(g_scores, HAGRID_VICTORY_CLASSES)
        self.thumbs = hagrid_group_score(g_scores, HAGRID_THUMBS_UP_CLASSES)
        self.dislike = hagrid_group_score(g_scores, HAGRID_THUMBS_DOWN_CLASSES)
        self.point_up = hagrid_group_score(g_scores, HAGRID_POINT_UP_CLASSES)
        self.point = hagrid_group_score(g_scores, HAGRID_POINT_CLASSES)
        self.ok = hagrid_group_score(g_scores, HAGRID_OK_CLASSES)
        self.middle = hagrid_group_score(g_scores, HAGRID_MIDDLE_CLASSES)


@dataclass(slots=True)
class _ThumbPose:
    extended: bool
    up: bool
    down: bool
    strict_down: bool
    above_palm: bool
    separated: bool
    pointing_down: bool


class _HandGeometry:
    """Aspect-corrected coordinates used only for internal gesture tests."""

    def __init__(self, raw_landmarks, aspect_ratio):
        # MediaPipe outputs x and z normalized by image width W, y by height H.
        # Scale (x, z) by aspect_ratio for isotropic 2D/3D internal geometry checks
        # while keeping returned HandFeatures anchor points in raw normalized [0..1] coords.
        ar = max(0.5, float(aspect_ratio or 1.0))
        iso3 = [(p[0] * ar, p[1], p[2] * ar) for p in raw_landmarks]
        iso2 = [(p[0], p[1]) for p in iso3]
        iso_wrist = iso2[0]
        iso_wrist3 = iso3[0]
        iso_palm_center = (
            (iso2[0][0] + iso2[5][0] + iso2[9][0] + iso2[13][0] + iso2[17][0]) / 5.0,
            (iso2[0][1] + iso2[5][1] + iso2[9][1] + iso2[13][1] + iso2[17][1]) / 5.0,
        )
        iso_palm_center3 = (
            iso_palm_center[0],
            iso_palm_center[1],
            (iso3[0][2] + iso3[5][2] + iso3[9][2] + iso3[13][2] + iso3[17][2]) / 5.0,
        )
        iso_palm = max(_dist2d(iso_wrist, iso2[9]), _dist2d(iso2[5], iso2[17]), 0.025 * ar)
        iso_palm3 = max(_dist3d(iso_wrist3, iso3[9]), _dist3d(iso3[5], iso3[17]), iso_palm)
        self.aspect = ar
        self.xy, self.xyz = iso2, iso3
        self.center, self.center3 = iso_palm_center, iso_palm_center3
        self.palm, self.palm3 = iso_palm, iso_palm3

    def finger_extended(self, mcp: int, pip: int, dip: int, tip: int) -> bool:
        iso2, iso3 = self.xy, self.xyz
        d_tip2 = _dist2d(iso2[0], iso2[tip])
        d_pip2 = _dist2d(iso2[0], iso2[pip])
        ang_pip2 = _angle_at_joint(iso3[mcp], iso3[pip], iso3[dip])
        ang_dip2 = _angle_at_joint(iso3[pip], iso3[dip], iso3[tip])

        d_tip3 = _dist3d(iso3[0], iso3[tip])
        d_pip3 = _dist3d(iso3[0], iso3[pip])
        d_mcp_tip2 = _dist2d(iso2[mcp], iso2[tip])
        d_mcp_tip3 = _dist3d(iso3[mcp], iso3[tip])
        ang_pip3 = _angle_at_joint_3d(iso3[mcp], iso3[pip], iso3[dip])
        ang_dip3 = _angle_at_joint_3d(iso3[pip], iso3[dip], iso3[tip])
        not_curled_3d = (ang_pip3 >= 120.0) and (ang_dip3 >= 115.0)
        ext_2d = (
            (d_tip2 > d_pip2 * 1.14)
            and (d_tip3 > d_pip3 * 1.02)
            and (d_mcp_tip2 > self.palm * 0.72)
            and (ang_pip2 > 140.0)
            and (ang_dip2 > 135.0)
            and not_curled_3d
        )
        ext_3d = (
            (d_tip3 > d_pip3 * 1.12)
            and (d_mcp_tip3 > self.palm3 * 0.58)
            and (ang_pip3 > 138.0)
            and (ang_dip3 > 132.0)
        )
        return ext_2d or ext_3d

    def thumb_pose(self) -> _ThumbPose:
        iso2, iso3 = self.xy, self.xyz
        d_thumb_tip_pinky = _dist2d(iso2[4], iso2[17])
        d_thumb_ip_pinky = _dist2d(iso2[3], iso2[17])
        thumb_angle = _angle_at_joint(iso3[2], iso3[3], iso3[4])
        thumb_ext = (d_thumb_tip_pinky > d_thumb_ip_pinky * 1.10) and (thumb_angle > 135.0)
        thumb_ext_down = (
            (d_thumb_tip_pinky > d_thumb_ip_pinky * 1.05 and thumb_angle > 120.0)
            or (_dist2d(iso2[4], iso2[2]) > self.palm * 0.50 and thumb_angle > 118.0)
        )

        thumb_dy = iso2[2][1] - iso2[4][1]
        thumb_down_dy = iso2[4][1] - iso2[2][1]
        thumb_dx = abs(iso2[4][0] - iso2[2][0])
        thumb_separated_from_fist = (
            _dist2d(iso2[4], self.center) > self.palm * 0.62
            and min(_dist2d(iso2[4], iso2[6]), _dist2d(iso2[4], iso2[10])) > self.palm * 0.42
        )
        thumb_below_palm = (iso2[4][1] > self.center[1] + self.palm * 0.25) and (thumb_down_dy > self.palm * 0.22)
        thumb_above_palm = (self.center[1] - iso2[4][1] > self.palm * 0.22) and (thumb_dy > self.palm * 0.22)
        thumb_up = thumb_ext and (thumb_dy > self.palm * 0.48) and (thumb_dy > thumb_dx * 1.05)
        thumb_lowest = iso2[4][1] > max(iso2[8][1], iso2[12][1], iso2[16][1], iso2[20][1]) + self.palm * 0.10
        thumb_pointing_down = (
            thumb_below_palm
            and thumb_lowest
            and thumb_separated_from_fist
            and (thumb_down_dy > self.palm * 0.34)
            and (thumb_down_dy > thumb_dx * 0.85)
        )
        thumb_down = (
            thumb_ext_down
            and (thumb_down_dy > self.palm * 0.38)
            and (thumb_down_dy > thumb_dx * 1.00)
            and thumb_lowest
            and thumb_separated_from_fist
        )
        strict_thumb_down = (
            thumb_down
            and (thumb_down_dy > self.palm * 0.45)
            and (thumb_down_dy > thumb_dx * 1.15)
        )
        return _ThumbPose(
            thumb_ext, thumb_up, thumb_down, strict_thumb_down,
            thumb_above_palm, thumb_separated_from_fist, thumb_pointing_down,
        )

    def index_direction(self, thumb: _ThumbPose, scores: _HandScores) -> tuple[bool, bool]:
        """Return whether the index points toward the lens and whether it curls into a fist."""
        iso2, iso3 = self.xy, self.xyz
        idx_pip_ang3 = _angle_at_joint_3d(iso3[5], iso3[6], iso3[7])
        idx_dip_ang3 = _angle_at_joint_3d(iso3[6], iso3[7], iso3[8])
        idx_tip_tucked = (
            _dist3d(iso3[8], self.center3) < self.palm3 * 0.92
            and _dist3d(iso3[0], iso3[8]) <= _dist3d(iso3[0], iso3[6]) * 1.06
        )
        idx_clearly_curled = (idx_pip_ang3 < 120.0) or (idx_tip_tucked and idx_dip_ang3 < 135.0)
        fist_pose_guard = (scores.fist >= 0.40 and scores.fist >= scores.point * 0.75) or (idx_clearly_curled and scores.fist >= 0.20)

        # Extra foreshortening detector for index finger pointing dead-straight at the webcam lens (-z protrusion)
        # Never hijack a clear thumbs-up, thumbs-down, or clenched fist hand (e.g. curled knuckles facing lens)
        thumb_pose_guard = (
            (thumb.strict_down and scores.dislike >= scores.point)
            or (thumb.up and scores.thumbs >= scores.point)
            or (scores.dislike >= 0.72 and scores.dislike > scores.point * 2.0 and thumb.pointing_down)
            or (scores.thumbs >= 0.65 and scores.thumbs > scores.point * 1.8 and thumb.above_palm and thumb.separated)
        )
        curled_tips_z = sorted((iso3[12][2], iso3[16][2], iso3[20][2]))[1]
        curled_pips_z = sorted((iso3[10][2], iso3[14][2], iso3[18][2]))[1]
        idx_z_protrude = (
            (not thumb_pose_guard)
            and (not fist_pose_guard)
            and (not idx_clearly_curled)
            and (iso3[8][2] < iso3[5][2] - max(0.025 * self.aspect, self.palm3 * 0.22))
            and (iso3[8][2] < iso3[6][2] - max(0.010 * self.aspect, self.palm3 * 0.08))
            and (iso3[8][2] < curled_tips_z - max(0.028 * self.aspect, self.palm3 * 0.25))
            and (iso3[8][2] < curled_pips_z - max(0.014 * self.aspect, self.palm3 * 0.12))
            and (idx_pip_ang3 > 128.0)
            and (idx_dip_ang3 > 120.0)
            and (_dist3d(iso3[0], iso3[8]) > _dist3d(iso3[0], iso3[6]) * 1.06)
        )
        idx_packed_with_fist = (
            _dist2d(iso2[8], iso2[12]) < self.palm * 0.55
            and _dist2d(iso2[8], iso2[5]) < self.palm * 1.05
            and (iso3[8][2] >= iso3[6][2] - self.palm3 * 0.04)
        )
        ml_pointing = (
            (scores.point >= 0.60)
            and (scores.point > scores.fist * 1.35)
            and (not thumb_pose_guard)
            and (not fist_pose_guard)
            and (not idx_clearly_curled)
            and (not idx_tip_tucked)
            and (not idx_packed_with_fist)
        )
        forward = idx_z_protrude or ml_pointing
        return forward, idx_pip_ang3 < 130.0 and not forward

    def thumb_gestures(
        self, thumb: _ThumbPose, scores: _HandScores, fingers: tuple[bool, bool, bool, bool],
    ) -> tuple[bool, bool, bool, bool]:
        """Disambiguate thumbs up/down, a tucked thumb and half-heart poses."""
        index_ext, middle_ext, ring_ext, pinky_ext = fingers
        iso2 = self.xy
        ml_thumbs = scores.thumbs >= 0.58
        ml_dislike = scores.dislike >= 0.55
        d_thumb_to_fingers = min(
            _dist2d(iso2[4], iso2[t]) for t in (6, 7, 8, 10, 11, 12, 14, 15, 16)
        )
        thumb_tucked_for_fist = d_thumb_to_fingers < self.palm * 0.60
        # Single-class hand_heart always guards curved heart hands; hand_heart2 guards open-C half-hearts
        # while allowing tucked-thumb front-facing fist bumps (where HaGRIDv2 often outputs hand_heart2).
        ml_heart_hand = (
            (scores.heart_only >= 0.45 and scores.heart_only > scores.fist)
            or (scores.heart >= 0.45 and scores.heart > scores.fist and not thumb_tucked_for_fist)
        )
        heart_blocks_dislike = ml_heart_hand and (scores.heart >= scores.dislike * 1.15)

        # On back-of-hand / left-hand thumbs down, occluded curled index can flicker index_ext=True;
        # only allow overriding index_ext when thumbs-down geometry & HaGRIDv2 dislike strongly agree.
        allow_dislike_override_index = (
            thumb.strict_down
            and scores.dislike >= 0.72
            and scores.dislike > scores.point * 2.0
            and (_dist2d(iso2[8], iso2[5]) < self.palm * 0.85)
        )
        geom_thumbs_down = thumb.down and (not index_ext) and (not middle_ext) and (not ring_ext) and (not pinky_ext)
        is_thumbs_down = (not heart_blocks_dislike) and (
            (
                ml_dislike
                and scores.dislike > scores.fist
                and thumb.pointing_down
                and (not middle_ext)
                and (not ring_ext)
                and (not pinky_ext)
                and (not thumb.up)
                and ((not index_ext) or allow_dislike_override_index)
            )
            or (
                thumb.down
                and (not middle_ext)
                and (not ring_ext)
                and (not pinky_ext)
                and (scores.dislike >= 0.40 or not index_ext)
                and ((not index_ext) or allow_dislike_override_index)
            )
            or geom_thumbs_down
        )

        geom_thumbs = thumb.up and (not index_ext) and (not middle_ext) and (not ring_ext) and (not pinky_ext)
        is_thumbs_up = (
            (
                ml_thumbs
                and scores.thumbs > scores.fist
                and thumb.above_palm
                and thumb.separated
                and (not index_ext)
                and (not middle_ext)
                and (not thumb.down)
            )
            or geom_thumbs
        )
        return is_thumbs_up, is_thumbs_down, thumb_tucked_for_fist, ml_heart_hand

    def closed_fist(
        self, scores: _HandScores, *, forward: bool, idx_curled_3d: bool,
        thumb_tucked_for_fist: bool, ml_fist: bool,
    ) -> bool:
        """Check fist shape after excluding extended fingers and conflicting gestures."""
        iso2, iso3 = self.xy, self.xyz
        tips_lim = 1.02 if scores.fist >= 0.40 else 0.96
        tips_near_palm3 = all(_dist3d(iso3[t], self.center3) < self.palm3 * tips_lim for t in (8, 12, 16, 20))
        finger_triplets = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
        tips_near_mcp2 = all(_dist2d(iso2[t], iso2[m]) < self.palm * 1.15 for m, _, _, t in finger_triplets)
        all_fingers_bent_3d = all(
            _angle_at_joint_3d(iso3[m], iso3[p], iso3[d]) < 150.0
            or _angle_at_joint_3d(iso3[p], iso3[d], iso3[t]) < 148.0
            for m, p, d, t in finger_triplets
        )
        p_non_fist_ml = max(
            scores.open,
            scores.heart_only,
            scores.victory,
            scores.ok,
            scores.middle,
            hagrid_group_score(
                scores.raw,
                ("rock", "call", "thumb_index", "thumb_index2", "three", "three2", "three3", "four", "little_finger"),
            ),
        )
        punch_fist = (
            thumb_tucked_for_fist
            and tips_near_mcp2
            and all_fingers_bent_3d
            and not forward
            and (p_non_fist_ml < 0.45)
            and all(_dist3d(iso3[t], self.center3) < self.palm3 * 1.35 for t in (8, 12, 16, 20))
        )
        geom_fist = (
            thumb_tucked_for_fist
            and tips_near_palm3
            and idx_curled_3d
        )
        ml_fist_match = ml_fist and (idx_curled_3d or tips_near_mcp2)
        return ml_fist_match or geom_fist or punch_fist


def extract_hand_features(
    raw_landmarks: list[tuple[float, float, float]],
    handedness: str = "Unknown",
    ml_gesture: str = "None",
    ml_gesture_score: float = 0.0,
    ml_gesture_scores: dict[str, float] | None = None,
    aspect_ratio: float = 1.0,
) -> HandFeatures:
    """Combine 3D geometric landmark analysis with HaGRIDv2 34-class ONNX softmax output."""
    pts = [(p[0], p[1]) for p in raw_landmarks]
    wrist = pts[0]
    palm_center = (
        (pts[0][0] + pts[5][0] + pts[9][0] + pts[13][0] + pts[17][0]) / 5.0,
        (pts[0][1] + pts[5][1] + pts[9][1] + pts[13][1] + pts[17][1]) / 5.0,
    )
    palm_size = max(_dist2d(wrist, pts[9]), _dist2d(pts[5], pts[17]), 0.025)

    g_scores = dict(ml_gesture_scores or {})
    if ml_gesture and ml_gesture != "None":
        g_scores.setdefault(ml_gesture, ml_gesture_score)

    scores = _HandScores(g_scores)
    geometry = _HandGeometry(raw_landmarks, aspect_ratio)
    iso2, iso_palm = geometry.xy, geometry.palm
    thumb = geometry.thumb_pose()
    forward, curled = geometry.index_direction(thumb, scores)
    index_ext = geometry.finger_extended(5, 6, 7, 8)
    middle_ext = geometry.finger_extended(9, 10, 11, 12)
    ring_ext = geometry.finger_extended(13, 14, 15, 16)
    pinky_ext = geometry.finger_extended(17, 18, 19, 20)
    if forward and not (middle_ext or ring_ext or pinky_ext):
        index_ext = True
    fingers = index_ext, middle_ext, ring_ext, pinky_ext

    pinch_ratio = _dist2d(iso2[4], iso2[8]) / iso_palm

    idx_dx = iso2[8][0] - iso2[5][0]
    idx_dy = iso2[5][1] - iso2[8][1]
    index_angle_deg = math.degrees(math.atan2(abs(idx_dx), max(idx_dy, 1e-6))) if idx_dy > -0.02 else 135.0
    index_pointing_up = index_ext and (
        (idx_dy > iso_palm * 0.50) or (scores.point_up >= 0.60 and idx_dy > iso_palm * 0.25)
    )

    non_thumb_ext = sum(fingers)

    ml_open = scores.open >= 0.55
    ml_fist = (scores.fist >= 0.55) and (scores.fist > scores.dislike) and (scores.fist > scores.thumbs) and (scores.fist > scores.point)
    ml_victory = scores.victory >= 0.58
    ml_ok = scores.ok >= 0.58
    ml_middle = scores.middle >= 0.58

    geom_open = non_thumb_ext >= 3 and index_ext and middle_ext and ring_ext
    is_open_palm = ml_open or geom_open

    is_thumbs_up, is_thumbs_down, tucked, heart = geometry.thumb_gestures(thumb, scores, fingers)
    can_be_fist = not (non_thumb_ext or thumb.up or thumb.down or is_thumbs_up or is_thumbs_down or heart)
    is_closed_fist = can_be_fist and geometry.closed_fist(
        scores, forward=forward, idx_curled_3d=curled, thumb_tucked_for_fist=tucked, ml_fist=ml_fist,
    )

    v_spread = _dist2d(iso2[8], iso2[12]) / iso_palm
    geom_peace = index_ext and middle_ext and (not ring_ext) and (not pinky_ext) and (v_spread > 0.25)
    is_peace_sign = (ml_victory and not ring_ext and not pinky_ext) or geom_peace

    geom_ok = (pinch_ratio < 0.34) and (sum([middle_ext, ring_ext, pinky_ext]) >= 2) and (not ml_fist)
    is_ok_pinch = (ml_ok and pinch_ratio < 0.48 and not ml_fist and not is_closed_fist) or geom_ok

    # Middle-finger check fused with HaGRIDv2 middle_finger softmax (other 3 fingers curled)
    mid_dy = iso2[9][1] - iso2[12][1]
    geom_middle = (
        middle_ext
        and (not index_ext)
        and (not ring_ext)
        and (not pinky_ext)
        and (not is_peace_sign)
        and (not is_closed_fist)
        and (mid_dy > palm_size * 0.35)
    )
    is_middle_only = (
        ml_middle
        and (not index_ext)
        and (not ring_ext)
        and (not pinky_ext)
        and (not is_peace_sign)
        and (not is_closed_fist)
    ) or geom_middle

    is_index_only = (
        index_ext
        and (not middle_ext)
        and (not ring_ext)
        and (not pinky_ext)
        and (not is_middle_only)
        and (not is_ok_pinch)
        and (not is_thumbs_down)
        and (not is_thumbs_up)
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
        thumb_up=thumb.up,
        thumb_extended=thumb.extended,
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
        thumb_down=thumb.down,
        is_thumbs_down=is_thumbs_down,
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


# Reuse the same wrist visibility and bounds as the held-object triggers.
_FULL_FRAME_BOX = CupBox(0.0, 0.0, 1.0, 1.0, 1.0)
_IDLE_OBJECT_INTERVAL = 0.5


def is_cup_held(boxes: list[CupBox], hands: list[HandFeatures], pose: PoseFeatures | None) -> bool:
    """Return True ONLY when a detected object (cup or phone) is actively held by a hand or wrist."""
    any_held = False
    for box in boxes:
        held = any(_hand_near_box(h, box) for h in hands) or _pose_wrist_near_box(pose, box)
        box.is_held = held
        if held:
            any_held = True
    return any_held


def _pose_anchor_xy(pose: PoseFeatures) -> tuple[float, float]:
    lms = pose.landmarks
    if len(lms) > POSE_RIGHT_SHOULDER:
        ls, rs = lms[POSE_LEFT_SHOULDER], lms[POSE_RIGHT_SHOULDER]
        if ls[2] > 0.3 and rs[2] > 0.3:
            return ((ls[0] + rs[0]) * 0.5, (ls[1] + rs[1]) * 0.5)
    if lms and lms[POSE_NOSE][2] > 0.2:
        return (lms[POSE_NOSE][0], lms[POSE_NOSE][1])
    return (0.5, 0.5)


def split_signals_by_person(
    faces: list[FaceFeatures],
    hands: list[HandFeatures],
    poses: list[PoseFeatures],
    cups: list[CupBox],
    phones: list[CupBox],
    max_people: int = 2,
) -> list[tuple[FaceFeatures | None, list[HandFeatures], PoseFeatures | None, list[CupBox], list[CupBox]]]:
    """Associate detected faces, hands, poses and held objects into left-to-right per-person bundles."""
    limit = 2 if max_people >= 2 else 1
    if limit == 1 or len(faces) < 2:
        f0 = faces[0] if faces else None
        p0 = poses[0] if poses else None
        return [(f0, list(hands[:2]), p0, list(cups), list(phones))]

    # Keep the 2 most prominent faces by area, then order strictly left-to-right (P1=left, P2=right).
    top_faces = sorted(faces, key=lambda f: f.width * f.height, reverse=True)[:2]
    ordered_faces = sorted(top_faces, key=lambda f: f.center[0])
    f1, f2 = ordered_faces[0], ordered_faces[1]

    # Assign poses to closest face without duplicating one pose onto both people.
    p_assign: list[PoseFeatures | None] = [None, None]
    if len(poses) == 1:
        ax, ay = _pose_anchor_xy(poses[0])
        d1 = abs(ax - f1.center[0]) + 0.25 * abs(ay - f1.center[1])
        d2 = abs(ax - f2.center[0]) + 0.25 * abs(ay - f2.center[1])
        p_assign[0 if d1 <= d2 else 1] = poses[0]
    elif len(poses) >= 2:
        pa, pb = poses[0], poses[1]
        a_xy, b_xy = _pose_anchor_xy(pa), _pose_anchor_xy(pb)
        cost_direct = abs(a_xy[0] - f1.center[0]) + abs(b_xy[0] - f2.center[0])
        cost_swap = abs(b_xy[0] - f1.center[0]) + abs(a_xy[0] - f2.center[0])
        p_assign = [pa, pb] if cost_direct <= cost_swap else [pb, pa]

    # Assign each hand to nearest person (max 2 hands per person; closest pairs win).
    hand_bins: list[list[tuple[float, HandFeatures]]] = [[], []]
    for h in hands:
        d1 = abs(h.palm_center[0] - f1.center[0]) + 0.30 * abs(h.palm_center[1] - f1.center[1])
        d2 = abs(h.palm_center[0] - f2.center[0]) + 0.30 * abs(h.palm_center[1] - f2.center[1])
        if d1 <= d2:
            hand_bins[0].append((d1, h))
        else:
            hand_bins[1].append((d2, h))

    # Rebalance if 3+ hands landed on one side and the other side has space.
    for side in (0, 1):
        other = 1 - side
        hand_bins[side].sort(key=lambda pair: pair[0])
        while len(hand_bins[side]) > 2 and len(hand_bins[other]) < 2:
            _, overflow_h = hand_bins[side].pop()
            other_f = ordered_faces[other]
            d_o = abs(overflow_h.palm_center[0] - other_f.center[0]) + 0.30 * abs(
                overflow_h.palm_center[1] - other_f.center[1]
            )
            hand_bins[other].append((d_o, overflow_h))

    h1 = [h for _, h in hand_bins[0][:2]]
    h2 = [h for _, h in hand_bins[1][:2]]

    def _split_boxes(boxes: list[CupBox]) -> tuple[list[CupBox], list[CupBox]]:
        b1: list[CupBox] = []
        b2: list[CupBox] = []
        for box in boxes:
            near1 = any(_hand_near_box(h, box) for h in h1) or _pose_wrist_near_box(p_assign[0], box)
            near2 = any(_hand_near_box(h, box) for h in h2) or _pose_wrist_near_box(p_assign[1], box)
            if near1 and not near2:
                b1.append(box)
            elif near2 and not near1:
                b2.append(box)
            else:
                bx = (box.x1 + box.x2) * 0.5
                if abs(bx - f1.center[0]) <= abs(bx - f2.center[0]):
                    b1.append(box)
                else:
                    b2.append(box)
        return b1, b2

    c1, c2 = _split_boxes(cups)
    ph1, ph2 = _split_boxes(phones)
    return [
        (f1, h1, p_assign[0], c1, ph1),
        (f2, h2, p_assign[1], c2, ph2),
    ]


def classify_meme(
    signals: FrameSignals,
    baseline: PersonalBaseline | None = None,
    face_expressions_enabled: bool = True,
    pack_id: str = DEFAULT_PACK_ID,
    base_dir: Path | str | None = None,
) -> tuple[str | None, float, str, list[tuple[str, float, str]]]:
    """Dispatch frame classification to the requested Meme Pack."""
    spec = load_pack(pack_id, base_dir=base_dir)
    return spec.classify_fn(signals, baseline=baseline, face_expressions_enabled=face_expressions_enabled)


class SpeechMotionTracker:
    """Detects active talking via rolling jaw/mouth motion variance to block face-expression false triggers."""

    def __init__(self, window_sec: float = 0.42):
        self.window_sec = window_sec
        self.samples: deque[tuple[float, float]] = deque(maxlen=30)

    def held_after_opening(self) -> bool:
        """Detect a single opening followed by a steady hold within the speech window."""
        if len(self.samples) < 5:
            return False
        now, jaw = self.samples[-1]
        if jaw - self.samples[0][1] < 0.10:
            return False
        peak = 0.0
        steady_since = now
        for t, value in self.samples:
            peak = max(peak, value)
            if peak - value > 0.04:
                return False  # A closing motion could be part of speech.
            if abs(value - jaw) > 0.025:
                steady_since = now
            else:
                steady_since = min(steady_since, t)
        return now - steady_since >= 0.12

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
        return (
            h.is_closed_fist
            or h.is_peace_sign
            or h.is_thumbs_up
            or h.is_thumbs_down
            or h.is_index_only
        )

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
        self.active_reason: str = tr("Waiting for a pose...")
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
                self.active_reason = tr("Waiting for a pose...")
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
        cup_detect_every: int = 5,
        cup_persist_sec: float = 0.65,
        face_expr_every: int = 3,
        video_mode: bool = True,
        detection_mode: str = "hybrid",  # "hybrid", "personal", "auto"
        face_expressions_enabled: bool = True,
        max_people: int = 1,
        backend: str = "cpu",
        npu: bool = False,
    ):
        self.base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
        self.models_dir = Path(models_dir) if models_dir is not None else self.base_dir / "models"
        self._explicit_profile_path = Path(profile_path) if profile_path is not None else None
        self.pack_id = normalize_pack_id(pack_id)
        self.pack: PackSpec = load_pack(self.pack_id, base_dir=self.base_dir)

        self.cup_detect_every = max(1, cup_detect_every)
        self.cup_persist_sec = cup_persist_sec
        self.adaptive_objects = True
        self.face_expr_every = max(1, face_expr_every)
        self.video_mode = video_mode
        self.detection_mode = detection_mode
        self.face_expressions_enabled = face_expressions_enabled
        self.max_people = 2 if int(max_people) >= 2 else 1

        self.face_landmarker = None
        self.hand_landmarker = None
        self.pose_landmarker = None

        self.hand_gesture_clf = HaGridHandGestureClassifier(
            model_path=self.models_dir / "hagridv2_landmarks.onnx",
            num_threads=1,
        )

        # Upgraded: YOLO11n ONNX detects COCO cup, wine glass, and cell phone in 1 pass
        self.backend = InferenceBackend(backend, self.models_dir, npu=npu)
        try:
            if not self.backend.has_landmark_pipeline:
                groups = {"face", "hand", "pose"} - self._parallel_trackers().keys()
                self._create_landmarkers(self.max_people, groups)
            self.cup_detector = YoloCupDetector(
                model_path=self.models_dir / "yolo11n.onnx",
                score_threshold=0.44,
                phone_threshold=0.40,
                num_threads=2,
                backend=self.backend,
            )
            self.face_expr_analyzer = DualFaceExpressionAnalyzer(
                models_dir=self.models_dir, num_threads=2, backend=self.backend
            )
        except BaseException:
            self._release_landmarkers()
            self.backend.close()
            raise

        prof_path = self._explicit_profile_path or resolve_profile_path(self.pack_id, self.base_dir)
        self.personal = PersonalMemeClassifier(profile_path=prof_path, face_meme_ids=self.pack.face_meme_ids)

        self._pool = ThreadPoolExecutor(max_workers=3)
        self._bg_pool = ThreadPoolExecutor(max_workers=3)
        self.face_expr_analyzer.executor = self._pool
        self._bg_cup_fut = None
        self._bg_fx_fut = None
        self._bg_fx_p2_fut = None
        self.motion_tracker = SixSevenMotionTracker()
        self.speech_tracker = SpeechMotionTracker()
        self.smoother = MemeSmoother(enter_sec=0.28, exit_grace_sec=0.36, vote_window=7, min_votes=5)
        self.p2_motion_tracker = SixSevenMotionTracker()
        self.p2_speech_tracker = SpeechMotionTracker()
        self.p2_smoother = MemeSmoother(enter_sec=0.28, exit_grace_sec=0.36, vote_window=7, min_votes=5)

        self._frame_idx = 0
        self._last_ts_ms = 0
        self._reset_object_cache()
        self._last_face_expr: FaceExpressionSignals | None = None
        self._last_face_expr_p2: FaceExpressionSignals | None = None
        self._eyes_closed_since: float | None = None
        self._p2_eyes_closed_since: float | None = None
        self._last_p2_signals: FrameSignals | None = None
        self._fps_times: deque[float] = deque(maxlen=25)

    def _parallel_trackers(self):
        if not self.video_mode or self.max_people != 1:
            return {}
        trackers = {"hand": self.backend.parallel_hands, "pose": self.backend.parallel_pose}
        return {kind: tracker for kind, tracker in trackers.items() if tracker is not None}

    def _create_landmarkers(self, max_people: int, groups=("face", "hand", "pose")) -> None:
        cpu_delegate = mp_python.BaseOptions.Delegate.CPU
        run_mode = vision.RunningMode.VIDEO if self.video_mode else vision.RunningMode.IMAGE
        n = 2 if max_people >= 2 else 1

        if "face" in groups and self.face_landmarker is None:
            self.face_landmarker = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(
                        model_asset_path=str(self.models_dir / "face_landmarker.task"),
                        delegate=cpu_delegate,
                    ),
                    running_mode=run_mode,
                    num_faces=n,
                    min_face_detection_confidence=0.50,
                    min_face_presence_confidence=0.50,
                    min_tracking_confidence=0.50,
                    output_face_blendshapes=True,
                    output_facial_transformation_matrixes=True,
                )
            )

        if "hand" in groups and self.hand_landmarker is None:
            self.hand_landmarker = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(
                        model_asset_path=str(self.models_dir / "hand_landmarker.task"),
                        delegate=cpu_delegate,
                    ),
                    running_mode=run_mode,
                    num_hands=2 * n,
                    min_hand_detection_confidence=0.58,
                    min_hand_presence_confidence=0.55,
                    min_tracking_confidence=0.50,
                )
            )

        if "pose" in groups and self.pose_landmarker is None:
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
                    num_poses=n,
                    min_pose_detection_confidence=0.50,
                    min_pose_presence_confidence=0.50,
                    min_tracking_confidence=0.50,
                )
            )

    def _release_landmarkers(self, groups=("face", "hand", "pose")):
        for kind in groups:
            attr = kind + "_landmarker"
            lm = getattr(self, attr, None)
            if lm is not None:
                try:
                    lm.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def set_max_people(self, max_people: int) -> int:
        """Hot-toggle between 1-person (zero overhead) and 2-person simultaneous detection."""
        target = 2 if int(max_people) >= 2 else 1
        if target == self.max_people:
            return self.max_people
        self._release_landmarkers()
        self.max_people = target
        if not self.backend.has_landmark_pipeline:
            self._create_landmarkers(target)
        self.reset_temporal_state()
        return self.max_people

    def set_pack(self, pack_id: str) -> PackSpec:
        """Hot-switch active Meme Pack without reloading any AI weights or restarting camera."""
        pid = normalize_pack_id(pack_id)
        self.pack_id = pid
        self.pack = load_pack(pid, base_dir=self.base_dir)
        prof_path = self._explicit_profile_path or resolve_profile_path(pid, self.base_dir)
        self.personal = PersonalMemeClassifier(profile_path=prof_path, face_meme_ids=self.pack.face_meme_ids)
        self.reset_temporal_state()
        return self.pack

    def _reset_object_cache(self):
        self._object_scan_at: float | None = None
        self._next_object_frame = 0
        self._idle_scan = False
        self._last_cups: list[CupBox] = []
        self._last_cup_time = 0.0
        self._cup_streak = 0
        self._last_phones: list[CupBox] = []
        self._last_phone_time = 0.0
        self._phone_streak = 0
        self._last_extra_objs: dict[str, list[CupBox]] = {}
        self._last_extra_obj_time: dict[str, float] = {}
        self._extra_obj_streak: dict[str, int] = {}

    def reset_temporal_state(self):
        self.backend.reset_tracking()
        self.motion_tracker = SixSevenMotionTracker()
        self.speech_tracker = SpeechMotionTracker()
        self.smoother = MemeSmoother(enter_sec=0.28, exit_grace_sec=0.36, vote_window=7, min_votes=5)
        self.p2_motion_tracker = SixSevenMotionTracker()
        self.p2_speech_tracker = SpeechMotionTracker()
        self.p2_smoother = MemeSmoother(enter_sec=0.28, exit_grace_sec=0.36, vote_window=7, min_votes=5)
        self._reset_object_cache()
        self._last_face_expr = None
        self._last_face_expr_p2 = None
        self._eyes_closed_since = None
        self._p2_eyes_closed_since = None
        self._last_p2_signals = None
        self._bg_cup_fut = None
        self._bg_fx_fut = None
        self._bg_fx_p2_fut = None

    def _want_tongue_for(self, face: FaceFeatures | None) -> bool:
        if face is None or not self.face_expressions_enabled or not self.face_expr_analyzer.has_tongue_model:
            return False
        jaw_v = face.blendshapes.get("jawOpen", 0.0)
        lip_gap = (
            abs(face.landmarks[LM_MOUTH_BOTTOM][1] - face.landmarks[LM_MOUTH_TOP][1])
            / max(face.height, 0.04)
            if len(face.landmarks) > LM_MOUTH_BOTTOM
            else 0.0
        )
        return (jaw_v >= 0.07) or (lip_gap >= 0.04)

    def _update_eyes_closed(self, since_attr: str, face: FaceFeatures | None, now: float) -> float:
        since = getattr(self, since_attr)
        if face is not None:
            bs = face.blendshapes
            if bs.get("eyeBlinkLeft", 0.0) >= 0.64 and bs.get("eyeBlinkRight", 0.0) >= 0.64:
                if since is None:
                    since = now
            else:
                since = None
        else:
            since = None
        setattr(self, since_attr, since)
        return (now - since) if since is not None else 0.0

    def _update_face_expr(
        self,
        expr_attr: str,
        fut_attr: str,
        face: FaceFeatures | None,
        bgr_frame: np.ndarray,
        mp_bgr: np.ndarray,
        force_check: bool,
        check_tongue_edge: bool,
        cadence_mod: int,
        cadence_rem: int,
    ) -> FaceExpressionSignals | None:
        want_tongue = self._want_tongue_for(face)
        if face is None or not self.face_expressions_enabled:
            setattr(self, expr_attr, None)
            return None
        if force_check or not self.video_mode:
            res = self.face_expr_analyzer.analyze(bgr_frame, face.landmarks, run_tongue=want_tongue)
            setattr(self, expr_attr, res)
            return res

        fut = getattr(self, fut_attr)
        last_expr: FaceExpressionSignals | None = getattr(self, expr_attr)
        if fut is not None and fut.done():
            try:
                last_expr = fut.result()
                setattr(self, expr_attr, last_expr)
            except Exception:
                pass
            fut = None
            setattr(self, fut_attr, None)
        if not want_tongue and last_expr is not None and last_expr.has_tongue:
            last_expr.tongue_out_score = 0.0
            last_expr.has_tongue = False
        tongue_edge = check_tongue_edge and want_tongue and (last_expr is None or not last_expr.has_tongue)
        want_fx = (
            last_expr is None
            or tongue_edge
            or cadence_mod <= 1
            or (self._frame_idx % cadence_mod == cadence_rem)
        )
        if want_fx and fut is None:
            setattr(
                self,
                fut_attr,
                self._bg_pool.submit(
                    self.face_expr_analyzer.analyze,
                    # A resized frame already owns its pixels and is shared read-only.
                    mp_bgr.copy() if mp_bgr is bgr_frame else mp_bgr,
                    face.landmarks,
                    want_tongue,
                ),
            )
        return last_expr

    @staticmethod
    def _read_cpu_landmarks(face, hand, pose):
        """Normalize MediaPipe results to the same feature inputs as DirectML."""
        faces, hands, poses = [], [], []
        matrices = getattr(face, "facial_transformation_matrixes", None) or []
        blends = getattr(face, "face_blendshapes", None) or []
        for i, points in enumerate(getattr(face, "face_landmarks", ())):
            bs = {cat.category_name: float(cat.score) for cat in blends[i]} if i < len(blends) else {}
            mat = np.asarray(matrices[i], dtype=np.float64) if i < len(matrices) else None
            faces.append(([(lm.x, lm.y, lm.z) for lm in points], bs, mat))
        labels = getattr(hand, "handedness", None) or []
        for i, points in enumerate(getattr(hand, "hand_landmarks", ())):
            label = labels[i][0].category_name if i < len(labels) and labels[i] else "Unknown"
            hands.append(([(lm.x, lm.y, lm.z) for lm in points], label))
        world = getattr(pose, "pose_world_landmarks", None) or []
        for i, points in enumerate(getattr(pose, "pose_landmarks", ())):
            xyz = [(lm.x, lm.y, lm.z, float(lm.visibility)) for lm in world[i]] if i < len(world) else []
            poses.append(([(lm.x, lm.y, float(lm.visibility)) for lm in points], xyz))
        return faces, hands, poses

    def _update_obj_cache(
        self,
        now: float,
        detected_cups: list[CupBox],
        detected_phones: list[CupBox],
        detected_extras: dict[str, list[CupBox]] | None = None,
        force: bool = False,
    ):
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

        if detected_extras:
            for kind, boxes in detected_extras.items():
                if boxes:
                    self._extra_obj_streak[kind] = self._extra_obj_streak.get(kind, 0) + 1
                    if force or self._extra_obj_streak[kind] >= 2:
                        self._last_extra_objs[kind] = boxes
                        self._last_extra_obj_time[kind] = now
                else:
                    self._extra_obj_streak[kind] = 0
                    if (now - self._last_extra_obj_time.get(kind, 0.0)) > self.cup_persist_sec:
                        self._last_extra_objs[kind] = []


    def _detect_objects_for_pack(self, frame_bgr: np.ndarray, extra_objects: tuple[str, ...]):
        if extra_objects:
            return self.cup_detector.detect_all_objects(frame_bgr, extra_objects=extra_objects)
        cups_r, phones_r = self.cup_detector.detect_objects(frame_bgr)
        return cups_r, phones_r, {}

    def _submit_object_scan(self, bgr_frame: np.ndarray, extra_objects: tuple[str, ...]):
        h_img, w_img = bgr_frame.shape[:2]
        if w_img > 640:
            image = cv2.resize(bgr_frame, (640, max(1, int(h_img * 640.0 / w_img))), interpolation=cv2.INTER_AREA)
        else:
            image = bgr_frame.copy() if self.video_mode else bgr_frame
        return self._bg_pool.submit(self._detect_objects_for_pack, image, extra_objects)

    def _active_objects(
        self, bgr_frame, now, extra_objects, faces_all, hands_all, poses_all,
        *, sync_cup_fut, run_cup: bool, force_cup_check: bool,
    ):
        """Consume completed scans and schedule the next one without blocking video."""
        if sync_cup_fut is not None:
            self._update_obj_cache(now, *sync_cup_fut.result(), force=force_cup_check)
        elif self.video_mode:
            adaptive = self.adaptive_objects and not self.pack.has_custom_rules
            idle = adaptive and not hands_all and not any(
                _pose_wrist_near_box(pose, _FULL_FRAME_BOX) for pose in poses_all
            )
            empty = idle and not (faces_all or poses_all)
            if self._object_scan_at is not None and (
                empty or (self._idle_scan and now - self._object_scan_at > self.cup_persist_sec)
            ):
                # Ignore pending work across an empty scene or a long break in capture.
                self._reset_object_cache()

            if self._bg_cup_fut is not None and self._bg_cup_fut.done():
                future, self._bg_cup_fut = self._bg_cup_fut, None
                if self._object_scan_at is not None:
                    try:
                        cups, phones, extras = future.result()
                    except Exception:
                        cups, phones, extras = [], [], {}
                    if self._idle_scan:
                        # Only prime the two-hit filter. Require a fresh box after
                        # a hand appears, even if a cup was already on the table.
                        self._cup_streak = int(bool(cups))
                        self._phone_streak = int(bool(phones))
                        self._extra_obj_streak = {k: int(bool(v)) for k, v in extras.items()}
                    else:
                        self._update_obj_cache(now, cups, phones, extras)

            if adaptive:
                if idle:
                    run_cup = not empty and (
                        self._object_scan_at is None or now - self._object_scan_at >= _IDLE_OBJECT_INTERVAL
                    )
                else:
                    # A hand or reliable wrist from either person wakes YOLO immediately.
                    run_cup = self._idle_scan or self._frame_idx >= self._next_object_frame
            if run_cup and self._bg_cup_fut is None:
                if idle:
                    self._last_cups, self._last_phones, self._last_extra_objs = [], [], {}
                self._bg_cup_fut = self._submit_object_scan(bgr_frame, extra_objects)
                self._idle_scan = idle
                self._object_scan_at = now
                self._next_object_frame = self._frame_idx + self.cup_detect_every

        active_cups = self._last_cups if (now - self._last_cup_time) <= self.cup_persist_sec else []
        active_phones = self._last_phones if (now - self._last_phone_time) <= self.cup_persist_sec else []
        active_extras: dict[str, list[CupBox]] = {
            kind: boxes
            for kind in extra_objects
            if (boxes := self._last_extra_objs.get(kind))
            and (now - self._last_extra_obj_time.get(kind, 0.0)) <= self.cup_persist_sec
        }
        return active_cups, active_phones, active_extras

    def _detect_landmarks(self, bgr_frame: np.ndarray, now: float, *, sync_scan: bool, extra_objects):
        """Overlap synchronous object scans with landmark work and retry failed groups on this frame."""
        h_img, w_img = bgr_frame.shape[:2]
        mp_target_w = 480 if self.video_mode else 640
        if w_img > mp_target_w:
            scale = mp_target_w / float(w_img)
            mp_bgr = cv2.resize(bgr_frame, (mp_target_w, max(1, int(h_img * scale))), interpolation=cv2.INTER_AREA)
        else:
            mp_bgr = bgr_frame
        rgb = cv2.cvtColor(mp_bgr, cv2.COLOR_BGR2RGB)
        accelerated = self.backend.landmarks(rgb, self.max_people, now if self.video_mode else None)

        # A missing group needs CPU inference. An empty group was already processed.
        groups = ("face", "hand", "pose")
        accelerated = accelerated or (None, None, None)
        cpu_groups = {kind for kind, result in zip(groups, accelerated) if result is None}
        parallel = {}
        for kind, tracker in self._parallel_trackers().items():
            if kind in cpu_groups:
                cpu_groups.remove(kind)
                detect = self.backend.detect_hands if kind == "hand" else self.backend.detect_pose
                parallel[kind] = self._pool.submit(detect, tracker, rgb, now)
        self._release_landmarkers(set(groups) - cpu_groups)
        futures = {}
        if cpu_groups:
            self._create_landmarkers(self.max_people, cpu_groups)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            if self.video_mode:
                self._last_ts_ms = max(self._last_ts_ms + 1, int(now * 1000.0))
            for kind in cpu_groups:
                model = getattr(self, kind + "_landmarker")
                if self.video_mode:
                    futures[kind] = self._pool.submit(model.detect_for_video, mp_img, self._last_ts_ms)
                else:
                    futures[kind] = self._pool.submit(model.detect, mp_img)

        sync_cup_fut = self._submit_object_scan(bgr_frame, extra_objects) if sync_scan else None

        accelerated = list(accelerated)
        for kind, future in parallel.items():
            items = future.result()
            if items is None:
                self._create_landmarkers(self.max_people, (kind,))
                if not futures:
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    self._last_ts_ms = max(self._last_ts_ms + 1, int(now * 1000.0))
                model = getattr(self, kind + "_landmarker")
                futures[kind] = self._pool.submit(model.detect_for_video, mp_img, self._last_ts_ms)
            else:
                accelerated[groups.index(kind)] = items

        if futures:
            cpu = self._read_cpu_landmarks(*(futures[k].result() if k in futures else None for k in groups))
            accelerated = [c if a is None else a for c, a in zip(cpu, accelerated)]
        raw_faces, raw_hands, raw_poses = accelerated
        return raw_faces, raw_hands, raw_poses, mp_bgr, sync_cup_fut

    def _hand_features(self, raw_hands, aspect_ratio: float) -> list[HandFeatures]:
        if not raw_hands:
            return []
        predictions = self.hand_gesture_clf.predict_batch([hand[0] for hand in raw_hands], aspect_ratio=aspect_ratio)
        return [
            extract_hand_features(points, label, pred.label, pred.score, pred.scores, aspect_ratio=aspect_ratio)
            for (points, label), pred in zip(raw_hands, predictions)
        ]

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

        run_cup = force_cup_check or (self.cup_detect_every <= 1) or (self._frame_idx % self.cup_detect_every == 1)

        extra_objects = tuple(
            o for o in getattr(self.pack, "yolo_objects", ()) if o not in ("cup", "phone")
        )
        raw_faces, raw_hands, raw_poses, mp_bgr, sync_cup_fut = self._detect_landmarks(
            bgr_frame, now, sync_scan=(force_cup_check or not self.video_mode) and run_cup,
            extra_objects=extra_objects,
        )
        h_img, w_img = bgr_frame.shape[:2]
        faces_all = [extract_face_features(*face) for face in raw_faces]
        aspect_ratio = float(w_img) / max(float(h_img), 1.0)
        hands_all = self._hand_features(raw_hands, aspect_ratio)
        poses_all = [PoseFeatures(landmarks=points, world_landmarks=world) for points, world in raw_poses]

        active_cups, active_phones, active_extras = self._active_objects(
            bgr_frame, now, extra_objects, faces_all, hands_all, poses_all,
            sync_cup_fut=sync_cup_fut, run_cup=run_cup, force_cup_check=force_cup_check,
        )

        # Split detected signals into 1 or 2 people (left-to-right P1, P2)
        bundles = split_signals_by_person(
            faces_all, hands_all, poses_all, active_cups, active_phones, max_people=self.max_people
        )
        face_feat, hands_feat, pose_feat, p1_cups, p1_phones = bundles[0]
        held_cup = is_cup_held(p1_cups, hands_feat, pose_feat)
        held_phone = is_cup_held(p1_phones, hands_feat, pose_feat)

        p1_objects: dict[str, list[CupBox]] = {}
        p2_objects: dict[str, list[CupBox]] = {}
        for kind, boxes in active_extras.items():
            if len(bundles) >= 2 and bundles[0][0] is not None and bundles[1][0] is not None:
                f1_b, h1_b, p1_b = bundles[0][0], bundles[0][1], bundles[0][2]
                f2_b, h2_b, p2_b = bundles[1][0], bundles[1][1], bundles[1][2]
                b1, b2 = [], []
                for box in boxes:
                    near1 = any(_hand_near_box(h, box) for h in h1_b) or _pose_wrist_near_box(p1_b, box)
                    near2 = any(_hand_near_box(h, box) for h in h2_b) or _pose_wrist_near_box(p2_b, box)
                    if near1 and not near2:
                        b1.append(box)
                    elif near2 and not near1:
                        b2.append(box)
                    else:
                        bx = (box.x1 + box.x2) * 0.5
                        if abs(bx - f1_b.center[0]) <= abs(bx - f2_b.center[0]):
                            b1.append(box)
                        else:
                            b2.append(box)
                if b1:
                    p1_objects[kind] = b1
                if b2:
                    p2_objects[kind] = b2
            else:
                p1_objects[kind] = list(boxes)
        p1_objects_held = {k: is_cup_held(v, hands_feat, pose_feat) for k, v in p1_objects.items()}

        eyes_closed_dur = self._update_eyes_closed("_eyes_closed_since", face_feat, now)

        # 5. Dynamic 6-7 motion tracker + Speech/Jaw-Motion rejection gate (Person 1)
        six_seven_score = self.motion_tracker.update(now, hands_feat, pose=pose_feat, face=face_feat)
        is_talking, jaw_std = self.speech_tracker.update(now, face_feat)

        # 6. Option 1 (EmotiEffLib) + Option 2 (LibreFace FACS AU) + Option 3 (Tongue ONNX) for Person 1
        p1_face_expr = self._update_face_expr(
            "_last_face_expr",
            "_bg_fx_fut",
            face_feat,
            bgr_frame,
            mp_bgr,
            force_check=force_face_expr_check,
            check_tongue_edge=True,
            cadence_mod=self.face_expr_every,
            cadence_rem=1,
        )

        # Optional Person 2 independent signals (only when max_people == 2 and 2 faces detected)
        extra_faces: list[FaceFeatures] = []
        extra_hands: list[HandFeatures] = []
        extra_poses: list[PoseFeatures] = []
        self._last_p2_signals = None
        if len(bundles) >= 2:
            f2, h2, p2, c2, ph2 = bundles[1]
            if f2 is not None:
                extra_faces = [f2]
            extra_hands = list(h2)
            if p2 is not None:
                extra_poses = [p2]
            held_cup2 = is_cup_held(c2, h2, p2)
            held_phone2 = is_cup_held(ph2, h2, p2)
            eyes_closed_dur2 = self._update_eyes_closed("_p2_eyes_closed_since", f2, now)
            six_seven_2 = self.p2_motion_tracker.update(now, h2, pose=p2, face=f2)
            talking_2, jaw_std_2 = self.p2_speech_tracker.update(now, f2)
            p2_face_expr = self._update_face_expr(
                "_last_face_expr_p2",
                "_bg_fx_p2_fut",
                f2,
                bgr_frame,
                mp_bgr,
                force_check=force_face_expr_check,
                check_tongue_edge=False,
                cadence_mod=max(2, self.face_expr_every),
                cadence_rem=0,
            )
            p2_objects_held = {k: is_cup_held(v, h2, p2) for k, v in p2_objects.items()}
            self._last_p2_signals = FrameSignals(
                face=f2,
                hands=h2,
                pose=p2,
                cups=c2,
                cup_is_held=held_cup2,
                phones=ph2,
                phone_is_held=held_phone2,
                objects=p2_objects,
                objects_held=p2_objects_held,
                six_seven_score=six_seven_2,
                eyes_closed_duration=eyes_closed_dur2,
                face_expr=p2_face_expr,
                is_talking=talking_2,
                jaw_held_open=talking_2 and self.p2_speech_tracker.held_after_opening(),
                jaw_motion_std=jaw_std_2,
                aspect_ratio=aspect_ratio,
                people_count=2,
            )
        else:
            self._p2_eyes_closed_since = None
            self._last_face_expr_p2 = None

        people_count = len(bundles) if (len(bundles) >= 2 or face_feat or hands_feat or pose_feat) else 0
        return FrameSignals(
            face=face_feat,
            hands=hands_feat,
            pose=pose_feat,
            cups=p1_cups,
            cup_is_held=held_cup,
            phones=p1_phones,
            phone_is_held=held_phone,
            objects=p1_objects,
            objects_held=p1_objects_held,
            six_seven_score=six_seven_score,
            eyes_closed_duration=eyes_closed_dur,
            face_expr=p1_face_expr,
            is_talking=is_talking,
            jaw_held_open=is_talking and self.speech_tracker.held_after_opening(),
            jaw_motion_std=jaw_std,
            aspect_ratio=aspect_ratio,
            extra_faces=extra_faces,
            extra_hands=extra_hands,
            extra_poses=extra_poses,
            people_count=people_count,
        )

    def _classify_one(self, signals: FrameSignals) -> tuple[str | None, float, str, list[tuple[str, float, str]], str]:
        raw_id: str | None = None
        raw_conf = 0.0
        raw_reason = tr("Waiting for a pose...")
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
                auto_id, auto_conf, auto_reason = None, 0.0, tr("Waiting for a pose...")
            raw_id, raw_conf, raw_reason, candidates = auto_id, auto_conf, auto_reason, auto_cands
            src = "auto"

        return raw_id, raw_conf, raw_reason, candidates, src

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
        raw_id, raw_conf, raw_reason, candidates, src = self._classify_one(signals)

        active_id, active_conf, active_reason, progress, active_src = self.smoother.update(
            now, raw_id, raw_conf, raw_reason, src
        )

        sec_id: str | None = None
        sec_raw_id: str | None = None
        sec_conf = 0.0
        sec_reason = ""
        sec_prog = 0.0
        sec_src = "auto"
        if self.max_people >= 2 and self._last_p2_signals is not None:
            r2_id, r2_conf, r2_reason, _, r2_src = self._classify_one(self._last_p2_signals)
            a2_id, a2_conf, a2_reason, a2_prog, a2_src = self.p2_smoother.update(
                now, r2_id, r2_conf, r2_reason, r2_src
            )
            sec_id = a2_id
            sec_raw_id = r2_id
            sec_conf = a2_conf if a2_id else r2_conf
            sec_reason = a2_reason if a2_id else r2_reason
            sec_prog = a2_prog
            sec_src = a2_src if a2_id else r2_src
        elif self.p2_smoother.active_id is not None:
            self.p2_smoother.update(now, None, 0.0, tr("Waiting for a pose..."), "auto")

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
            secondary_meme_id=sec_id,
            secondary_raw_meme_id=sec_raw_id,
            secondary_confidence=sec_conf,
            secondary_reason=sec_reason,
            secondary_hold_progress=sec_prog,
            secondary_source=sec_src,
            people_count=signals.people_count,
        )

    def close(self):
        self._bg_pool.shutdown(wait=True)
        self._pool.shutdown(wait=True)
        self.backend.close()
        self._release_landmarkers()
        self.hand_gesture_clf.close()
        self.cup_detector.close()

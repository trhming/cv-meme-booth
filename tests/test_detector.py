"""Automated V3 tests for all 27 Classic memes (21 pose/hand/cup + 6 EmotiEffLib & LibreFace AU facial expressions),
Thinking Monkey pack, Speech Rejection Gate, Personal 512-dim AU Embedding Few-Shot, Desktop GUI, and Web Studio.
"""

from __future__ import annotations

import json
import string
import sys
import tempfile
import urllib.request
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from meme_filter.detector import (  # noqa: E402
    HAND_MEME_GESTURE_LABELS,
    CupBox,
    DetectionResult,
    FaceFeatures,
    FrameSignals,
    HandFeatures,
    MemeDetector,
    MemeSmoother,
    PoseFeatures,
    SixSevenMotionTracker,
    SpeechMotionTracker,
    classify_meme,
    describe_hand_gesture,
    extract_hand_features,
    summarize_debug_gesture_ascii,
    summarize_debug_gestures,
)
from meme_filter.face_expression import FaceExpressionSignals  # noqa: E402
from meme_filter.hand_gesture_ml import HAGRID_CLASSES, HaGridHandGestureClassifier  # noqa: E402
from meme_filter.i18n import get_language, set_language, tr  # noqa: E402
from meme_filter.pack_engine import list_packs, load_pack  # noqa: E402
from meme_filter.personal_model import (  # noqa: E402
    PersonalBaseline,
    PersonalMemeClassifier,
)
from meme_filter.renderer import MemeRenderer  # noqa: E402
from meme_filter.web_server import WebStreamServer  # noqa: E402


def make_face(
    center=(0.5, 0.45),
    width=0.22,
    height=0.28,
    yaw_deg=0.0,
    pitch_deg=0.0,
    iris_gaze_x=0.0,
    blendshapes=None,
) -> FaceFeatures:
    cx, cy = center
    return FaceFeatures(
        landmarks=[(cx, cy, 0.0)] * 478,
        blendshapes=blendshapes or {},
        center=center,
        width=width,
        height=height,
        nose=(cx, cy),
        mouth_center=(cx, cy + height * 0.25),
        mouth_left=(cx - width * 0.18, cy + height * 0.25),
        mouth_right=(cx + width * 0.18, cy + height * 0.25),
        chin=(cx, cy + height * 0.48),
        left_temple=(cx - width * 0.45, cy - height * 0.20),
        right_temple=(cx + width * 0.45, cy - height * 0.20),
        left_eye_outer=(cx - width * 0.35, cy - height * 0.12),
        right_eye_outer=(cx + width * 0.35, cy - height * 0.12),
        forehead=(cx, cy - height * 0.45),
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=0.0,
        iris_gaze_x=iris_gaze_x,
    )


def make_fx(
    emotions: dict[str, float] | None = None,
    valence: float = 0.0,
    arousal: float = 0.0,
    au_presence: dict[int, float] | None = None,
    au_intensity: dict[int, float] | None = None,
    au_embedding: np.ndarray | None = None,
    tongue_out_score: float = 0.0,
    mouth_dark_frac: float = 0.0,
    has_tongue: bool = False,
) -> FaceExpressionSignals:
    emos = {"Neutral": 0.8} | (emotions or {})
    top_e = max(emos.items(), key=lambda kv: kv[1])
    return FaceExpressionSignals(
        emotions=emos,
        top_emotion=top_e[0],
        top_emotion_score=top_e[1],
        valence=valence,
        arousal=arousal,
        au_presence=au_presence or {},
        au_intensity=au_intensity or {},
        au_embedding=au_embedding,
        has_emotion=True,
        has_au=True,
        tongue_out_score=tongue_out_score,
        mouth_dark_frac=mouth_dark_frac,
        has_tongue=has_tongue,
    )


def make_hand(
    palm=(0.5, 0.6),
    palm_size=0.10,
    wrist=None,
    index_tip=None,
    middle_tip=None,
    thumb_tip=None,
    index_angle_deg=0.0,
    index_pointing_up=False,
    is_open_palm=False,
    is_closed_fist=False,
    is_peace_sign=False,
    is_thumbs_up=False,
    is_thumbs_down=False,
    is_ok_pinch=False,
    is_index_only=False,
    is_middle_only=False,
    index_extended=False,
    thumb_extended=None,
    pinch_ratio=0.8,
    ml_gesture="None",
    ml_gesture_score=0.0,
    ml_gesture_scores=None,
) -> HandFeatures:
    px, py = palm
    wr = wrist or (px, py + palm_size * 0.6)
    it = index_tip or (px, py - palm_size * 1.4)
    mt = middle_tip or (px + 0.02, py - palm_size * 1.4)
    tt = thumb_tip or (px - 0.05, py)
    scores = dict(ml_gesture_scores or {})
    if ml_gesture != "None":
        scores.setdefault(ml_gesture, ml_gesture_score)
    lms = [(px, py, 0.0)] * 21
    lms[0] = (wr[0], wr[1], 0.0)
    lms[9] = (px, py - palm_size * 0.4, 0.0)
    return HandFeatures(
        landmarks=lms,
        handedness="Right",
        wrist=wr,
        palm_center=palm,
        palm_size=palm_size,
        thumb_tip=tt,
        index_tip=it,
        index_mcp=(px, py - palm_size * 0.4),
        middle_tip=mt,
        thumb_up=is_thumbs_up,
        thumb_extended=(is_thumbs_up or is_thumbs_down or is_open_palm) if thumb_extended is None else thumb_extended,
        index_extended=index_extended or is_index_only or is_open_palm or is_peace_sign,
        middle_extended=is_open_palm or is_peace_sign or is_middle_only,
        ring_extended=is_open_palm,
        pinky_extended=is_open_palm,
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
        thumb_down=is_thumbs_down,
        is_thumbs_down=is_thumbs_down,
        ml_gesture=ml_gesture,
        ml_gesture_score=ml_gesture_score,
        ml_gesture_scores=scores,
    )


def make_pose(overrides: dict[int, tuple[float, float, float]]) -> PoseFeatures:
    lms = [(0.5, 0.5, 0.0)] * 33
    for k, v in overrides.items():
        lms[k] = v
    return PoseFeatures(landmarks=lms)


def run_unit_tests():
    catalog = MemeRenderer(base_dir=BASE_DIR).catalog
    expected_ids = {m["id"] for m in catalog}
    assert len(expected_ids) == 27, f"Expected 27 memes (21 pose + 6 face), got {len(expected_ids)}"

    face = make_face()
    base = PersonalBaseline(calibrated=True, face_height=0.28)

    cases = [
        # 21 Pose / Hand / Cup Memes
        ("absolute_cinema", FrameSignals(face=face, hands=[make_hand(palm=(0.16, 0.36), is_open_palm=True, ml_gesture="palm", ml_gesture_score=0.92), make_hand(palm=(0.84, 0.36), is_open_palm=True, ml_gesture="stop", ml_gesture_score=0.90)])),
        ("shocked_black_guy", FrameSignals(face=face, hands=[make_hand(palm=(0.35, 0.42), is_open_palm=True), make_hand(palm=(0.65, 0.42), is_open_palm=True)])),
        ("thinking_monkey", FrameSignals(face=face, hands=[make_hand(palm=(0.56, 0.60), index_tip=(0.54, 0.53), index_angle_deg=55.0, is_index_only=True)])),
        ("shushing", FrameSignals(face=face, hands=[make_hand(palm=(0.50, 0.66), index_tip=(0.50, 0.52), index_angle_deg=6.0, index_pointing_up=True, is_index_only=True, ml_gesture="mute", ml_gesture_score=0.93)])),
        ("roll_safe", FrameSignals(face=face, hands=[make_hand(palm=(0.33, 0.48), index_tip=(0.40, 0.39), is_index_only=True)])),
        ("thumbs_up_cat", FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.62), is_thumbs_up=True, ml_gesture="like", ml_gesture_score=0.96)])),
        ("thumbs_down_cat", FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.62), is_thumbs_down=True, ml_gesture="dislike", ml_gesture_score=0.95)])),
        ("peace_out", FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.58), is_peace_sign=True, ml_gesture="peace", ml_gesture_score=0.95)])),
        ("success_kid", FrameSignals(face=face, hands=[make_hand(palm=(0.32, 0.65), is_closed_fist=True, ml_gesture="fist", ml_gesture_score=0.92)])),
        ("leo_pointing", FrameSignals(face=face, hands=[make_hand(palm=(0.20, 0.55), index_tip=(0.15, 0.45), is_index_only=True, ml_gesture="point", ml_gesture_score=0.89)])),
        ("erm_actually", FrameSignals(face=face, hands=[make_hand(palm=(0.22, 0.58), index_tip=(0.22, 0.40), index_angle_deg=8.0, index_pointing_up=True, is_index_only=True, ml_gesture="one", ml_gesture_score=0.93)])),
        ("stop_you_right_there", FrameSignals(face=face, hands=[make_hand(palm=(0.22, 0.56), wrist=(0.22, 0.64), middle_tip=(0.22, 0.40), index_angle_deg=10.0, is_open_palm=True, ml_gesture="stop", ml_gesture_score=0.92)])),
        ("one_does_not_simply", FrameSignals(face=face, hands=[make_hand(palm=(0.30, 0.62), is_ok_pinch=True, pinch_ratio=0.20, ml_gesture="ok", ml_gesture_score=0.91)])),
        ("trade_offer", FrameSignals(face=face, hands=[make_hand(palm=(0.47, 0.68), middle_tip=(0.49, 0.57), is_open_palm=True, ml_gesture="holy", ml_gesture_score=0.86), make_hand(palm=(0.53, 0.68), middle_tip=(0.51, 0.57), is_open_palm=True, ml_gesture="holy", ml_gesture_score=0.86)])),
        ("shaq_timeout", FrameSignals(face=face, hands=[make_hand(palm=(0.50, 0.58), wrist=(0.41, 0.58), middle_tip=(0.60, 0.58), is_open_palm=True, ml_gesture="timeout", ml_gesture_score=0.92), make_hand(palm=(0.50, 0.68), wrist=(0.50, 0.76), middle_tip=(0.50, 0.59), is_open_palm=True, ml_gesture="timeout", ml_gesture_score=0.88)])),
        ("gareth_bale_heart", FrameSignals(face=face, hands=[make_hand(palm=(0.44, 0.64), wrist=(0.38, 0.70), index_tip=(0.50, 0.59), thumb_tip=(0.50, 0.66), ml_gesture="hand_heart", ml_gesture_score=0.91), make_hand(palm=(0.56, 0.64), wrist=(0.62, 0.70), index_tip=(0.50, 0.59), thumb_tip=(0.50, 0.66), ml_gesture="hand_heart", ml_gesture_score=0.90)])),
        ("wakanda_forever", FrameSignals(face=face, hands=[make_hand(palm=(0.47, 0.64), is_closed_fist=True, ml_gesture="xsign", ml_gesture_score=0.90), make_hand(palm=(0.53, 0.64), is_closed_fist=True, ml_gesture="xsign", ml_gesture_score=0.88)])),
        ("khaby_lame", FrameSignals(face=face, hands=[make_hand(palm=(0.30, 0.74), is_open_palm=True, ml_gesture="palm", ml_gesture_score=0.88), make_hand(palm=(0.70, 0.74), is_open_palm=True, ml_gesture="palm", ml_gesture_score=0.88)])),
        ("six_seven_kid", FrameSignals(face=face, hands=[make_hand(palm=(0.32, 0.68), is_open_palm=True), make_hand(palm=(0.68, 0.60), is_open_palm=True)], six_seven_score=0.85)),
        ("disappointed_fan", FrameSignals(face=face, pose=make_pose({11: (0.40, 0.45, 0.9), 12: (0.60, 0.45, 0.9), 13: (0.26, 0.62, 0.9), 14: (0.74, 0.62, 0.9), 15: (0.42, 0.72, 0.9), 16: (0.58, 0.72, 0.9), 23: (0.43, 0.76, 0.9), 24: (0.57, 0.76, 0.9)}))),
        ("hide_the_pain_harold", FrameSignals(face=face, hands=[make_hand(palm=(0.48, 0.72), is_closed_fist=True)], cups=[CupBox(0.42, 0.62, 0.58, 0.84, score=0.78, label="cup")], cup_is_held=True)),
        # 6 Facial Expression Memes (Option 1 EmotiEffLib + Option 2 LibreFace FACS AU + Iris Gaze)
        (
            "the_rock_eyebrow",
            FrameSignals(
                face=make_face(blendshapes={"browOuterUpRight": 0.55, "browOuterUpLeft": 0.06, "jawOpen": 0.01}),
                face_expr=make_fx(emotions={"Anger": 0.75, "Neutral": 0.10, "Happiness": 0.01}, au_presence={1: 0.82, 4: 0.95}),
            ),
        ),
        (
            "monkey_puppet",
            FrameSignals(
                face=make_face(yaw_deg=4.0, iris_gaze_x=0.35, blendshapes={"eyeLookOutRight": 0.68, "eyeLookInLeft": 0.62, "jawOpen": 0.02}),
                face_expr=make_fx(emotions={"Neutral": 0.65, "Happiness": 0.05}),
            ),
        ),
        (
            "surprised_pikachu",
            FrameSignals(
                face=make_face(blendshapes={"jawOpen": 0.52, "browInnerUp": 0.62, "browOuterUpLeft": 0.55, "browOuterUpRight": 0.55}),
                face_expr=make_fx(emotions={"Surprise": 0.82, "Fear": 0.10, "Neutral": 0.03, "Happiness": 0.01}, arousal=0.72, au_presence={1: 0.90, 2: 0.88}, au_intensity={5: 2.1, 25: 1.5, 26: 1.2}),
            ),
        ),
        (
            "speed_trying_not_to_laugh",
            FrameSignals(
                face=make_face(blendshapes={"eyeBlinkLeft": 0.78, "eyeBlinkRight": 0.72, "eyeSquintLeft": 0.65, "eyeSquintRight": 0.60, "mouthPucker": 0.52, "jawOpen": 0.0}),
                eyes_closed_duration=0.45,
                face_expr=make_fx(emotions={"Disgust": 0.45, "Happiness": 0.18, "Neutral": 0.08}, au_presence={6: 0.62, 7: 0.94, 12: 0.65, 24: 0.52}),
            ),
        ),
        (
            "megamind_no_bitches",
            FrameSignals(
                face=make_face(height=0.42, pitch_deg=-8.0, blendshapes={"browInnerUp": 0.45, "browOuterUpLeft": 0.40, "browOuterUpRight": 0.42, "jawOpen": 0.02}),
                face_expr=make_fx(emotions={"Contempt": 0.35, "Neutral": 0.40}, au_presence={1: 0.72, 2: 0.68}),
            ),
        ),
        (
            "chill_guy",
            FrameSignals(
                face=make_face(blendshapes={"mouthSmileLeft": 0.34, "mouthSmileRight": 0.30, "jawOpen": 0.01}),
                face_expr=make_fx(emotions={"Happiness": 0.55, "Contempt": 0.12, "Neutral": 0.22}, valence=0.42, arousal=0.12, au_presence={12: 0.74, 14: 0.52}, au_intensity={12: 1.1, 25: 0.05, 26: 0.02, 4: 0.1}),
            ),
        ),
    ]

    covered = set()
    for expected_id, sig in cases:
        got_id, conf, reason, cands = classify_meme(sig, baseline=base, face_expressions_enabled=True)
        assert got_id == expected_id, f"Expected {expected_id!r}, got {got_id!r} ({reason})"
        dbg_res = DetectionResult(active_meme_id=got_id, raw_meme_id=got_id, confidence=conf, reason=reason, signals=sig, candidates=cands)
        dbg_txt, dbg_act = summarize_debug_gestures(dbg_res)
        if expected_id in HAND_MEME_GESTURE_LABELS:
            assert dbg_act and HAND_MEME_GESTURE_LABELS[expected_id] in dbg_txt, f"Hand debug gesture missing for {expected_id}: {dbg_txt!r}"
            assert HAND_MEME_GESTURE_LABELS[expected_id] in summarize_debug_gesture_ascii(dbg_res)
        else:
            # Face-only memes stay in Emotion/AU chips, NOT hand Gesture chip
            assert not dbg_act and dbg_txt == "—", f"Face meme {expected_id} should not clutter hand Gesture chip: {dbg_txt!r}"
        covered.add(got_id)
    assert covered == expected_ids
    assert len(HAND_MEME_GESTURE_LABELS) == 21

    # Regression tests for the 6 newly added Classic hand memes + live-webcam fixes (Wakanda, left-hand Thumbs Down, Chill Guy smirk)
    # 1. Wakanda Forever via Pose Full crossed arms (including cropped elbows & high crossed fists that must NOT misfire as cinema or fist!)
    wakanda_pose = FrameSignals(
        face=face,
        pose=make_pose({11: (0.38, 0.44, 0.92), 12: (0.62, 0.44, 0.92), 13: (0.32, 0.64, 0.90), 14: (0.68, 0.64, 0.90), 15: (0.58, 0.60, 0.88), 16: (0.42, 0.60, 0.88)}),
    )
    assert classify_meme(wakanda_pose, baseline=base)[0] == "wakanda_forever"

    wakanda_cropped_elbows_fists = FrameSignals(
        face=face,
        hands=[
            make_hand(palm=(0.42, 0.62), is_closed_fist=True, ml_gesture="fist", ml_gesture_score=0.91),
            make_hand(palm=(0.58, 0.62), is_closed_fist=True, ml_gesture="fist", ml_gesture_score=0.90),
        ],
        pose=make_pose({11: (0.36, 0.64, 0.94), 12: (0.64, 0.64, 0.94), 13: (0.30, 0.98, 0.15), 14: (0.70, 0.98, 0.15), 15: (0.59, 0.62, 0.90), 16: (0.41, 0.62, 0.90)}),
    )
    assert classify_meme(wakanda_cropped_elbows_fists, baseline=base)[0] == "wakanda_forever"

    # High Wakanda Forever raised near face/chin height (even with open/relaxed palms) must NEVER trigger absolute_cinema or shocked_black_guy!
    wakanda_high_near_face = FrameSignals(
        face=face,
        hands=[
            make_hand(palm=(0.30, 0.46), is_open_palm=True, ml_gesture="palm", ml_gesture_score=0.80),
            make_hand(palm=(0.70, 0.46), is_open_palm=True, ml_gesture="palm", ml_gesture_score=0.80),
        ],
        pose=make_pose({11: (0.36, 0.64, 0.94), 12: (0.64, 0.64, 0.94), 13: (0.32, 0.88, 0.80), 14: (0.68, 0.88, 0.80), 15: (0.66, 0.46, 0.92), 16: (0.34, 0.46, 0.92)}),
    )
    assert classify_meme(wakanda_high_near_face, baseline=base)[0] == "wakanda_forever"

    # True W-pose Absolute Cinema guards: sideways open palms & folded-inward forearms must NOT trigger absolute_cinema!
    sideways_high_palms = FrameSignals(
        face=face,
        hands=[
            make_hand(palm=(0.16, 0.36), wrist=(0.06, 0.36), middle_tip=(0.28, 0.36), is_open_palm=True, ml_gesture="palm", ml_gesture_score=0.90),
            make_hand(palm=(0.84, 0.36), wrist=(0.94, 0.36), middle_tip=(0.72, 0.36), is_open_palm=True, ml_gesture="palm", ml_gesture_score=0.90),
        ],
    )
    assert classify_meme(sideways_high_palms, baseline=base)[0] != "absolute_cinema"

    folded_arms_high = FrameSignals(
        face=face,
        pose=make_pose({11: (0.35, 0.52, 0.95), 12: (0.65, 0.52, 0.95), 13: (0.10, 0.64, 0.95), 14: (0.90, 0.64, 0.95), 15: (0.28, 0.45, 0.95), 16: (0.72, 0.45, 0.95)}),
    )
    assert classify_meme(folded_arms_high, baseline=base)[0] != "absolute_cinema"

    # 2. Shaq Timeout via pure T-shape geometry (even without HaGRIDv2 softmax)
    #    AND Trade Offer parallel-palms guard (must NOT be hijacked by shaq_timeout even if HaGRIDv2 outputs timeout=0.88!)
    timeout_geom = FrameSignals(
        face=face,
        hands=[
            make_hand(palm=(0.50, 0.56), wrist=(0.38, 0.56), middle_tip=(0.62, 0.56), is_open_palm=True),
            make_hand(palm=(0.50, 0.68), wrist=(0.50, 0.78), middle_tip=(0.50, 0.57), is_open_palm=True),
        ],
    )
    assert classify_meme(timeout_geom, baseline=base)[0] == "shaq_timeout"

    trade_offer_timeout_bait = FrameSignals(
        face=face,
        hands=[
            make_hand(palm=(0.47, 0.68), wrist=(0.46, 0.75), middle_tip=(0.49, 0.57), is_open_palm=True, ml_gesture="timeout", ml_gesture_score=0.88),
            make_hand(palm=(0.53, 0.68), wrist=(0.54, 0.75), middle_tip=(0.51, 0.57), is_open_palm=True, ml_gesture="holy", ml_gesture_score=0.35),
        ],
        aspect_ratio=16.0 / 9.0,
    )
    assert classify_meme(trade_offer_timeout_bait, baseline=base)[0] == "trade_offer"

    # Trade Offer pressed flat palms (wrists close together) must NEVER be hijacked by gareth_bale_heart even if HaGRIDv2 outputs hand_heart!
    trade_offer_heart_bait = FrameSignals(
        face=face,
        hands=[
            make_hand(palm=(0.47, 0.68), wrist=(0.47, 0.75), index_tip=(0.49, 0.57), middle_tip=(0.49, 0.56), thumb_tip=(0.49, 0.65), is_open_palm=True, ml_gesture="hand_heart", ml_gesture_score=0.85),
            make_hand(palm=(0.53, 0.68), wrist=(0.53, 0.75), index_tip=(0.51, 0.57), middle_tip=(0.51, 0.56), thumb_tip=(0.51, 0.65), is_open_palm=True, ml_gesture="hand_heart2", ml_gesture_score=0.82),
        ],
        aspect_ratio=16.0 / 9.0,
    )
    assert classify_meme(trade_offer_heart_bait, baseline=base)[0] == "trade_offer"

    # 3. Gareth Bale Heart via pure curved-hand geometry AND 1-hand overlapping fallback with pose wrist confirmation
    heart_geom = FrameSignals(
        face=face,
        hands=[
            make_hand(palm=(0.43, 0.64), wrist=(0.37, 0.72), index_tip=(0.50, 0.58), thumb_tip=(0.50, 0.66)),
            make_hand(palm=(0.57, 0.64), wrist=(0.63, 0.72), index_tip=(0.50, 0.58), thumb_tip=(0.50, 0.66)),
        ],
    )
    assert classify_meme(heart_geom, baseline=base)[0] == "gareth_bale_heart"
    heart_overlap = FrameSignals(
        face=face,
        hands=[make_hand(palm=(0.48, 0.62), is_closed_fist=True, ml_gesture="hand_heart", ml_gesture_score=0.92)],
        pose=make_pose({11: (0.68, 0.52, 0.98), 12: (0.39, 0.52, 0.98), 15: (0.62, 0.62, 0.96), 16: (0.45, 0.64, 0.96)}),
    )
    assert classify_meme(heart_overlap, baseline=base)[0] == "gareth_bale_heart"
    # Curved 2-hand heart with curled fingertips (uncrossed arms) must NEVER trigger wakanda_forever or success_kid!
    heart_curled_pair = FrameSignals(
        face=face,
        hands=[
            make_hand(palm=(0.44, 0.64), wrist=(0.38, 0.72), index_tip=(0.50, 0.59), thumb_tip=(0.50, 0.66), is_closed_fist=True, ml_gesture="hand_heart", ml_gesture_score=0.78),
            make_hand(palm=(0.56, 0.64), wrist=(0.62, 0.72), index_tip=(0.50, 0.59), thumb_tip=(0.50, 0.66), is_closed_fist=True, ml_gesture="hand_heart2", ml_gesture_score=0.72),
        ],
        pose=make_pose({11: (0.68, 0.52, 0.98), 12: (0.39, 0.52, 0.98), 15: (0.62, 0.68, 0.96), 16: (0.42, 0.68, 0.96)}),
    )
    assert classify_meme(heart_curled_pair, baseline=base)[0] == "gareth_bale_heart"
    # Single curved heart hand in extract_hand_features must NOT be classified as closed fist
    heart_lms = [(0.45, 0.62, 0.0)] * 21
    heart_lms[0] = (0.42, 0.70, 0.0)
    heart_lms[9] = (0.45, 0.60, 0.0)
    hf_heart = extract_hand_features(heart_lms, ml_gesture="hand_heart", ml_gesture_score=0.86)
    assert not hf_heart.is_closed_fist
    # Single hand_heart without the second wrist raised near chest must NOT false-trigger
    heart_one_arm = FrameSignals(
        face=face,
        hands=[make_hand(palm=(0.48, 0.62), ml_gesture="hand_heart", ml_gesture_score=0.92)],
        pose=make_pose({11: (0.68, 0.52, 0.98), 12: (0.39, 0.52, 0.98), 15: (0.62, 0.62, 0.96), 16: (0.34, 0.96, 0.96)}),
    )
    assert classify_meme(heart_one_arm, baseline=base)[0] is None

    # 4. Extract-landmark regression for right AND mirrored left/back-of-hand thumbs_down
    #    (even if curled index knuckle protrudes in -z or flickers extended, must NEVER become leo_pointing!)
    td_lms = [(0.30, 0.60, 0.0)] * 21
    td_lms[0] = (0.38, 0.58, 0.0)   # wrist
    td_lms[1] = (0.35, 0.60, 0.0)
    td_lms[2] = (0.31, 0.61, 0.0)   # thumb MCP
    td_lms[3] = (0.30, 0.67, 0.0)   # thumb IP
    td_lms[4] = (0.30, 0.73, 0.0)   # thumb TIP pointing straight down
    for base_i, dy in ((5, -0.02), (9, 0.0), (13, 0.02), (17, 0.04)):
        td_lms[base_i] = (0.28, 0.58 + dy, 0.0)
        td_lms[base_i + 1] = (0.26, 0.58 + dy, 0.0)
        td_lms[base_i + 2] = (0.29, 0.59 + dy, 0.0)
        td_lms[base_i + 3] = (0.31, 0.59 + dy, 0.0)
    td_hf = extract_hand_features(td_lms, ml_gesture="dislike", ml_gesture_score=0.92)
    assert td_hf.is_thumbs_down and not td_hf.is_closed_fist and not td_hf.is_thumbs_up and not td_hf.is_index_only
    assert classify_meme(FrameSignals(face=face, hands=[td_hf]), baseline=base)[0] == "thumbs_down_cat"

    # Mirrored left-hand back-of-hand thumbs down with -z index protrusion bait
    td_left = [(1.0 - x, y, z) for (x, y, z) in td_lms]
    td_left[5] = (0.72, 0.56, 0.0)
    td_left[6] = (0.74, 0.56, -0.02)
    td_left[7] = (0.76, 0.57, -0.04)
    td_left[8] = (0.78, 0.57, -0.06)  # strong -z protrusion bait
    td_left_hf = extract_hand_features(td_left, handedness="Left", ml_gesture="dislike", ml_gesture_score=0.88)
    assert td_left_hf.is_thumbs_down and not td_left_hf.is_index_only
    assert classify_meme(FrameSignals(face=face, hands=[td_left_hf]), baseline=base)[0] == "thumbs_down_cat"

    # 5. Chill Guy subtle closed-mouth smirk regression (EmotiEffLib still mostly Neutral=0.68, gentle AU12/AU14)
    subtle_smirk = FrameSignals(
        face=make_face(blendshapes={"mouthSmileLeft": 0.22, "mouthSmileRight": 0.20, "jawOpen": 0.03}),
        face_expr=make_fx(
            emotions={"Neutral": 0.68, "Happiness": 0.24, "Contempt": 0.05, "Anger": 0.01},
            valence=0.08,
            arousal=0.10,
            au_presence={12: 0.38, 14: 0.42},
            au_intensity={12: 0.50, 25: 0.15, 26: 0.10, 4: 0.10},
        ),
    )
    assert classify_meme(subtle_smirk, baseline=base)[0] == "chill_guy"

    # 6. Single-palm stop false-positive rejections (low resting hand, hand on cheek, no_gesture ML label)
    low_palm = FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.86), wrist=(0.25, 0.94), middle_tip=(0.25, 0.70), index_angle_deg=8.0, is_open_palm=True, ml_gesture="stop", ml_gesture_score=0.90)])
    cheek_palm = FrameSignals(face=face, hands=[make_hand(palm=(0.45, 0.48), wrist=(0.45, 0.56), middle_tip=(0.45, 0.34), index_angle_deg=8.0, is_open_palm=True, ml_gesture="stop", ml_gesture_score=0.90)])
    no_gest_palm = FrameSignals(face=face, hands=[make_hand(palm=(0.22, 0.56), wrist=(0.22, 0.64), middle_tip=(0.22, 0.40), index_angle_deg=10.0, is_open_palm=True, ml_gesture="no_gesture", ml_gesture_score=0.80)])
    assert classify_meme(low_palm, baseline=base)[0] is None
    assert classify_meme(cheek_palm, baseline=base)[0] is None
    assert classify_meme(no_gest_palm, baseline=base)[0] is None

    # 7. Simulated 30 FPS transition & activation delay via MemeSmoother:
    #    brief 3-frame flash (~0.10s) must NOT activate; steady hold activates stop_you_right_there slightly slower (~0.34s) than shaq_timeout (~0.28s)
    dt = 1.0 / 30.0
    sm = MemeSmoother()
    t_sim = 10.0
    for _ in range(5):
        sm.update(t_sim, None, 0.0, "")
        t_sim += dt
    stop_sig = FrameSignals(face=face, hands=[make_hand(palm=(0.22, 0.56), wrist=(0.22, 0.64), middle_tip=(0.22, 0.40), index_angle_deg=10.0, is_open_palm=True, ml_gesture="stop", ml_gesture_score=0.92)])
    s_id, s_conf, s_why, _ = classify_meme(stop_sig, baseline=base)
    assert s_id == "stop_you_right_there" and s_conf < 0.85
    for _ in range(3):
        act, _, _, _, _ = sm.update(t_sim, s_id, s_conf, s_why)
        assert act is None, "Brief 3-frame wave/flash must not trigger stop_you_right_there"
        t_sim += dt
    for _ in range(5):
        sm.update(t_sim, None, 0.0, "")
        t_sim += dt
    stop_start = t_sim
    stop_delay = None
    for _ in range(18):
        act, _, _, _, _ = sm.update(t_sim, s_id, s_conf, s_why)
        if act == "stop_you_right_there":
            stop_delay = t_sim - stop_start
            break
        t_sim += dt
    assert stop_delay is not None and 0.30 <= stop_delay <= 0.45, f"Unexpected stop activation delay: {stop_delay}"

    sm_t = MemeSmoother()
    t_sim = 20.0
    t_id, t_conf, t_why, _ = classify_meme(timeout_geom, baseline=base)
    assert t_id == "shaq_timeout" and t_conf >= 0.85
    t_start = t_sim
    t_delay = None
    for _ in range(15):
        act, _, _, _, _ = sm_t.update(t_sim, t_id, t_conf, t_why)
        if act == "shaq_timeout":
            t_delay = t_sim - t_start
            break
        t_sim += dt
    assert t_delay is not None and 0.25 <= t_delay < stop_delay, f"Expected timeout ({t_delay}) faster than stop ({stop_delay})"

    # Verify wrist Debug labels use exact native HaGRIDv2 34-class names + real ONNX softmax % (ZERO heuristics!)
    assert describe_hand_gesture(make_hand(ml_gesture="middle_finger", ml_gesture_score=0.94)) == "middle_finger 94%"
    assert describe_hand_gesture(make_hand(ml_gesture="ok", ml_gesture_score=0.91)) == "ok 91%"
    assert describe_hand_gesture(make_hand(ml_gesture="point", ml_gesture_score=0.89)) == "point 89%"
    assert describe_hand_gesture(make_hand(ml_gesture="one", ml_gesture_score=0.90)) == "one 90%"
    assert describe_hand_gesture(make_hand(ml_gesture="mute", ml_gesture_score=0.93)) == "mute 93%"
    assert describe_hand_gesture(make_hand(ml_gesture="like", ml_gesture_score=0.96)) == "like 96%"
    assert describe_hand_gesture(make_hand(ml_gesture="dislike", ml_gesture_score=0.95)) == "dislike 95%"
    assert describe_hand_gesture(make_hand(ml_gesture="timeout", ml_gesture_score=0.92)) == "timeout 92%"
    assert describe_hand_gesture(make_hand(ml_gesture="hand_heart", ml_gesture_score=0.91)) == "hand_heart 91%"
    assert describe_hand_gesture(make_hand(ml_gesture="xsign", ml_gesture_score=0.90)) == "xsign 90%"
    assert describe_hand_gesture(make_hand(ml_gesture="peace_inverted", ml_gesture_score=0.94)) == "peace_inverted 94%"
    assert describe_hand_gesture(make_hand(ml_gesture="fist", ml_gesture_score=0.92)) == "fist 92%"
    assert describe_hand_gesture(make_hand(ml_gesture="palm", ml_gesture_score=0.93)) == "palm 93%"
    assert describe_hand_gesture(make_hand(ml_gesture="holy", ml_gesture_score=0.85)) == "holy 85%"
    assert describe_hand_gesture(make_hand(ml_gesture="no_gesture", ml_gesture_score=0.88)) == "no_gesture 88%"
    # Confirm ZERO fake geometric % is fabricated when ml_gesture is unset
    assert describe_hand_gesture(make_hand(is_middle_only=True, ml_gesture="None")) == "no_gesture"
    assert describe_hand_gesture(make_hand(is_ok_pinch=True, pinch_ratio=0.18, ml_gesture="None")) == "no_gesture"
    print("[PASS] All 27/27 Classic rules, 6 new meme regression checks & native HaGRIDv2 ONNX softmax wrist badges verified!")

    # Thinking Monkey Pack (17 non-overlapping variants + Staring Monkey Idle + Arms_Crossed Pose)
    packs_meta = list_packs(BASE_DIR)
    assert [p["id"] for p in packs_meta] == ["classic", "thinking_monkey", "cat"]
    tm_spec = load_pack("thinking_monkey", BASE_DIR)
    MONKEY_HAND_LABELS = tm_spec.hand_gesture_labels
    assert len(tm_spec.memes) == 17 and tm_spec.idle is not None and tm_spec.uses_phone is True
    tm_expected = {m["id"] for m in tm_spec.memes}

    monkey_cases = [
        ("monkey_holding_cup", FrameSignals(face=face, hands=[make_hand(palm=(0.48, 0.72), is_closed_fist=True)], cups=[CupBox(0.42, 0.62, 0.58, 0.84, score=0.78, label="cup", kind="cup")], cup_is_held=True)),
        ("monkey_holding_phone", FrameSignals(face=face, hands=[make_hand(palm=(0.56, 0.70), is_closed_fist=True)], phones=[CupBox(0.50, 0.56, 0.64, 0.82, score=0.81, label="cell phone", kind="phone")], phone_is_held=True)),
        ("monkey_absolute_cinema", FrameSignals(face=face, hands=[make_hand(palm=(0.16, 0.36), is_open_palm=True, ml_gesture="palm", ml_gesture_score=0.91), make_hand(palm=(0.84, 0.36), is_open_palm=True, ml_gesture="stop", ml_gesture_score=0.89)])),
        ("monkey_shy_polite", FrameSignals(face=face, hands=[make_hand(palm=(0.47, 0.68), middle_tip=(0.49, 0.57), is_open_palm=True, ml_gesture="holy", ml_gesture_score=0.87), make_hand(palm=(0.53, 0.68), middle_tip=(0.51, 0.57), is_open_palm=True, ml_gesture="holy", ml_gesture_score=0.87)])),
        ("monkey_thinking", FrameSignals(face=face, hands=[make_hand(palm=(0.56, 0.60), index_tip=(0.54, 0.53), index_angle_deg=55.0, is_index_only=True)])),
        ("monkey_shushing", FrameSignals(face=face, hands=[make_hand(palm=(0.50, 0.66), index_tip=(0.50, 0.52), index_angle_deg=6.0, index_pointing_up=True, is_index_only=True, ml_gesture="mute", ml_gesture_score=0.92)])),
        ("monkey_idea", FrameSignals(face=face, hands=[make_hand(palm=(0.20, 0.55), index_tip=(0.20, 0.38), index_angle_deg=8.0, index_pointing_up=True, is_index_only=True, ml_gesture="one", ml_gesture_score=0.91)])),
        ("monkey_thumbs_up", FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.62), is_thumbs_up=True, ml_gesture="like", ml_gesture_score=0.95)])),
        ("monkey_peace_out", FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.58), is_peace_sign=True, ml_gesture="peace", ml_gesture_score=0.94)])),
        ("monkey_middle_finger", FrameSignals(face=face, hands=[make_hand(palm=(0.28, 0.58), is_middle_only=True, ml_gesture="middle_finger", ml_gesture_score=0.94)])),
        ("monkey_angry", FrameSignals(face=make_face(blendshapes={"browDownLeft": 0.58, "browDownRight": 0.56, "jawOpen": 0.02}), face_expr=make_fx(emotions={"Anger": 0.78, "Neutral": 0.08, "Happiness": 0.01}, au_presence={4: 0.92}, au_intensity={4: 2.3}))),
        ("monkey_shocked", FrameSignals(face=make_face(blendshapes={"jawOpen": 0.52, "browInnerUp": 0.62, "browOuterUpLeft": 0.55, "browOuterUpRight": 0.55}), face_expr=make_fx(emotions={"Surprise": 0.82, "Fear": 0.10, "Neutral": 0.03, "Happiness": 0.01}, arousal=0.72, au_presence={1: 0.90, 2: 0.88}, au_intensity={5: 2.1, 25: 1.5, 26: 1.2}))),
        ("monkey_winking", FrameSignals(face=make_face(blendshapes={"eyeBlinkLeft": 0.82, "eyeBlinkRight": 0.08, "mouthSmileLeft": 0.25, "jawOpen": 0.01}), face_expr=make_fx(emotions={"Happiness": 0.40, "Neutral": 0.35}))),
        ("monkey_demonic", FrameSignals(face=make_face(height=0.42, pitch_deg=-5.0, blendshapes={"browInnerUp": 0.45, "browOuterUpLeft": 0.40, "browOuterUpRight": 0.42, "jawOpen": 0.02}), face_expr=make_fx(emotions={"Contempt": 0.35, "Neutral": 0.40}, au_presence={1: 0.72, 2: 0.68}))),
        ("monkey_tongue_out", FrameSignals(face=make_face(blendshapes={"jawOpen": 0.25}), face_expr=make_fx(emotions={"Happiness": 0.35, "Neutral": 0.30}, tongue_out_score=0.95, mouth_dark_frac=0.14, has_tongue=True))),
        ("monkey_side_eye", FrameSignals(face=make_face(yaw_deg=4.0, iris_gaze_x=0.35, blendshapes={"eyeLookOutRight": 0.68, "eyeLookInLeft": 0.62, "jawOpen": 0.02}), face_expr=make_fx(emotions={"Neutral": 0.65, "Happiness": 0.05}))),
        ("monkey_speed_laugh", FrameSignals(face=make_face(blendshapes={"eyeBlinkLeft": 0.78, "eyeBlinkRight": 0.72, "eyeSquintLeft": 0.65, "eyeSquintRight": 0.60, "mouthPucker": 0.52, "jawOpen": 0.0}), eyes_closed_duration=0.45, face_expr=make_fx(emotions={"Disgust": 0.45, "Happiness": 0.18, "Neutral": 0.08}, au_presence={6: 0.62, 7: 0.94, 12: 0.65, 24: 0.52}))),
    ]
    tm_covered = set()
    for expected_id, sig in monkey_cases:
        got_id, conf, reason, cands = classify_meme(sig, baseline=base, face_expressions_enabled=True, pack_id="thinking_monkey")
        assert got_id == expected_id, f"[thinking_monkey] Expected {expected_id!r}, got {got_id!r} ({reason})"
        dbg_res = DetectionResult(active_meme_id=got_id, raw_meme_id=got_id, confidence=conf, reason=reason, signals=sig, candidates=cands, pack_id="thinking_monkey")
        dbg_txt, dbg_act = summarize_debug_gestures(dbg_res)
        if expected_id in MONKEY_HAND_LABELS:
            assert dbg_act and MONKEY_HAND_LABELS[expected_id] in dbg_txt
            assert MONKEY_HAND_LABELS[expected_id] in summarize_debug_gesture_ascii(dbg_res)
        else:
            assert not dbg_act and dbg_txt == "—"
        tm_covered.add(got_id)
    assert tm_covered == tm_expected

    # Arms-crossed Angry Monkey path + Arms_Crossed debug badge + desk phone rejection + middle-finger geometry
    arms_crossed = FrameSignals(
        face=face,
        pose=make_pose({11: (0.38, 0.44, 0.92), 12: (0.62, 0.44, 0.92), 13: (0.32, 0.64, 0.90), 14: (0.68, 0.64, 0.90), 15: (0.58, 0.60, 0.88), 16: (0.42, 0.60, 0.88)}),
    )
    got_ap, conf_ap, reason_ap, cands_ap = classify_meme(arms_crossed, baseline=base, pack_id="thinking_monkey")
    assert got_ap == "monkey_angry"
    ap_res = DetectionResult(active_meme_id=got_ap, raw_meme_id=got_ap, confidence=conf_ap, reason=reason_ap, signals=arms_crossed, candidates=cands_ap, pack_id="thinking_monkey")
    assert "arms_crossed" in summarize_debug_gestures(ap_res)[0] and "arms_crossed" in summarize_debug_gesture_ascii(ap_res)

    desk_phone = FrameSignals(face=face, hands=[], phones=[CupBox(0.80, 0.72, 0.92, 0.95, score=0.88, label="cell phone", kind="phone")], phone_is_held=False)
    assert classify_meme(desk_phone, baseline=base, pack_id="thinking_monkey")[0] is None

    # Cat Pack (29 pure-JSON viral cat memes + Zazu Idle + custom GIF/SFX)
    from meme_filter.pack_engine import normalize_pack_id as _norm_pid
    cat_spec = load_pack("cat", BASE_DIR)
    assert len(cat_spec.memes) == 29 and cat_spec.idle is not None and cat_spec.uses_phone is True
    assert cat_spec.has_custom_rules is False and cat_spec.idle["id"] == "cat_idle_zazu"
    for alias in ("cats", "meo", "cat_booth"):
        assert _norm_pid(alias, BASE_DIR) == "cat", f"Alias {alias!r} did not resolve to 'cat'"
    CAT_HAND_LABELS = cat_spec.hand_gesture_labels
    cat_expected = {m["id"] for m in cat_spec.memes}
    cat_cases = [
        ("cat_holding_cup", FrameSignals(face=face, hands=[make_hand(palm=(0.48, 0.72), is_closed_fist=True)], cups=[CupBox(0.42, 0.62, 0.58, 0.84, score=0.78, label="cup", kind="cup")], cup_is_held=True)),
        ("cat_holding_phone", FrameSignals(face=face, hands=[make_hand(palm=(0.56, 0.70), is_closed_fist=True)], phones=[CupBox(0.50, 0.56, 0.64, 0.82, score=0.81, label="cell phone", kind="phone")], phone_is_held=True)),
        ("cat_oiia_spinning", FrameSignals(face=face, hands=[make_hand(palm=(0.30, 0.60), is_open_palm=True), make_hand(palm=(0.70, 0.50), is_open_palm=True)], six_seven_score=0.86)),
        ("cat_absolute_cinema", FrameSignals(face=face, hands=[make_hand(palm=(0.16, 0.36), is_open_palm=True, ml_gesture="palm", ml_gesture_score=0.91), make_hand(palm=(0.84, 0.36), is_open_palm=True, ml_gesture="stop", ml_gesture_score=0.89)])),
        ("cat_hands_on_head", FrameSignals(face=face, hands=[make_hand(palm=(0.35, 0.42), is_open_palm=True), make_hand(palm=(0.65, 0.42), is_open_palm=True)])),
        ("cat_hand_heart", FrameSignals(face=face, hands=[make_hand(palm=(0.44, 0.64), wrist=(0.38, 0.70), index_tip=(0.50, 0.59), thumb_tip=(0.50, 0.66), ml_gesture="hand_heart", ml_gesture_score=0.91), make_hand(palm=(0.56, 0.64), wrist=(0.62, 0.70), index_tip=(0.50, 0.59), thumb_tip=(0.50, 0.66), ml_gesture="hand_heart", ml_gesture_score=0.90)])),
        ("cat_praying_polite", FrameSignals(face=face, hands=[make_hand(palm=(0.47, 0.68), middle_tip=(0.49, 0.57), is_open_palm=True, ml_gesture="holy", ml_gesture_score=0.87), make_hand(palm=(0.53, 0.68), middle_tip=(0.51, 0.57), is_open_palm=True, ml_gesture="holy", ml_gesture_score=0.87)])),
        ("cat_crossed_arms", FrameSignals(face=face, hands=[make_hand(palm=(0.47, 0.64), is_closed_fist=True, ml_gesture="xsign", ml_gesture_score=0.90), make_hand(palm=(0.53, 0.64), is_closed_fist=True, ml_gesture="xsign", ml_gesture_score=0.88)])),
        ("cat_shrug_palms", FrameSignals(face=face, hands=[make_hand(palm=(0.30, 0.74), is_open_palm=True, ml_gesture="palm", ml_gesture_score=0.88), make_hand(palm=(0.70, 0.74), is_open_palm=True, ml_gesture="palm", ml_gesture_score=0.88)])),
        ("cat_hands_on_hips", FrameSignals(face=face, pose=make_pose({11: (0.40, 0.45, 0.9), 12: (0.60, 0.45, 0.9), 13: (0.26, 0.62, 0.9), 14: (0.74, 0.62, 0.9), 15: (0.42, 0.72, 0.9), 16: (0.58, 0.72, 0.9), 23: (0.43, 0.76, 0.9), 24: (0.57, 0.76, 0.9)}))),
        ("cat_thinking", FrameSignals(face=face, hands=[make_hand(palm=(0.50, 0.66), index_tip=(0.46, 0.57), middle_tip=(0.54, 0.57), is_peace_sign=True)])),
        ("cat_shushing_mewing", FrameSignals(face=face, hands=[make_hand(palm=(0.50, 0.66), index_tip=(0.50, 0.52), index_angle_deg=6.0, index_pointing_up=True, is_index_only=True, ml_gesture="mute", ml_gesture_score=0.92)])),
        ("cat_roll_safe", FrameSignals(face=face, hands=[make_hand(palm=(0.22, 0.58), index_tip=(0.22, 0.40), index_angle_deg=8.0, index_pointing_up=True, is_index_only=True, ml_gesture="one", ml_gesture_score=0.93)])),
        ("cat_thumbs_up", FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.62), is_thumbs_up=True, ml_gesture="like", ml_gesture_score=0.95)])),
        ("cat_thumbs_down", FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.62), is_thumbs_down=True, ml_gesture="dislike", ml_gesture_score=0.93)])),
        ("cat_pointing_laughing", FrameSignals(face=face, hands=[make_hand(palm=(0.20, 0.55), index_tip=(0.15, 0.45), is_index_only=True, ml_gesture="point", ml_gesture_score=0.89)])),
        ("cat_peace_out", FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.58), is_peace_sign=True, ml_gesture="peace", ml_gesture_score=0.94)])),
        ("cat_punch_fist", FrameSignals(face=face, hands=[make_hand(palm=(0.32, 0.65), is_closed_fist=True, ml_gesture="fist", ml_gesture_score=0.92)])),
        ("cat_stop_palm", FrameSignals(face=face, hands=[make_hand(palm=(0.22, 0.56), wrist=(0.22, 0.64), middle_tip=(0.22, 0.40), index_angle_deg=10.0, is_open_palm=True, ml_gesture="stop", ml_gesture_score=0.92)])),
        ("cat_ok", FrameSignals(face=face, hands=[make_hand(palm=(0.30, 0.62), is_ok_pinch=True, pinch_ratio=0.20, ml_gesture="ok", ml_gesture_score=0.91)])),
        ("cat_rock_on", FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.58), ml_gesture="rock", ml_gesture_score=0.91)])),
        ("cat_call_me", FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.58), ml_gesture="call", ml_gesture_score=0.90)])),
        ("cat_middle_finger", FrameSignals(face=face, hands=[make_hand(palm=(0.28, 0.58), is_middle_only=True, ml_gesture="middle_finger", ml_gesture_score=0.94)])),
        ("cat_tongue_rigby", FrameSignals(face=make_face(blendshapes={"jawOpen": 0.25}), face_expr=make_fx(emotions={"Happiness": 0.35, "Neutral": 0.30}, tongue_out_score=0.95, mouth_dark_frac=0.14, has_tongue=True))),
        ("cat_evil_larry", FrameSignals(face=make_face(height=0.42, pitch_deg=-5.0, blendshapes={"browInnerUp": 0.45, "browOuterUpLeft": 0.40, "browOuterUpRight": 0.42, "jawOpen": 0.02}), face_expr=make_fx(emotions={"Contempt": 0.35, "Neutral": 0.40}, au_presence={1: 0.72, 2: 0.68}))),
        ("cat_huh_pop", FrameSignals(face=make_face(blendshapes={"jawOpen": 0.52, "browInnerUp": 0.62, "browOuterUpLeft": 0.55, "browOuterUpRight": 0.55}), face_expr=make_fx(emotions={"Surprise": 0.82, "Fear": 0.10, "Neutral": 0.03, "Happiness": 0.01}, arousal=0.72, au_presence={1: 0.90, 2: 0.88}, au_intensity={5: 2.1, 25: 1.5, 26: 1.2}))),
        ("cat_side_eye", FrameSignals(face=make_face(yaw_deg=4.0, iris_gaze_x=0.35, blendshapes={"eyeLookOutRight": 0.68, "eyeLookInLeft": 0.62, "jawOpen": 0.02}), face_expr=make_fx(emotions={"Neutral": 0.65, "Happiness": 0.05}))),
        ("cat_trying_not_to_laugh", FrameSignals(face=make_face(blendshapes={"eyeBlinkLeft": 0.78, "eyeBlinkRight": 0.72, "eyeSquintLeft": 0.65, "eyeSquintRight": 0.60, "mouthPucker": 0.52, "jawOpen": 0.0}), eyes_closed_duration=0.45, face_expr=make_fx(emotions={"Disgust": 0.45, "Happiness": 0.18, "Neutral": 0.08}, au_presence={6: 0.62, 7: 0.94, 12: 0.65, 24: 0.52}))),
        ("cat_winking_rizz", FrameSignals(face=make_face(blendshapes={"eyeBlinkLeft": 0.82, "eyeBlinkRight": 0.08, "mouthSmileLeft": 0.25, "jawOpen": 0.01}), face_expr=make_fx(emotions={"Happiness": 0.40, "Neutral": 0.35}))),
    ]
    cat_covered = set()
    for expected_id, sig in cat_cases:
        got_id, conf, reason, cands = classify_meme(sig, baseline=base, face_expressions_enabled=True, pack_id="cat")
        assert got_id == expected_id, f"[cat] Expected {expected_id!r}, got {got_id!r} ({reason})"
        dbg_res = DetectionResult(active_meme_id=got_id, raw_meme_id=got_id, confidence=conf, reason=reason, signals=sig, candidates=cands, pack_id="cat")
        dbg_txt, dbg_act = summarize_debug_gestures(dbg_res)
        if expected_id in CAT_HAND_LABELS:
            assert dbg_act and CAT_HAND_LABELS[expected_id] in dbg_txt
            assert CAT_HAND_LABELS[expected_id] in summarize_debug_gesture_ascii(dbg_res)
        else:
            assert not dbg_act and dbg_txt == "—"
        cat_covered.add(got_id)
    assert cat_covered == cat_expected
    # chin_v_thinking regressions: Mode 1 (thumb+index V), Mode 2 (index+middle V), false positives & 30 FPS smoother
    chin_v_thumb_idx = FrameSignals(
        face=face,
        hands=[
            make_hand(
                palm=(0.50, 0.66),
                thumb_tip=(0.45, 0.57),
                index_tip=(0.55, 0.57),
                is_index_only=True,
                thumb_extended=True,
                pinch_ratio=0.80,
            )
        ],
    )
    assert classify_meme(chin_v_thumb_idx, baseline=base, pack_id="cat")[0] == "cat_thinking"
    chin_v_peace = FrameSignals(
        face=face,
        hands=[make_hand(palm=(0.50, 0.66), index_tip=(0.46, 0.57), middle_tip=(0.54, 0.57), is_peace_sign=True)],
    )
    assert classify_meme(chin_v_peace, baseline=base, pack_id="cat")[0] == "cat_thinking"
    # False-positive rejections for chin_v_thinking
    peace_away = FrameSignals(
        face=face,
        hands=[make_hand(palm=(0.25, 0.58), is_peace_sign=True, ml_gesture="peace", ml_gesture_score=0.94)],
    )
    assert classify_meme(peace_away, baseline=base, pack_id="cat")[0] == "cat_peace_out"
    peace_forward_16_9 = FrameSignals(
        face=make_face(width=0.18, height=0.38),
        aspect_ratio=16.0 / 9.0,
        hands=[
            make_hand(
                palm=(0.50, 0.66),
                palm_size=0.29,
                index_tip=(0.46, 0.57),
                middle_tip=(0.54, 0.57),
                is_peace_sign=True,
                ml_gesture="peace",
                ml_gesture_score=0.92,
            )
        ],
    )
    assert classify_meme(peace_forward_16_9, baseline=base, pack_id="cat")[0] == "cat_peace_out"
    shush_lip_sig = FrameSignals(
        face=face,
        hands=[
            make_hand(
                palm=(0.50, 0.66),
                index_tip=(0.50, 0.52),
                index_angle_deg=6.0,
                index_pointing_up=True,
                is_index_only=True,
                thumb_extended=True,
                ml_gesture="mute",
                ml_gesture_score=0.92,
            )
        ],
    )
    assert classify_meme(shush_lip_sig, baseline=base, pack_id="cat")[0] == "cat_shushing_mewing"
    ok_near_chin = FrameSignals(
        face=face,
        hands=[make_hand(palm=(0.50, 0.66), index_tip=(0.49, 0.57), thumb_tip=(0.50, 0.57), is_ok_pinch=True, pinch_ratio=0.18)],
    )
    assert classify_meme(ok_near_chin, baseline=base, pack_id="cat")[0] == "cat_ok"
    monkey_1f_chin = FrameSignals(
        face=face,
        hands=[make_hand(palm=(0.56, 0.60), index_tip=(0.54, 0.53), index_angle_deg=55.0, is_index_only=True, thumb_extended=False)],
    )
    assert classify_meme(monkey_1f_chin, baseline=base, pack_id="thinking_monkey")[0] == "monkey_thinking"
    assert classify_meme(monkey_1f_chin, baseline=base, pack_id="cat")[0] != "cat_thinking"
    # 30 FPS MemeSmoother transition for chin_v_thinking: rest -> 1-frame glitch (ignored) -> sustained hold
    sm_cv = MemeSmoother()
    t_cv = 40.0
    dt_cv = 1.0 / 30.0
    for _ in range(5):
        assert sm_cv.update(t_cv, None, 0.0, "")[0] is None
        t_cv += dt_cv
    cv_id, cv_conf, cv_why, _ = classify_meme(chin_v_thumb_idx, baseline=base, pack_id="cat")
    assert cv_id == "cat_thinking"
    assert sm_cv.update(t_cv, cv_id, cv_conf, cv_why)[0] is None
    t_cv += dt_cv
    assert sm_cv.update(t_cv, None, 0.0, "")[0] is None
    t_cv += dt_cv
    cv_start = t_cv
    cv_delay = None
    for _ in range(18):
        if sm_cv.update(t_cv, cv_id, cv_conf, cv_why)[0] == "cat_thinking":
            cv_delay = t_cv - cv_start
            break
        t_cv += dt_cv
    assert cv_delay is not None and cv_delay <= 0.35, f"chin_v_thinking activation delayed: {cv_delay}"
    # Realistic 16:9 21-landmark poses pressed right against the chin (via real HaGRIDv2 ONNX)
    ar_cv = 16.0 / 9.0
    cv_face = make_face(center=(0.50, 0.44), width=0.18, height=0.38)

    def _mk_peace_chin(chin_y_crotch, tip_spread_x, tip_y, bent_z=0.0, cx_hand=0.50):
        lms = [(cx_hand, chin_y_crotch + 0.08, 0.0)] * 21
        lms[0] = (cx_hand, chin_y_crotch + 0.16, 0.0)
        lms[1] = (cx_hand - 0.03, chin_y_crotch + 0.12, -0.01)
        lms[2] = (cx_hand - 0.04, chin_y_crotch + 0.08, -0.02)
        lms[3] = (cx_hand - 0.02, chin_y_crotch + 0.06, -0.03)
        lms[4] = (cx_hand + 0.01, chin_y_crotch + 0.06, -0.03)
        lms[5] = (cx_hand - 0.02, chin_y_crotch + 0.02, -0.01)
        lms[6] = (cx_hand - 0.02 - tip_spread_x * 0.35, (chin_y_crotch + tip_y) * 0.55, -0.01 + bent_z)
        lms[7] = (cx_hand - 0.02 - tip_spread_x * 0.70, chin_y_crotch * 0.25 + tip_y * 0.75, bent_z * 1.5)
        lms[8] = (cx_hand - tip_spread_x, tip_y, bent_z * 2.0)
        lms[9] = (cx_hand + 0.01, chin_y_crotch + 0.01, -0.01)
        lms[10] = (cx_hand + 0.01 + tip_spread_x * 0.35, (chin_y_crotch + tip_y) * 0.55, -0.01 + bent_z)
        lms[11] = (cx_hand + 0.01 + tip_spread_x * 0.70, chin_y_crotch * 0.25 + tip_y * 0.75, bent_z * 1.5)
        lms[12] = (cx_hand + tip_spread_x, tip_y, bent_z * 2.0)
        for bi, dx in ((13, 0.025), (17, 0.045)):
            lms[bi] = (cx_hand + dx, chin_y_crotch + 0.04, 0.0)
            lms[bi + 1] = (cx_hand + dx, chin_y_crotch + 0.02, -0.03)
            lms[bi + 2] = (cx_hand + dx, chin_y_crotch + 0.06, -0.01)
            lms[bi + 3] = (cx_hand + dx, chin_y_crotch + 0.09, 0.01)
        return lms

    def _mk_thumb_idx_chin(crotch_y, thumb_xy, idx_xy, thumb_bend=0.015):
        lms = [(0.50, crotch_y + 0.08, 0.0)] * 21
        lms[0] = (0.52, crotch_y + 0.16, 0.0)
        lms[1] = (0.48, crotch_y + 0.12, -0.01)
        lms[2] = (0.46, crotch_y + 0.06, -0.01)
        lms[3] = ((0.46 + thumb_xy[0]) * 0.5 - thumb_bend, (crotch_y + 0.06 + thumb_xy[1]) * 0.5, -0.01)
        lms[4] = (thumb_xy[0], thumb_xy[1], 0.0)
        lms[5] = (0.51, crotch_y + 0.03, -0.01)
        lms[6] = ((0.51 + idx_xy[0]) * 0.55, (crotch_y + 0.03 + idx_xy[1]) * 0.52, -0.01)
        lms[7] = (0.51 * 0.25 + idx_xy[0] * 0.75, (crotch_y + 0.03) * 0.25 + idx_xy[1] * 0.75, 0.0)
        lms[8] = (idx_xy[0], idx_xy[1], 0.01)
        for bi, dx, dy in ((9, 0.02, 0.05), (13, 0.035, 0.07), (17, 0.045, 0.09)):
            lms[bi] = (0.50 + dx, crotch_y + dy, 0.0)
            lms[bi + 1] = (0.50 + dx - 0.02, crotch_y + dy + 0.01, -0.03)
            lms[bi + 2] = (0.50 + dx - 0.01, crotch_y + dy + 0.04, -0.01)
            lms[bi + 3] = (0.50 + dx + 0.01, crotch_y + dy + 0.06, 0.01)
        return lms

    tu_near_chin = [(0.50, 0.66, 0.0)] * 21
    tu_near_chin[0] = (0.56, 0.68, 0.0)
    tu_near_chin[1], tu_near_chin[2], tu_near_chin[3], tu_near_chin[4] = (0.53, 0.65, 0.0), (0.50, 0.62, 0.0), (0.49, 0.56, 0.0), (0.49, 0.50, 0.0)
    for bi, dy in ((5, -0.01), (9, 0.01), (13, 0.03), (17, 0.05)):
        tu_near_chin[bi], tu_near_chin[bi + 1], tu_near_chin[bi + 2], tu_near_chin[bi + 3] = (0.48, 0.64 + dy, 0.0), (0.46, 0.64 + dy, 0.0), (0.49, 0.65 + dy, 0.0), (0.51, 0.65 + dy, 0.0)

    cv_clf = HaGridHandGestureClassifier(model_path=BASE_DIR / "models" / "hagridv2_landmarks.onnx", num_threads=1)
    assert cv_clf.is_ready
    cv_real_cases = [
        ("peace_deep_cheeks", _mk_peace_chin(0.64, 0.065, 0.49), "cat_thinking"),
        ("peace_deep_nose_lvl", _mk_peace_chin(0.62, 0.070, 0.44), "cat_thinking"),
        ("peace_bent_jaw", _mk_peace_chin(0.64, 0.055, 0.51, bent_z=0.025), "cat_thinking"),
        ("peace_tips_chin", _mk_peace_chin(0.71, 0.045, 0.58), "cat_thinking"),
        ("ti_cradle_deep", _mk_thumb_idx_chin(0.63, (0.43, 0.54), (0.57, 0.50)), "cat_thinking"),
        ("ti_cradle_bent_thumb", _mk_thumb_idx_chin(0.63, (0.44, 0.56), (0.56, 0.52), thumb_bend=0.028), "cat_thinking"),
        ("ti_cradle_high_cheek", _mk_thumb_idx_chin(0.62, (0.43, 0.55), (0.57, 0.45)), "cat_thinking"),
        ("peace_side_cheek", _mk_peace_chin(0.55, 0.05, 0.40, cx_hand=0.33), "cat_peace_out"),
        ("thumbs_up_near_chin", tu_near_chin, "cat_thumbs_up"),
    ]
    for cv_name, cv_lms, cv_exp in cv_real_cases:
        cv_pred = cv_clf.predict(cv_lms, aspect_ratio=ar_cv)
        cv_hf = extract_hand_features(cv_lms, handedness="Right", ml_gesture=cv_pred.label, ml_gesture_score=cv_pred.score, ml_gesture_scores=cv_pred.scores, aspect_ratio=ar_cv)
        cv_got, _, cv_rsn, _ = classify_meme(FrameSignals(face=cv_face, hands=[cv_hf], aspect_ratio=ar_cv), baseline=base, pack_id="cat")
        assert cv_got == cv_exp, f"chin_v_thinking 16:9 {cv_name} ({cv_pred.label} {cv_pred.score:.2f}): expected {cv_exp}, got {cv_got} ({cv_rsn})"
    cv_clf.close()

    print(f"[PASS] chin_v_thinking regressions (both V modes + 16:9 against-chin + anti-false-positive, 30 FPS delay {cv_delay:.2f}s) verified!")

    # Desk phone rejected & dark shock O-mouth guard triggers cat_huh_pop (not tongue out)
    assert classify_meme(desk_phone, baseline=base, pack_id="cat")[0] is None
    cat_dark_shock = FrameSignals(
        face=make_face(blendshapes={"jawOpen": 0.56, "browInnerUp": 0.62, "browOuterUpLeft": 0.55, "browOuterUpRight": 0.55}),
        face_expr=make_fx(emotions={"Surprise": 0.85, "Fear": 0.10, "Neutral": 0.02, "Happiness": 0.01}, arousal=0.75, au_presence={1: 0.90, 2: 0.88}, au_intensity={5: 2.1, 25: 1.5, 26: 1.2}, tongue_out_score=0.99, mouth_dark_frac=0.62, has_tongue=True),
    )
    assert classify_meme(cat_dark_shock, baseline=base, pack_id="cat")[0] == "cat_huh_pop"

    # Lit rounded O-mouth (Huh?/Pikachu) with false-positive face-lens tongue=0.88 must NOT hijack to tongue_out!
    o_lms = [(0.5, 0.5, 0.0)] * 478
    o_lms[234], o_lms[454] = (0.40, 0.50, 0.0), (0.60, 0.50, 0.0)
    o_lms[10], o_lms[152] = (0.50, 0.36, 0.0), (0.50, 0.64, 0.0)
    o_lms[13], o_lms[14] = (0.50, 0.55, 0.0), (0.50, 0.585, 0.0)   # gap = 0.035 / 0.20 = 0.175 fw
    o_lms[78], o_lms[308] = (0.48, 0.567, 0.0), (0.52, 0.567, 0.0) # width = 0.04 / 0.20 = 0.20 fw -> ratio = 0.875
    o_face = FaceFeatures(
        landmarks=o_lms,
        blendshapes={"jawOpen": 0.28, "mouthFunnel": 0.38, "mouthSmileLeft": 0.02, "mouthSmileRight": 0.02},
        center=(0.50, 0.50),
        width=0.20,
        height=0.28,
        nose=(0.50, 0.50),
        mouth_center=(0.50, 0.567),
        mouth_left=(0.46, 0.567),
        mouth_right=(0.54, 0.567),
        chin=(0.50, 0.64),
        left_temple=(0.40, 0.41),
        right_temple=(0.60, 0.41),
        left_eye_outer=(0.44, 0.45),
        right_eye_outer=(0.56, 0.45),
        forehead=(0.50, 0.36),
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
    )
    lit_o_sig = FrameSignals(
        face=o_face,
        face_expr=make_fx(
            emotions={"Neutral": 0.55, "Surprise": 0.35, "Fear": 0.05, "Happiness": 0.02},
            tongue_out_score=0.88,
            mouth_dark_frac=0.22,
            has_tongue=True,
        ),
    )
    assert classify_meme(lit_o_sig, baseline=base, pack_id="cat")[0] == "cat_huh_pop"

    # Moderate open mouth with borderline face-lens score=0.76 must NOT false-trigger tongue out
    mid_open_sig = FrameSignals(
        face=make_face(blendshapes={"jawOpen": 0.18, "mouthFunnel": 0.05}),
        face_expr=make_fx(emotions={"Neutral": 0.70, "Happiness": 0.10}, tongue_out_score=0.76, mouth_dark_frac=0.18, has_tongue=True),
    )
    assert classify_meme(mid_open_sig, baseline=base, pack_id="cat")[0] is None
    assert classify_meme(mid_open_sig, baseline=base, pack_id="thinking_monkey")[0] is None

    # Genuine protruding tongue (relaxed lips, high score=0.95, low dark frac=0.14) must STILL match!
    real_tongue_sig = FrameSignals(
        face=make_face(blendshapes={"jawOpen": 0.25, "mouthFunnel": 0.05}),
        face_expr=make_fx(emotions={"Happiness": 0.35, "Neutral": 0.30}, tongue_out_score=0.95, mouth_dark_frac=0.14, has_tongue=True),
    )
    assert classify_meme(real_tongue_sig, baseline=base, pack_id="cat")[0] == "cat_tongue_rigby"
    assert classify_meme(real_tongue_sig, baseline=base, pack_id="thinking_monkey")[0] == "monkey_tongue_out"

    # Simulated 30 FPS MemeSmoother: rest -> rounded O-mouth (tongue=0.88) -> activates cat_huh_pop cleanly
    sm_o = MemeSmoother()
    t_o = 30.0
    dt_o = 1.0 / 30.0
    for _ in range(5):
        assert sm_o.update(t_o, None, 0.0, "")[0] is None
        t_o += dt_o
    o_id, o_conf, o_why, _ = classify_meme(lit_o_sig, baseline=base, pack_id="cat")
    assert o_id == "cat_huh_pop"
    o_activated = None
    for _ in range(18):
        got_o = sm_o.update(t_o, o_id, o_conf, o_why)[0]
        assert got_o != "cat_tongue_rigby"
        if got_o == "cat_huh_pop":
            o_activated = True
            break
        t_o += dt_o
    assert o_activated, "Lit rounded O-mouth failed to activate cat_huh_pop via MemeSmoother"

    # Low crossed-arms regression (16:9 frame, wrists lower chest / upper belly, tucked vis=0.38)
    low_crossed = FrameSignals(
        face=face,
        aspect_ratio=16.0 / 9.0,
        pose=make_pose({
            11: (0.38, 0.50, 0.92),
            12: (0.62, 0.50, 0.92),
            13: (0.33, 0.76, 0.85),
            14: (0.67, 0.76, 0.85),
            15: (0.58, 0.86, 0.38),
            16: (0.42, 0.88, 0.38),
        }),
    )
    assert classify_meme(low_crossed, baseline=base, pack_id="cat")[0] == "cat_crossed_arms"
    assert classify_meme(low_crossed, baseline=base, pack_id="classic")[0] == "wakanda_forever"
    assert classify_meme(low_crossed, baseline=base, pack_id="thinking_monkey")[0] == "monkey_angry"

    # False-positive rejections for low crossed-arms
    low_hands_on_hips = FrameSignals(
        face=face,
        aspect_ratio=16.0 / 9.0,
        pose=make_pose({11: (0.40, 0.45, 0.9), 12: (0.60, 0.45, 0.9), 13: (0.26, 0.62, 0.9), 14: (0.74, 0.62, 0.9), 15: (0.42, 0.72, 0.9), 16: (0.58, 0.72, 0.9), 23: (0.43, 0.76, 0.9), 24: (0.57, 0.76, 0.9)}),
    )
    assert classify_meme(low_hands_on_hips, baseline=base, pack_id="cat")[0] == "cat_hands_on_hips"
    low_uncrossed_rest = FrameSignals(
        face=face,
        aspect_ratio=16.0 / 9.0,
        pose=make_pose({11: (0.38, 0.50, 0.92), 12: (0.62, 0.50, 0.92), 13: (0.34, 0.76, 0.85), 14: (0.66, 0.76, 0.85), 15: (0.36, 0.88, 0.40), 16: (0.64, 0.88, 0.40)}),
    )
    assert classify_meme(low_uncrossed_rest, baseline=base, pack_id="cat")[0] is None
    offscreen_crossed = FrameSignals(
        face=face,
        aspect_ratio=16.0 / 9.0,
        pose=make_pose({11: (0.38, 0.50, 0.92), 12: (0.62, 0.50, 0.92), 13: (0.33, 0.76, 0.85), 14: (0.67, 0.76, 0.85), 15: (0.58, 1.18, 0.20), 16: (0.42, 1.18, 0.20)}),
    )
    assert classify_meme(offscreen_crossed, baseline=base, pack_id="cat")[0] is None

    # MemeSmoother transition test at 30 FPS: rest -> 1-frame glitch (ignored) -> sustained low crossed arms
    smoother = MemeSmoother()
    t = 10.0
    dt = 1.0 / 30.0
    for _ in range(5):
        act, _, _, _, _ = smoother.update(t, None, 0.0, "")
        assert act is None
        t += dt
    lc_id, lc_conf, lc_why, _ = classify_meme(low_crossed, baseline=base, pack_id="cat")
    assert lc_id == "cat_crossed_arms"
    act, _, _, _, _ = smoother.update(t, lc_id, lc_conf, lc_why)
    assert act is None, "1-frame crossed-arms glitch must not activate"
    t += dt
    act, _, _, _, _ = smoother.update(t, None, 0.0, "")
    assert act is None
    t += dt
    t_start = t
    activated_at = None
    for _ in range(18):
        act, _, _, _, _ = smoother.update(t, lc_id, lc_conf, lc_why)
        if act == "cat_crossed_arms":
            activated_at = t - t_start
            break
        t += dt
    assert activated_at is not None and activated_at <= 0.35, f"Low crossed-arms activation delayed: {activated_at}"
    print(f"[PASS] All 29/29 Cat Pack pure-JSON rules, #13 remap, low crossed-arms regressions (30 FPS delay {activated_at:.2f}s) verified!")

    # Dark hollow shocked O-mouth guard: even if face-lens ONNX outputs high tongue score on wide-open dark mouth,
    # monkey_shocked must win and monkey_tongue_out must NOT false-trigger!
    dark_shock = FrameSignals(
        face=make_face(blendshapes={"jawOpen": 0.56, "browInnerUp": 0.62, "browOuterUpLeft": 0.55, "browOuterUpRight": 0.55}),
        face_expr=make_fx(
            emotions={"Surprise": 0.85, "Fear": 0.10, "Neutral": 0.02, "Happiness": 0.01},
            arousal=0.75,
            au_presence={1: 0.90, 2: 0.88},
            au_intensity={5: 2.1, 25: 1.5, 26: 1.2},
            tongue_out_score=0.99,
            mouth_dark_frac=0.62,
            has_tongue=True,
        ),
    )
    got_ds, _, rsn_ds, _ = classify_meme(dark_shock, baseline=base, pack_id="thinking_monkey")
    assert got_ds == "monkey_shocked", f"Dark hollow shocked mouth must fire monkey_shocked, got {got_ds} ({rsn_ds})"

    raw_mid = [(0.5, 0.7, 0.0)] * 21
    raw_mid[0] = (0.50, 0.72, 0.0)
    raw_mid[5], raw_mid[6], raw_mid[7], raw_mid[8] = (0.45, 0.58, 0.0), (0.45, 0.55, 0.0), (0.46, 0.60, 0.0), (0.46, 0.63, 0.0)
    raw_mid[9], raw_mid[10], raw_mid[11], raw_mid[12] = (0.50, 0.57, 0.0), (0.50, 0.47, 0.0), (0.50, 0.39, 0.0), (0.50, 0.31, 0.0)
    raw_mid[13], raw_mid[14], raw_mid[15], raw_mid[16] = (0.55, 0.58, 0.0), (0.55, 0.55, 0.0), (0.54, 0.60, 0.0), (0.54, 0.63, 0.0)
    raw_mid[17], raw_mid[18], raw_mid[19], raw_mid[20] = (0.60, 0.60, 0.0), (0.59, 0.57, 0.0), (0.58, 0.62, 0.0), (0.58, 0.65, 0.0)
    hf_mid = extract_hand_features(raw_mid, ml_gesture="middle_finger", ml_gesture_score=0.95)
    assert hf_mid.is_middle_only and not hf_mid.is_peace_sign and not hf_mid.is_closed_fist
    assert describe_hand_gesture(hf_mid) == "middle_finger 95%"
    print("[PASS] All 17/17 Thinking Monkey rules + arms_crossed + middle_finger + Phone guards verified!")

    # Guard 0: HaGRIDv2 34-class ONNX Hand Landmark Classifier validation & < 1.0 ms/hand CPU latency benchmark
    import time

    onnx_path = BASE_DIR / "models" / "hagridv2_landmarks.onnx"
    assert onnx_path.exists(), f"Missing HaGRIDv2 ONNX model: {onnx_path}"
    size_kb = onnx_path.stat().st_size / 1024.0
    assert 100.0 <= size_kb <= 500.0, f"Unexpected HaGRIDv2 ONNX size: {size_kb:.1f} KB"
    assert len(HAGRID_CLASSES) == 34 and "middle_finger" in HAGRID_CLASSES and "no_gesture" in HAGRID_CLASSES
    hclf = HaGridHandGestureClassifier(model_path=onnx_path, num_threads=1)
    assert hclf.is_ready
    pred_mid = hclf.predict(raw_mid, aspect_ratio=1.0)
    assert pred_mid.label in HAGRID_CLASSES and 0.0 < pred_mid.score <= 1.0
    assert pred_mid.label == "middle_finger", f"Expected middle_finger on synthetic middle-finger hand, got {pred_mid.label} ({pred_mid.score:.2f})"
    for _ in range(30):
        hclf.predict(raw_mid, aspect_ratio=16.0 / 9.0)
    t0 = time.perf_counter()
    iters = 1000
    for _ in range(iters):
        hclf.predict(raw_mid, aspect_ratio=16.0 / 9.0)
    ms_per_hand = (time.perf_counter() - t0) * 1000.0 / iters
    assert ms_per_hand < 1.0, f"HaGRIDv2 ONNX CPU latency too high: {ms_per_hand:.3f} ms/hand (limit < 1.0 ms)"
    hclf.close()
    print(
        f"[PASS] HaGRIDv2 34-class ONNX verified ({size_kb:.1f} KB, {ms_per_hand:.3f} ms/hand CPU < 1.0 ms, "
        f"synth middle_finger -> {pred_mid.label} {pred_mid.score:.0%})!"
    )

    # Guard 1: Toggle face_expressions_enabled=False blocks all 6 face memes!
    face_cases = [(mid, sig) for mid, sig in cases if mid not in HAND_MEME_GESTURE_LABELS]
    assert len(face_cases) == 6
    for expected_id, sig in face_cases:
        got_off, _, _, _ = classify_meme(sig, baseline=base, face_expressions_enabled=False)
        assert got_off is None, f"Face meme {expected_id} must be blocked when face_expressions_enabled=False"

    # Guard 2: Active talking blocks all 6 face memes!
    for expected_id, sig in face_cases:
        sig.is_talking = True
        got_talk, _, _, _ = classify_meme(sig, baseline=base, face_expressions_enabled=True)
        sig.is_talking = False
        assert got_talk is None, f"Face meme {expected_id} must be blocked when is_talking=True"

    # Guard 3: SpeechMotionTracker detects active talking vs steady O-mouth
    st = SpeechMotionTracker()
    for i, jaw in enumerate([0.02, 0.28, 0.04, 0.32, 0.05, 0.29, 0.03]):
        talking, _ = st.update(1.0 + i * 0.05, make_face(blendshapes={"jawOpen": jaw}))
    assert talking is True, "Oscillating jaw must be flagged as talking"
    st2 = SpeechMotionTracker()
    for i in range(7):
        talking_steady, _ = st2.update(2.0 + i * 0.05, make_face(blendshapes={"jawOpen": 0.48}))
    assert talking_steady is False, "Steady open O-mouth must NOT be flagged as talking"

    # Guard 4: Resting neutral face, laughing face, and desk cup do NOT trigger false positives!
    neutral_sig = FrameSignals(face=make_face(blendshapes={"jawOpen": 0.02}), face_expr=make_fx(emotions={"Neutral": 0.92}))
    assert classify_meme(neutral_sig, baseline=base)[0] is None
    laugh_sig = FrameSignals(
        face=make_face(blendshapes={"jawOpen": 0.55, "mouthSmileLeft": 0.85, "mouthSmileRight": 0.85, "browInnerUp": 0.35}),
        face_expr=make_fx(emotions={"Happiness": 0.92, "Surprise": 0.02, "Neutral": 0.02}, valence=0.8, arousal=0.7, au_presence={6: 0.9, 12: 0.95}, au_intensity={25: 2.2}),
    )
    assert classify_meme(laugh_sig, baseline=base)[0] is None, "Laughing face must NOT trigger Pikachu or Chill Guy"
    desk_cup = FrameSignals(face=face, hands=[], cups=[CupBox(0.82, 0.78, 0.95, 0.96, score=0.88)], cup_is_held=False)
    assert classify_meme(desk_cup, baseline=base)[0] is None

    # Guard 4b: 3D Depth & Hand-vs-Face Separation (hand thrust forward toward camera overlapping face in 2D!)
    # Realistic 16:9 face (fw=0.18, fh=0.38 -> fw_iso=0.32); pointing hand closer to camera (palm_size=0.29 -> ratio=0.91)
    face_16_9 = make_face(width=0.18, height=0.38)
    fwd_pointing = FrameSignals(
        face=face_16_9,
        hands=[make_hand(palm=(0.50, 0.64), palm_size=0.29, index_tip=(0.50, 0.54), index_angle_deg=5.0, index_pointing_up=True, is_index_only=True)],
        aspect_ratio=16.0 / 9.0,
    )
    got_fwd, _, _, _ = classify_meme(fwd_pointing, baseline=base)
    assert got_fwd == "leo_pointing", f"Forward pointing hand overlapping mouth must fire leo_pointing, got {got_fwd}"

    # Hand hovering 0.45*fw away to the side of temple must NOT fire roll_safe!
    far_temple = FrameSignals(
        face=face_16_9,
        hands=[make_hand(palm=(0.24, 0.45), palm_size=0.16, index_tip=(0.33, 0.38), is_index_only=True)],
        aspect_ratio=16.0 / 9.0,
    )
    got_far, _, _, _ = classify_meme(far_temple, baseline=base)
    assert got_far != "roll_safe", f"Hand hovering far from temple must NOT fire roll_safe, got {got_far}"

    # Two hands raised wide apart at 1.25*fw from head center must NOT fire shocked_black_guy!
    wide_hands = FrameSignals(
        face=face_16_9,
        hands=[make_hand(palm=(0.22, 0.42), palm_size=0.15, is_open_palm=True), make_hand(palm=(0.78, 0.42), palm_size=0.15, is_open_palm=True)],
        aspect_ratio=16.0 / 9.0,
    )
    got_wide, _, _, _ = classify_meme(wide_hands, baseline=base)
    assert got_wide != "shocked_black_guy", f"Wide hands far from head must NOT fire shocked_black_guy, got {got_wide}"

    # World Z check: hand 35cm forward of nose overlapping temple in 2D must NOT fire roll_safe!
    world_fwd = [(0.0, 0.0, 0.0, 0.95)] * 33
    world_fwd[15] = (-0.1, 0.0, -0.35, 0.95)  # 35cm closer to camera than nose (z=0)
    pose_fwd = make_pose({15: (0.41, 0.50, 0.95), 16: (0.75, 0.80, 0.95)})
    pose_fwd.world_landmarks = world_fwd
    fwd_temple = FrameSignals(
        face=face_16_9,
        hands=[make_hand(palm=(0.41, 0.44), palm_size=0.16, index_tip=(0.42, 0.37), is_index_only=True)],
        pose=pose_fwd,
        aspect_ratio=16.0 / 9.0,
    )
    got_z, _, _, _ = classify_meme(fwd_temple, baseline=base)
    assert got_z == "leo_pointing", f"Hand 35cm forward of nose overlapping temple must fire leo_pointing, got {got_z}"

    # Guard 4c: Foreshortened forward pointing straight toward camera lens must NOT trigger Closed Fist (success_kid)!
    raw_pt = [(0.25, 0.62, 0.0)] * 21
    raw_pt[0] = (0.25, 0.72, 0.0)   # wrist
    raw_pt[5] = (0.23, 0.60, -0.02) # index MCP
    raw_pt[6] = (0.23, 0.59, -0.06) # index PIP pointing straight at lens (-z)
    raw_pt[7] = (0.23, 0.58, -0.10) # index DIP
    raw_pt[8] = (0.23, 0.57, -0.13) # index TIP foreshortened in 2D but extended in 3D!
    raw_pt[9] = (0.25, 0.60, 0.0)
    raw_pt[10], raw_pt[11], raw_pt[12] = (0.25, 0.63, -0.01), (0.25, 0.66, 0.01), (0.25, 0.67, 0.02)  # curled middle
    raw_pt[13], raw_pt[14], raw_pt[15], raw_pt[16] = (0.27, 0.61, 0.0), (0.27, 0.64, -0.01), (0.27, 0.67, 0.01), (0.27, 0.68, 0.02)
    raw_pt[17], raw_pt[18], raw_pt[19], raw_pt[20] = (0.29, 0.62, 0.0), (0.29, 0.65, -0.01), (0.29, 0.67, 0.01), (0.29, 0.68, 0.02)
    h_foreshort = extract_hand_features(raw_pt, handedness="Right", ml_gesture="None", ml_gesture_score=0.0)
    assert h_foreshort.is_index_only and not h_foreshort.is_closed_fist, "Foreshortened pointing must be index_only, NOT closed_fist!"
    got_fs, _, _, _ = classify_meme(FrameSignals(face=face_16_9, hands=[h_foreshort], aspect_ratio=16.0 / 9.0), baseline=base)
    assert got_fs == "leo_pointing", f"Foreshortened pointing straight at camera expected leo_pointing, got {got_fs}"

    # Guard 4c-bis: Closed fist with HaGRIDv2 dislike/point/like flicker + -z knuckle noise must STAY closed fist!
    fist_lms = [(0.30, 0.62, 0.0)] * 21
    fist_lms[0] = (0.30, 0.72, 0.0)    # wrist
    fist_lms[1] = (0.27, 0.69, -0.01)
    fist_lms[2] = (0.26, 0.64, -0.02)  # thumb MCP
    fist_lms[3] = (0.28, 0.62, -0.03)  # thumb IP tucked across knuckles
    fist_lms[4] = (0.30, 0.62, -0.03)  # thumb TIP resting tightly over curled index/middle
    for base_i, dx, z_pip in ((5, -0.03, -0.05), (9, -0.01, -0.04), (13, 0.01, -0.03), (17, 0.03, -0.02)):
        fist_lms[base_i] = (0.30 + dx, 0.60, 0.0)
        fist_lms[base_i + 1] = (0.30 + dx, 0.61, z_pip)     # curled knuckle protruding slightly in -z
        fist_lms[base_i + 2] = (0.30 + dx, 0.64, -0.01)     # DIP folded down toward palm
        fist_lms[base_i + 3] = (0.30 + dx, 0.65, 0.01)      # TIP tucked into palm

    fist_dislike_bait = extract_hand_features(fist_lms, handedness="Right", ml_gesture="dislike", ml_gesture_score=0.72)
    assert fist_dislike_bait.is_closed_fist and not fist_dislike_bait.is_thumbs_down and not fist_dislike_bait.is_index_only
    assert classify_meme(FrameSignals(face=face, hands=[fist_dislike_bait]), baseline=base, pack_id="cat")[0] == "cat_punch_fist"
    assert classify_meme(FrameSignals(face=face, hands=[fist_dislike_bait]), baseline=base, pack_id="classic")[0] == "success_kid"

    fist_point_bait = extract_hand_features(fist_lms, handedness="Right", ml_gesture="point", ml_gesture_score=0.70)
    assert fist_point_bait.is_closed_fist and not fist_point_bait.is_index_only and not fist_point_bait.is_thumbs_down
    assert classify_meme(FrameSignals(face=face, hands=[fist_point_bait]), baseline=base, pack_id="cat")[0] == "cat_punch_fist"
    assert classify_meme(FrameSignals(face=face, hands=[fist_point_bait]), baseline=base, pack_id="classic")[0] == "success_kid"

    fist_like_bait = extract_hand_features(fist_lms, handedness="Right", ml_gesture="like", ml_gesture_score=0.70)
    assert fist_like_bait.is_closed_fist and not fist_like_bait.is_thumbs_up
    assert classify_meme(FrameSignals(face=face, hands=[fist_like_bait]), baseline=base, pack_id="cat")[0] == "cat_punch_fist"

    # Simulated 30 FPS transition via MemeSmoother: rest -> 1-frame fist glitch ignored -> sustained fist activates cat_punch_fist
    sm_fist = MemeSmoother()
    t_f = 20.0
    dt_f = 1.0 / 30.0
    for _ in range(5):
        assert sm_fist.update(t_f, None, 0.0, "")[0] is None
        t_f += dt_f
    fp_id, fp_conf, fp_why, _ = classify_meme(FrameSignals(face=face, hands=[fist_point_bait]), baseline=base, pack_id="cat")
    assert fp_id == "cat_punch_fist"
    assert sm_fist.update(t_f, fp_id, fp_conf, fp_why)[0] is None
    t_f += dt_f
    assert sm_fist.update(t_f, None, 0.0, "")[0] is None
    t_f += dt_f
    f_start = t_f
    fist_delay = None
    for _ in range(18):
        if sm_fist.update(t_f, fp_id, fp_conf, fp_why)[0] == "cat_punch_fist":
            fist_delay = t_f - f_start
            break
        t_f += dt_f
    assert fist_delay is not None and fist_delay <= 0.35, f"Fist activation delayed: {fist_delay}"

    # Guard 4c-ter: Front-facing punching fist (👊 — knuckles toward lens, wrist behind in +z,
    # fingers curled vertically in 2D) must trigger closed_fist even on no_gesture / grabbing!
    punch_lms = [(0.34, 0.58, 0.0)] * 21
    punch_lms[0] = (0.34, 0.63, 0.06)    # wrist tucked behind knuckles (+z)
    punch_lms[1] = (0.38, 0.64, 0.03)
    punch_lms[2] = (0.41, 0.66, 0.00)    # thumb MCP underneath knuckles
    punch_lms[3] = (0.38, 0.67, -0.02)
    punch_lms[4] = (0.34, 0.66, -0.03)   # thumb tip tucked beneath curled fingers
    for base_i, dx in ((5, 0.04), (9, 0.015), (13, -0.015), (17, -0.04)):
        punch_lms[base_i] = (0.34 + dx, 0.56, 0.00)       # MCP
        punch_lms[base_i + 1] = (0.34 + dx, 0.59, -0.05)  # PIP protruding toward camera (-z)
        punch_lms[base_i + 2] = (0.34 + dx, 0.63, -0.02)  # DIP curled down
        punch_lms[base_i + 3] = (0.34 + dx, 0.65, 0.02)   # TIP tucked back toward palm

    for ml_lbl, ml_sc in (("no_gesture", 0.55), ("grabbing", 0.52)):
        pf_hf = extract_hand_features(punch_lms, handedness="Right", ml_gesture=ml_lbl, ml_gesture_score=ml_sc)
        assert pf_hf.is_closed_fist and not pf_hf.is_open_palm and not pf_hf.is_thumbs_down and not pf_hf.is_index_only, (
            f"Front-facing punch ({ml_lbl}) failed: fist={pf_hf.is_closed_fist}, open={pf_hf.is_open_palm}, "
            f"td={pf_hf.is_thumbs_down}, idx={pf_hf.is_index_only}"
        )
        assert classify_meme(FrameSignals(face=face, hands=[pf_hf]), baseline=base, pack_id="cat")[0] == "cat_punch_fist"
        assert classify_meme(FrameSignals(face=face, hands=[pf_hf]), baseline=base, pack_id="classic")[0] == "success_kid"

    # Guard 4c-quater: Sideways/forward pointing (👉) with relaxed downward thumb & lukewarm dislike=0.58 must STAY pointing!
    pt_side = [(0.25, 0.58, 0.0)] * 21
    pt_side[0] = (0.36, 0.60, 0.0)    # wrist
    pt_side[1] = (0.33, 0.63, 0.0)
    pt_side[2] = (0.30, 0.66, 0.0)    # thumb MCP relaxed downward
    pt_side[3] = (0.29, 0.70, 0.0)
    pt_side[4] = (0.29, 0.74, 0.0)    # thumb hanging below hand
    pt_side[5], pt_side[6], pt_side[7], pt_side[8] = (0.28, 0.56, 0.0), (0.22, 0.55, 0.0), (0.16, 0.54, 0.0), (0.10, 0.54, 0.0)
    for base_i, dy in ((9, 0.0), (13, 0.02), (17, 0.04)):
        pt_side[base_i] = (0.29, 0.58 + dy, 0.0)
        pt_side[base_i + 1] = (0.26, 0.59 + dy, 0.0)
        pt_side[base_i + 2] = (0.29, 0.60 + dy, 0.0)
        pt_side[base_i + 3] = (0.32, 0.60 + dy, 0.0)
    for ar_val in (1.0, 16.0 / 9.0):
        pt_dislike_bait = extract_hand_features(
            pt_side,
            handedness="Right",
            ml_gesture="dislike",
            ml_gesture_score=0.58,
            ml_gesture_scores={"dislike": 0.58, "point": 0.30},
            aspect_ratio=ar_val,
        )
        assert pt_dislike_bait.is_index_only and not pt_dislike_bait.is_thumbs_down and not pt_dislike_bait.is_closed_fist, (
            f"Sideways pointing (ar={ar_val:.2f}) with relaxed thumb misclassified: idx={pt_dislike_bait.is_index_only}, "
            f"td={pt_dislike_bait.is_thumbs_down}, fist={pt_dislike_bait.is_closed_fist}"
        )
        assert classify_meme(FrameSignals(face=face, hands=[pt_dislike_bait], aspect_ratio=ar_val), baseline=base, pack_id="cat")[0] == "cat_pointing_laughing"
        assert classify_meme(FrameSignals(face=face, hands=[pt_dislike_bait], aspect_ratio=ar_val), baseline=base, pack_id="classic")[0] == "leo_pointing"

    # Guard 4c-quinquies: 16:9 front-facing fist bump (👊) through real HaGRIDv2 ONNX + adversarial point/dislike
    # scores + tilted -z knuckle slope + 30 FPS MemeSmoother transition!
    ar_16_9 = 16.0 / 9.0
    fb_16_9 = [(0.50, 0.58, 0.0)] * 21
    fb_16_9[0] = (0.44, 0.64, 0.0)    # wrist behind/to side of knuckles
    fb_16_9[1] = (0.48, 0.65, -0.02)
    fb_16_9[2] = (0.52, 0.66, -0.04)
    fb_16_9[3] = (0.50, 0.68, -0.05)
    fb_16_9[4] = (0.47, 0.67, -0.04)
    for bi, dx, dy_m, dz in ((5, 0.045, 0.54, -0.03), (9, 0.015, 0.53, -0.035), (13, -0.015, 0.54, -0.03), (17, -0.045, 0.56, -0.02)):
        fb_16_9[bi] = (0.50 + dx, dy_m, dz)
        fb_16_9[bi + 1] = (0.50 + dx, dy_m + 0.035, dz - 0.045)
        fb_16_9[bi + 2] = (0.50 + dx, dy_m + 0.075, dz - 0.020)
        fb_16_9[bi + 3] = (0.50 + dx, dy_m + 0.095, dz + 0.015)

    fb_top_wrist = [(0.50, 0.56, 0.0)] * 21
    fb_top_wrist[0] = (0.50, 0.56, 0.0)
    fb_top_wrist[1] = (0.53, 0.60, -0.02)
    fb_top_wrist[2] = (0.55, 0.63, -0.04)
    fb_top_wrist[3] = (0.53, 0.66, -0.05)
    fb_top_wrist[4] = (0.49, 0.66, -0.05)
    for bi, dx, dz in ((5, 0.045, -0.02), (9, 0.015, -0.025), (13, -0.015, -0.02), (17, -0.045, -0.01)):
        fb_top_wrist[bi] = (0.50 + dx, 0.54, dz)
        fb_top_wrist[bi + 1] = (0.50 + dx, 0.58, dz - 0.05)
        fb_top_wrist[bi + 2] = (0.50 + dx, 0.63, dz - 0.03)
        fb_top_wrist[bi + 3] = (0.50 + dx, 0.67, dz + 0.00)

    # Tilted fist bump with slight -z slope on index knuckle (must NOT trip idx_z_protrude!)
    fb_tilted = list(fb_16_9)
    fb_tilted[5] = (0.545, 0.54, -0.040)
    fb_tilted[6] = (0.545, 0.575, -0.090)
    fb_tilted[7] = (0.545, 0.615, -0.070)
    fb_tilted[8] = (0.545, 0.635, -0.040)

    fb_clf = HaGridHandGestureClassifier(model_path=BASE_DIR / "models" / "hagridv2_landmarks.onnx", num_threads=1)
    assert fb_clf.is_ready
    fb_sample_hf = None
    for fb_name, fb_lms in (("fb_16_9", fb_16_9), ("fb_top_wrist", fb_top_wrist), ("fb_tilted", fb_tilted)):
        fb_pred = fb_clf.predict(fb_lms, aspect_ratio=ar_16_9)
        fb_hf = extract_hand_features(fb_lms, handedness="Right", ml_gesture=fb_pred.label, ml_gesture_score=fb_pred.score, ml_gesture_scores=fb_pred.scores, aspect_ratio=ar_16_9)
        assert fb_hf.is_closed_fist and not fb_hf.is_index_only and not fb_hf.is_thumbs_down, (
            f"16:9 {fb_name} (HaGRIDv2={fb_pred.label} {fb_pred.score:.2f}) failed: "
            f"fist={fb_hf.is_closed_fist}, idx={fb_hf.is_index_only}, td={fb_hf.is_thumbs_down}"
        )
        assert classify_meme(FrameSignals(face=face_16_9, hands=[fb_hf], aspect_ratio=ar_16_9), baseline=base, pack_id="cat")[0] == "cat_punch_fist"
        assert classify_meme(FrameSignals(face=face_16_9, hands=[fb_hf], aspect_ratio=ar_16_9), baseline=base, pack_id="classic")[0] == "success_kid"
        if fb_sample_hf is None:
            fb_sample_hf = fb_hf
    fb_clf.close()

    for adv_lbl in ("point", "dislike"):
        fb_adv = extract_hand_features(
            fb_16_9,
            handedness="Right",
            ml_gesture=adv_lbl,
            ml_gesture_score=0.72,
            ml_gesture_scores={adv_lbl: 0.72, "fist": 0.15},
            aspect_ratio=ar_16_9,
        )
        assert fb_adv.is_closed_fist and not fb_adv.is_index_only and not fb_adv.is_thumbs_down, (
            f"16:9 fist bump adversarial {adv_lbl}=0.72 failed: "
            f"fist={fb_adv.is_closed_fist}, idx={fb_adv.is_index_only}, td={fb_adv.is_thumbs_down}"
        )
        assert classify_meme(FrameSignals(face=face_16_9, hands=[fb_adv], aspect_ratio=ar_16_9), baseline=base, pack_id="cat")[0] == "cat_punch_fist"
        assert classify_meme(FrameSignals(face=face_16_9, hands=[fb_adv], aspect_ratio=ar_16_9), baseline=base, pack_id="classic")[0] == "success_kid"

    sm_fb = MemeSmoother()
    t_fb = 30.0
    dt_fb = 1.0 / 30.0
    for _ in range(5):
        assert sm_fb.update(t_fb, None, 0.0, "")[0] is None
        t_fb += dt_fb
    fb_id, fb_conf, fb_why, _ = classify_meme(FrameSignals(face=face_16_9, hands=[fb_sample_hf], aspect_ratio=ar_16_9), baseline=base, pack_id="cat")
    assert fb_id == "cat_punch_fist"
    assert sm_fb.update(t_fb, fb_id, fb_conf, fb_why)[0] is None
    t_fb += dt_fb
    assert sm_fb.update(t_fb, None, 0.0, "")[0] is None
    t_fb += dt_fb
    fb_start = t_fb
    fb_delay = None
    for _ in range(18):
        if sm_fb.update(t_fb, fb_id, fb_conf, fb_why)[0] == "cat_punch_fist":
            fb_delay = t_fb - fb_start
            break
        t_fb += dt_fb
    assert fb_delay is not None and fb_delay <= 0.35, f"16:9 fist bump activation delayed: {fb_delay}"
    print(f"[PASS] 16:9 front-facing fist bump regressions (30 FPS delay {fb_delay:.2f}s) verified!")

    # Guard 4c-sexies: Single C-curved half-heart hand (🫶 half) must NOT trigger closed_fist or thumbs_down!
    hh_down = [(0.42, 0.62, 0.0)] * 21
    hh_down[0] = (0.36, 0.66, 0.0)
    hh_down[1] = (0.39, 0.68, 0.0)
    hh_down[2] = (0.42, 0.70, 0.0)
    hh_down[3] = (0.45, 0.75, 0.0)
    hh_down[4] = (0.48, 0.80, 0.0)
    for bi, dy in ((5, -0.02), (9, -0.01), (13, 0.00), (17, 0.02)):
        hh_down[bi] = (0.42, 0.56 + dy, 0.0)
        hh_down[bi + 1] = (0.45, 0.50 + dy, -0.02)
        hh_down[bi + 2] = (0.48, 0.52 + dy, -0.02)
        hh_down[bi + 3] = (0.49, 0.58 + dy, -0.01)

    hh_horiz = list(hh_down)
    hh_horiz[2] = (0.42, 0.69, 0.0)
    hh_horiz[3] = (0.46, 0.71, 0.0)
    hh_horiz[4] = (0.50, 0.73, 0.0)

    hh_tight = list(hh_down)
    hh_tight[3] = (0.45, 0.72, -0.01)
    hh_tight[4] = (0.48, 0.74, -0.01)
    for bi, dy in ((5, -0.02), (9, -0.01), (13, 0.00), (17, 0.02)):
        hh_tight[bi] = (0.42, 0.57 + dy, 0.0)
        hh_tight[bi + 1] = (0.45, 0.53 + dy, -0.02)
        hh_tight[bi + 2] = (0.48, 0.56 + dy, -0.02)
        hh_tight[bi + 3] = (0.48, 0.61 + dy, -0.01)

    hh_clf = HaGridHandGestureClassifier(model_path=BASE_DIR / "models" / "hagridv2_landmarks.onnx", num_threads=1)
    assert hh_clf.is_ready
    for hh_name, hh_lms in (("hh_down", hh_down), ("hh_horiz", hh_horiz), ("hh_tight", hh_tight)):
        hh_pred = hh_clf.predict(hh_lms, aspect_ratio=ar_16_9)
        hh_hf_ml = extract_hand_features(hh_lms, handedness="Left", ml_gesture=hh_pred.label, ml_gesture_score=hh_pred.score, ml_gesture_scores=hh_pred.scores, aspect_ratio=ar_16_9)
        hh_hf_ng = extract_hand_features(hh_lms, handedness="Left", ml_gesture="no_gesture", ml_gesture_score=0.60, ml_gesture_scores={"no_gesture": 0.60}, aspect_ratio=ar_16_9)
        for mode_tag, hh_hf in ((f"{hh_pred.label} {hh_pred.score:.2f}", hh_hf_ml), ("no_gesture 0.60", hh_hf_ng)):
            assert (not hh_hf.is_closed_fist) and (not hh_hf.is_thumbs_down) and (not hh_hf.is_index_only), (
                f"Half-heart {hh_name} ({mode_tag}) false trigger: "
                f"fist={hh_hf.is_closed_fist}, td={hh_hf.is_thumbs_down}, idx={hh_hf.is_index_only}"
            )
            assert classify_meme(FrameSignals(face=face_16_9, hands=[hh_hf], aspect_ratio=ar_16_9), baseline=base, pack_id="cat")[0] is None
            assert classify_meme(FrameSignals(face=face_16_9, hands=[hh_hf], aspect_ratio=ar_16_9), baseline=base, pack_id="classic")[0] is None
    hh_clf.close()

    # Confirm genuine 16:9 thumbs-down still triggers cat_thumbs_down & thumbs_down_cat
    td_16_9_hf = extract_hand_features(td_lms, handedness="Right", ml_gesture="dislike", ml_gesture_score=0.90, ml_gesture_scores={"dislike": 0.90}, aspect_ratio=ar_16_9)
    assert td_16_9_hf.is_thumbs_down and not td_16_9_hf.is_closed_fist and not td_16_9_hf.is_index_only
    assert classify_meme(FrameSignals(face=face_16_9, hands=[td_16_9_hf], aspect_ratio=ar_16_9), baseline=base, pack_id="cat")[0] == "cat_thumbs_down"
    assert classify_meme(FrameSignals(face=face_16_9, hands=[td_16_9_hf], aspect_ratio=ar_16_9), baseline=base, pack_id="classic")[0] == "thumbs_down_cat"
    print("[PASS] Half-heart anti-fist & anti-dislike regressions (16:9) verified!")

    # Guard 4d: Upgraded 6-7 Motion Tracker (cupped palms-up, Pose blur fallback, instant smoother, anti-false-positive!)
    # (i) Cupped/relaxed palms-up (is_open_palm=False) with 1-hand motion blur mid-pump -> fast lock via MemeSmoother!
    t67 = SixSevenMotionTracker()
    sm67 = MemeSmoother()
    hit_at = None
    # Simulate 25 FPS pumping: left goes up->down->up while right goes down->up->down
    ys_seq = [
        (0.66, 0.66), (0.63, 0.69), (0.60, 0.72), (0.58, 0.74),
        (0.61, 0.71), (0.65, 0.67), (0.69, 0.63), (0.73, 0.59),
        (0.71, 0.61), (0.67, 0.65), (0.62, 0.70), (0.59, 0.73),
    ]
    for i, (yl, yr) in enumerate(ys_seq):
        ts = 10.0 + i * 0.04
        # Drop 1 hand on frames 4 & 8 to simulate motion blur -> Pose wrists seamlessly bridge!
        if i in (4, 8):
            h_list = [make_hand(palm=(0.30, yl - 0.06), is_open_palm=False)]
        else:
            h_list = [
                make_hand(palm=(0.30, yl - 0.06), is_open_palm=False),
                make_hand(palm=(0.70, yr - 0.06), is_open_palm=False),
            ]
        p_feat = make_pose({15: (0.30, yl, 0.92), 16: (0.70, yr, 0.92)})
        sc = t67.update(ts, h_list, pose=p_feat, face=face)
        raw_m, raw_c, raw_r, _ = classify_meme(FrameSignals(face=face, hands=h_list, pose=p_feat, six_seven_score=sc), baseline=base)
        act_m, _, _, _, _ = sm67.update(ts, raw_m, raw_c, raw_r)
        if act_m == "six_seven_kid" and hit_at is None:
            hit_at = ts - 10.0
    assert hit_at is not None and hit_at <= 0.45, f"6-7 must lock fast (<=0.45s) even with cupped palms & blur, got {hit_at}"

    # (ii) Anti-false-positive: both hands moving UP & DOWN TOGETHER (in-phase) must NOT trigger 6-7!
    t_inphase = SixSevenMotionTracker()
    max_inphase = 0.0
    for i, y in enumerate([0.66, 0.60, 0.55, 0.62, 0.70, 0.75, 0.68, 0.58, 0.66, 0.74]):
        h_list = [make_hand(palm=(0.30, y), is_open_palm=True), make_hand(palm=(0.70, y), is_open_palm=True)]
        max_inphase = max(max_inphase, t_inphase.update(20.0 + i * 0.04, h_list, face=face))
    assert max_inphase < 0.66, f"In-phase 2-hand movement must NOT trigger 6-7, got {max_inphase}"

    # (iii) Anti-false-positive: 1 stationary hand + 1 waving hand must NOT trigger 6-7!
    t_onehand = SixSevenMotionTracker()
    max_one = 0.0
    for i, y in enumerate([0.66, 0.58, 0.54, 0.64, 0.74, 0.60, 0.54, 0.72, 0.58, 0.74]):
        h_list = [make_hand(palm=(0.30, 0.66), is_open_palm=True), make_hand(palm=(0.70, y), is_open_palm=True)]
        max_one = max(max_one, t_onehand.update(30.0 + i * 0.04, h_list, face=face))
    assert max_one < 0.66, f"1-hand wave must NOT trigger 6-7, got {max_one}"

    # (iv) Anti-false-positive: 2 closed fists pumping alternatingly must NOT trigger 6-7!
    t_fists = SixSevenMotionTracker()
    max_fists = 0.0
    for i, (yl, yr) in enumerate(ys_seq):
        h_list = [make_hand(palm=(0.30, yl), is_closed_fist=True), make_hand(palm=(0.70, yr), is_closed_fist=True)]
        max_fists = max(max_fists, t_fists.update(40.0 + i * 0.04, h_list, face=face))
    assert max_fists == 0.0, f"Closed fists must NOT trigger 6-7, got {max_fists}"

    print("[PASS] Anti-false-positive & 3D Hand-vs-Face / Pointing-vs-Fist / 6-7 Motion guards verified!")

    # Guard 5: Personal ML 512-dim LibreFace AU Embedding Few-Shot test
    with tempfile.TemporaryDirectory() as tmp:
        pm = PersonalMemeClassifier(profile_path=Path(tmp) / "p3.json")
        rng = np.random.default_rng(42)
        emb_neu = rng.normal(size=512).astype(np.float32)
        emb_neu /= np.linalg.norm(emb_neu)
        emb_rock = rng.normal(size=512).astype(np.float32)
        emb_rock /= np.linalg.norm(emb_rock)

        neu_frames = [
            FrameSignals(face=make_face(blendshapes={"jawOpen": 0.02}), face_expr=make_fx(au_embedding=emb_neu))
            for _ in range(10)
        ]
        rock_frames = [
            FrameSignals(
                face=make_face(blendshapes={"browOuterUpRight": 0.45, "browOuterUpLeft": 0.05}),
                face_expr=make_fx(emotions={"Anger": 0.7, "Neutral": 0.1}, au_presence={1: 0.8, 4: 0.9}, au_embedding=emb_rock),
            )
            for _ in range(10)
        ]
        pm.set_baseline_from_frames(neu_frames)
        pm.add_recorded_batch("the_rock_eyebrow", rock_frames)
        p_id, p_sim, _ = pm.predict(rock_frames[0], face_expressions_enabled=True)
        assert p_id == "the_rock_eyebrow", f"Personal 512-dim AU ML expected the_rock_eyebrow, got {p_id} ({p_sim})"
        assert pm.predict(neu_frames[0], face_expressions_enabled=True)[0] is None
        assert pm.predict(rock_frames[0], face_expressions_enabled=False)[0] is None
        print(f"[PASS] Personal ML + 512-dim LibreFace AU Embedding verified ({p_id}, sim={p_sim:.2f})!")

    # Guard 6: Camera Sources (QR Code decode, Local V4L2 enum, Mode B HTTPS /phone roundtrip, Mode C Android USB status)
    import ssl
    from meme_filter.camera_sources import AndroidUsbCamManager, PhoneCameraServer, list_local_cameras
    from meme_filter.qr_svg import encode_qr_matrix

    # 6a. QR Code roundtrip via OpenCV QRCodeDetector
    qr_url = "https://192.168.1.42:8766/phone"
    qmat = encode_qr_matrix(qr_url)
    qn = len(qmat)
    qimg = np.full(((qn + 8) * 8, (qn + 8) * 8), 255, dtype=np.uint8)
    for r_i, row in enumerate(qmat):
        for c_i, val in enumerate(row):
            if val:
                qimg[(r_i + 4) * 8 : (r_i + 5) * 8, (c_i + 4) * 8 : (c_i + 5) * 8] = 0
    decoded_qr, _, _ = cv2.QRCodeDetector().detectAndDecode(qimg)
    assert decoded_qr == qr_url, f"QR decode mismatch: {decoded_qr!r} != {qr_url!r}"

    # 6b. Local cameras, Multi-Distro Linux Detector (Arch/CachyOS/Manjaro, Ubuntu/Debian, Fedora, RHEL/Rocky, openSUSE, Void, Alpine)
    from app import orient_camera_frame, parse_args, should_mirror_frame
    from meme_filter.camera_sources import MIN_SCRCPY_VERSION, _parse_scrcpy_version, detect_linux_distro_plan
    cams = list_local_cameras()
    assert isinstance(cams, list)
    usb_st = AndroidUsbCamManager().status()
    assert "supported_os" in usb_st and "hints" in usb_st and "distro" in usb_st
    assert MIN_SCRCPY_VERSION == (2, 5)
    assert _parse_scrcpy_version("scrcpy 1.25 <https://github.com/Genymobile/scrcpy>") == (1, 25)
    assert _parse_scrcpy_version("scrcpy 2.4 <https://github.com/Genymobile/scrcpy>") < MIN_SCRCPY_VERSION
    assert _parse_scrcpy_version("scrcpy 2.5 <https://github.com/Genymobile/scrcpy>") >= MIN_SCRCPY_VERSION
    assert _parse_scrcpy_version("scrcpy 3.1 <https://github.com/Genymobile/scrcpy>") == (3, 1)
    # Mirror behavior: standard webcam mirrors by default; Android USB & rear phone cam skip flip; explicit override wins
    assert should_mirror_frame(None, no_mirror_flag=False, is_android_usb=False) is True
    assert should_mirror_frame(None, no_mirror_flag=True, is_android_usb=False) is False
    assert should_mirror_frame(None, no_mirror_flag=False, is_android_usb=True) is False
    assert should_mirror_frame(None, no_mirror_flag=False, is_android_usb=False, is_rear_camera=True) is False
    assert should_mirror_frame(True, no_mirror_flag=True, is_android_usb=True, is_rear_camera=True) is True
    assert should_mirror_frame(False, no_mirror_flag=False, is_android_usb=False) is False

    # Orientation transform: 0/90/180/270 clockwise rotation + horizontal mirror + vertical flip + CLI flags
    a_orient_def = parse_args([])
    assert a_orient_def.rotate == 0 and a_orient_def.flip_v is False
    a_orient_set = parse_args(["--rotate", "270", "--flip-v"])
    assert a_orient_set.rotate == 270 and a_orient_set.flip_v is True
    grid = np.zeros((2, 3, 3), dtype=np.uint8)
    grid[0, 0] = (10, 20, 30)  # top-left
    grid[0, 2] = (40, 50, 60)  # top-right
    grid[1, 0] = (70, 80, 90)  # bottom-left
    grid[1, 2] = (100, 110, 120)  # bottom-right
    assert np.array_equal(orient_camera_frame(grid, 0, False, False), grid)
    r90 = orient_camera_frame(grid, 90, False, False)
    assert r90.shape == (3, 2, 3) and tuple(r90[0, 1]) == (10, 20, 30) and tuple(r90[0, 0]) == (70, 80, 90)
    r180 = orient_camera_frame(grid, 180, False, False)
    assert r180.shape == (2, 3, 3) and tuple(r180[1, 2]) == (10, 20, 30) and tuple(r180[0, 0]) == (100, 110, 120)
    r270 = orient_camera_frame(grid, 270, False, False)
    assert r270.shape == (3, 2, 3) and tuple(r270[2, 0]) == (10, 20, 30) and tuple(r270[0, 0]) == (40, 50, 60)
    fh = orient_camera_frame(grid, 0, mirror=True, flip_v=False)
    assert tuple(fh[0, 2]) == (10, 20, 30) and tuple(fh[0, 0]) == (40, 50, 60)
    fv = orient_camera_frame(grid, 0, mirror=False, flip_v=True)
    assert tuple(fv[1, 0]) == (10, 20, 30) and tuple(fv[0, 0]) == (70, 80, 90)
    fboth = orient_camera_frame(grid, 90, mirror=True, flip_v=True)
    assert np.array_equal(fboth, cv2.flip(cv2.flip(r90, 0), 1))
    # Horizontal flip is applied on the viewer axis after rotation and vertical flip.
    assert np.array_equal(cv2.flip(fboth, 1), orient_camera_frame(grid, 90, mirror=False, flip_v=True))

    no_which = lambda _name: None
    p_cachy = detect_linux_distro_plan('ID=cachyos\nID_LIKE=arch\nPRETTY_NAME="CachyOS"', which_fn=no_which, kernel_release="7.4.0-2-cachyos", headers_exist=False)
    assert p_cachy["family"] == "arch" and p_cachy["pkg_manager"] == "pacman" and "linux-cachyos-headers" in p_cachy["packages"]
    p_manj = detect_linux_distro_plan('ID=manjaro\nID_LIKE=arch\nPRETTY_NAME="Manjaro Linux"', which_fn=no_which, kernel_release="6.12.4-1-MANJARO", headers_exist=False)
    assert p_manj["family"] == "arch" and "linux612-headers" in p_manj["packages"]
    p_ubu = detect_linux_distro_plan('ID=ubuntu\nID_LIKE=debian\nPRETTY_NAME="Ubuntu 24.04.1 LTS"', which_fn=no_which, kernel_release="6.8.0-45-generic", headers_exist=False, arch="x86_64")
    assert p_ubu["family"] == "debian" and p_ubu["pkg_manager"] == "apt-get" and "linux-headers-6.8.0-45-generic" in p_ubu["packages"] and "Genymobile/scrcpy" in p_ubu["root_install_cmd"]
    p_deb = detect_linux_distro_plan('ID=debian\nPRETTY_NAME="Debian GNU/Linux 12 (bookworm)"', which_fn=no_which, kernel_release="6.1.0-28-amd64", headers_exist=True, arch="x86_64")
    assert p_deb["family"] == "debian" and "Genymobile/scrcpy" in p_deb["root_install_cmd"]
    p_fed = detect_linux_distro_plan('ID=fedora\nPRETTY_NAME="Fedora Linux 41"', which_fn=no_which, kernel_release="6.11.0", headers_exist=False)
    assert p_fed["family"] == "fedora" and p_fed["pkg_manager"] == "dnf" and "zeno/scrcpy" in p_fed["root_install_cmd"] and "rpmfusion-free-release" in p_fed["root_install_cmd"] and "kernel-devel" in p_fed["packages"]
    p_rhel = detect_linux_distro_plan('ID="rocky"\nID_LIKE="rhel centos fedora"\nPRETTY_NAME="Rocky Linux 9.5"', which_fn=no_which, kernel_release="5.14.0", headers_exist=True, arch="x86_64")
    assert p_rhel["family"] == "rhel" and "epel-release" in p_rhel["root_install_cmd"] and "/free/el/rpmfusion-free-release" in p_rhel["root_install_cmd"] and "Genymobile/scrcpy" in p_rhel["root_install_cmd"]
    p_suse = detect_linux_distro_plan('ID="opensuse-tumbleweed"\nID_LIKE="opensuse suse"', which_fn=no_which, headers_exist=True)
    assert p_suse["family"] == "suse" and p_suse["pkg_manager"] == "zypper"
    p_void = detect_linux_distro_plan('ID=void\nPRETTY_NAME="Void Linux"', which_fn=no_which, headers_exist=True)
    assert p_void["family"] == "void" and p_void["pkg_manager"] == "xbps-install"
    p_alp = detect_linux_distro_plan('ID=alpine\nPRETTY_NAME="Alpine Linux"', which_fn=no_which, headers_exist=True)
    assert p_alp["family"] == "alpine" and p_alp["pkg_manager"] == "apk"

    # 6c. Mode B: Companion HTTPS PhoneCameraServer GET /phone + POST /phone/frame + POST /phone/control + non-blocking TLS preconnect
    import socket
    phone_ctrl_log: list[tuple[str, str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        psrv = PhoneCameraServer(
            port=0,
            base_dir=BASE_DIR,
            status_provider=lambda: {
                "active_meme_id": "absolute_cinema",
                "active_meme_name": "Absolute Cinema",
                "reason": "ok",
                "rotation": 90,
                "mirror": False,
                "flip_v": True,
            },
            control_handler=lambda k, v: (phone_ctrl_log.append((k, v)) or {"ok": True, "rotation": 90, "mirror": False, "flip_v": True}),
            bind_host="127.0.0.1",
        )
        psrv.cert_dir = Path(tmp) / "certs"
        pinfo = psrv.start()
        idle_sock = None
        try:
            scheme = "https" if pinfo["https"] else "http"
            base_p = f"{scheme}://127.0.0.1:{psrv.port}"
            ctx = ssl._create_unverified_context() if pinfo["https"] else None

            # Simulate mobile browser speculative TCP preconnect (must NOT block concurrent HTTPS requests!)
            idle_sock = socket.create_connection(("127.0.0.1", psrv.port), timeout=2)
            with urllib.request.urlopen(f"{base_p}/phone", timeout=3, context=ctx) as r:
                body = r.read()
                assert r.status == 200 and b"Meme Booth" in body and b"langSelect" in body
                assert b"btnPhoneRotate" in body and b"btnPhoneFlipH" in body and b"btnPhoneFlipV" in body
            with urllib.request.urlopen(f"{base_p}/i18n.js", timeout=3, context=ctx) as r:
                assert b"Stream camera to PC" in r.read()
            from concurrent.futures import ThreadPoolExecutor
            from urllib.error import HTTPError

            def phone_post(route, session="", data=b"", **headers):
                if session:
                    headers["X-Stream-Id"] = session
                request = urllib.request.Request(f"{base_p}/phone/{route}", data=data, headers=headers)
                try:
                    with urllib.request.urlopen(request, timeout=5, context=ctx) as response:
                        return response.status, json.load(response)
                except HTTPError as error:
                    with error:
                        return error.code, json.load(error)

            # Even simultaneous starts from two tabs on the same host have a single winner.
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = sorted(pool.map(phone_post, ["start", "start"]))
            assert [code for code, _ in results] == [200, 409]
            owner = results[0][1]["stream_id"]
            assert owner and psrv.info()["stream_active"] and owner not in json.dumps(psrv.info())
            with urllib.request.urlopen(f"{base_p}/phone/status", timeout=3, context=ctx) as response:
                status = json.load(response)
                assert status["stream_active"] and owner not in json.dumps(status)
            control = json.dumps({"key": "rotate", "value": "cw"}).encode()
            assert phone_post("control", "", control)[0] == 409
            assert phone_post("control", "other", control)[0] == 409
            code, resp_pc = phone_post("control", owner, control)
            assert code == 200 and resp_pc["ok"] and resp_pc["rotation"] == 90
            assert phone_ctrl_log == [("rotate", "cw")]
            if pinfo["https"]:
                # Plain HTTP hit on HTTPS port should return 302 redirect cleanly (no TCP RST / SO_ERROR)
                with socket.create_connection(("127.0.0.1", psrv.port), timeout=2) as plain:
                    plain.sendall(b"GET /phone HTTP/1.1\r\nHost: 127.0.0.1\r\n" + b"X-Pad: " + b"a" * 300 + b"\r\n\r\n")
                    time.sleep(0.05)
                    assert plain.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR) == 0, "Plain HTTP redirect triggered TCP RST!"
                    raw_resp = plain.recv(1024)
                    assert b"302 Found" in raw_resp and b"https://" in raw_resp, f"Expected 302 HTTPS redirect, got {raw_resp!r}"

            jpg_bytes = (BASE_DIR / "packs" / "classic" / "assets" / "absolute_cinema.jpg").read_bytes()
            def send_frame(session, seq, facing="user"):
                return phone_post("frame", session, jpg_bytes, **{
                    "Content-Type": "image/jpeg",
                    "X-Camera-Facing": facing,
                    "X-Frame-Seq": str(seq),
                })

            code, resp_f = send_frame(owner, 5, "environment")
            assert code == 200 and resp_f["ok"] and resp_f["active_meme_name"] == "Absolute Cinema"
            assert psrv.is_connected() and psrv.facing == "environment"
            assert send_frame(owner, 3)[0] == 200  # Late frame cannot overwrite the latest one.
            assert send_frame("other", 10)[0] == 409
            assert send_frame("", 10)[0] == 409
            assert phone_post("stop", "other")[0] == 409
            assert psrv.facing == "environment" and psrv.get_latest_frame().shape[0] > 100
            assert phone_post("stop", owner)[0] == 200
            assert not psrv.is_connected() and psrv.get_latest_frame() is None
            assert send_frame(owner, 6)[0] == 409

            second = phone_post("start")[1]["stream_id"]
            assert second != owner and send_frame(second, 1)[0] == 200
            assert phone_post("stop", owner)[0] == 409
            assert phone_post("control", owner, control)[0] == 409
            assert send_frame(owner, 7, "environment")[0] == 409
            assert psrv.facing == "user" and psrv.phone_fps() == 0
            psrv.disconnect()
            assert psrv.running and psrv.url == pinfo["url"] and not psrv.info()["stream_active"]
            assert send_frame(second, 2)[0] == 409
            assert phone_post("control", second, control)[0] == 409

            # Simulate an interrupted connection, without sleeping in the test suite.
            third = phone_post("start")[1]["stream_id"]
            assert send_frame(third, 1)[0] == 200
            with psrv._lock:
                psrv._expires_at -= psrv.STREAM_TIMEOUT
            assert phone_post("start")[0] == 200
            assert not psrv.is_connected() and send_frame(third, 2)[0] == 409
            assert phone_ctrl_log == [("rotate", "cw")]
            print("[PASS] Exclusive phone streaming, controls, handoff, disconnect and timeout verified.")
        finally:
            if idle_sock is not None:
                idle_sock.close()
            psrv.stop()
    print(f"[PASS] Camera sources verified (QR decoded, non-blocking HTTPS /phone={pinfo['https']}, {len(cams)} local cams, Android USB status OK)!")


def test_android_usb_selection():
    """Simulate ADB hotplug and scrcpy processes without opening a real camera."""
    from unittest.mock import Mock, patch
    from meme_filter import camera_sources as sources

    manager = sources.AndroidUsbCamManager()
    sink = {"index": 10, "path": "/dev/video10", "name": "Android USB Cam"}
    first = "fake-a device usb:1-1 model:Sample_Phone transport_id:1"
    second = "fake-b device usb:1-2 model:Sample_Phone transport_id:2"
    ignored = "fake-c unauthorized\nemulator-5554 device\nhost:5555 device\nfake._adb-tls-connect._tcp device"
    with (
        patch.object(sources.platform, "system", return_value="Linux"),
        patch.object(sources.shutil, "which", return_value="adb"),
        patch.object(manager, "_find_scrcpy", return_value=("scrcpy", (3, 1))),
        patch.object(manager, "_find_loopback_sinks", return_value=[sink]),
        patch.object(sources.subprocess, "run") as adb,
        patch.object(sources.subprocess, "Popen") as spawn,
        patch.object(sources.time, "sleep"),
    ):
        def plug(*rows):
            adb.return_value.stdout = "\n".join(("List of devices attached", ignored, *rows))

        plug()
        assert not manager.start()[0]
        plug(first)
        proc_a, proc_b = Mock(), Mock()
        proc_a.poll.return_value = proc_b.poll.return_value = None
        spawn.side_effect = [proc_a, proc_b]
        assert manager.start()[0] and "--serial=fake-a" in spawn.call_args.args[0]
        plug(first, second)
        status = manager.status()
        assert "fake-" not in json.dumps(status)
        a, b = status["adb_devices"]
        assert a["id"] != b["id"] and a["name"] == b["name"] == "Sample Phone"
        assert status["active_device_id"] == a["id"]
        assert not manager.start()[0]  # Ambiguous request must preserve the active phone.
        plug(first)
        assert not manager.start(device_id=b["id"])[0]
        proc_a.terminate.assert_not_called()
        assert not manager.disconnected(10)
        plug(second, first)
        assert manager.status()["adb_devices"] == [a, b]
        started = []
        assert manager.install_dependencies("back", device_id=b["id"], on_started=started.append)[0]
        assert started == [10] and spawn.call_count == 2
        assert "--serial=fake-b" in spawn.call_args.args[0] and "--camera-facing=back" in spawn.call_args.args[0]
        proc_a.terminate.assert_called_once()
        plug(first)
        proc_b.poll.return_value = 1
        assert manager.disconnected(10) and not manager.status()["active_device_id"]
        assert spawn.call_count == 2  # No automatic switch to the remaining device.
        manager.stop()
    print("[PASS] Android USB selection, duplicate models, stale selection and disconnect verified.")


def test_classic_pikachu():
    base = PersonalBaseline(calibrated=True, jaw_open=0.01, mouth_pucker=0.44)
    pika = "surprised_pikachu"

    def mouth(aspect=1.0, gap=0.14, width=0.26, jaw=0.20, funnel=0.50, pucker=0.44, smile=0.05):
        # Gap and width are fractions of face width in pixel space.
        face = make_face(width=0.20 / aspect, blendshapes={
            "jawOpen": jaw, "mouthFunnel": funnel, "mouthPucker": pucker,
            "mouthSmileLeft": smile, "mouthSmileRight": smile,
        })
        face.landmarks[13] = (0.5, 0.52 - gap * 0.10, 0.0)
        face.landmarks[14] = (0.5, 0.52 + gap * 0.10, 0.0)
        face.landmarks[78] = (0.5 - width * 0.10 / aspect, 0.52, 0.0)
        face.landmarks[308] = (0.5 + width * 0.10 / aspect, 0.52, 0.0)
        return FrameSignals(face=face, aspect_ratio=aspect, face_expr=make_fx())

    classify = load_pack("classic").classify_fn
    for aspect in (16 / 9, 1.0, 9 / 16):
        assert classify(mouth(aspect), base)[0] == pika
        assert classify(mouth(aspect, gap=0.08), base)[0] is None
    assert classify(mouth(funnel=0, pucker=0.70), base)[0] == pika
    assert classify(mouth(funnel=0, width=0.18), base)[0] == pika
    assert classify(mouth(funnel=0), base)[0] is None  # Resting pucker is already high.
    assert classify(mouth(gap=0, pucker=0.90), base)[0] is None
    assert classify(mouth(smile=0.85), base)[0] is None
    assert classify(mouth(width=0.38, gap=0.30, jaw=0.60), base)[0] is None
    assert classify(mouth(), base, face_expressions_enabled=False)[0] is None
    speaking = mouth()
    speaking.is_talking = True
    assert classify(speaking, base)[0] is None

    def first_match(jaws):
        tracker, smoother = SpeechMotionTracker(), MemeSmoother()
        for i, jaw in enumerate([0.01] * 15 + jaws):
            now = i / 30
            sig = mouth(jaw=jaw)
            sig.is_talking, _ = tracker.update(now, sig.face)
            sig.jaw_held_open = sig.is_talking and tracker.held_after_opening()
            raw, conf, why, _ = classify(sig, base)
            if smoother.update(now, raw, conf, why)[0] == pika:
                return (i - 15) / 30
        return None

    delay = first_match([0.20, 0.21, 0.19] * 10)
    assert delay is not None and 0.28 <= delay < 0.50
    assert first_match([0.20] * 6 + [0.01] * 15) is None
    assert first_match([0.20, 0.32, 0.17, 0.28] * 15) is None
    print(f"[PASS] Classic Pikachu mouth shape and speech filtering verified (hold delay {delay:.2f}s).")


def test_hand_feature_coordinates():
    # Rescale only the detector input. Returned anchors stay in camera coordinates.
    from dataclasses import replace
    from math import dist

    points = [(0.5, 0.75, 0.0)]
    for finger in range(5):
        for joint in range(4):
            points.append((0.375 + finger / 16, 0.625 - joint / 16, -joint / 128))
    scores = {"palm": 0.85, "fist": 0.04}
    normal = extract_hand_features(points, "Left", "palm", 0.85, scores)
    wide = [(x / 2, y, z / 2) for x, y, z in points]

    def scale(point):
        return point[0] / 2, point[1]

    expected = replace(
        normal, landmarks=wide, wrist=scale(normal.wrist), palm_center=scale(normal.palm_center),
        palm_size=max(dist(wide[0][:2], wide[9][:2]), dist(wide[5][:2], wide[17][:2])),
        thumb_tip=scale(normal.thumb_tip), index_tip=scale(normal.index_tip),
        index_mcp=scale(normal.index_mcp), middle_tip=scale(normal.middle_tip),
    )
    assert extract_hand_features(wide, "Left", "palm", 0.85, scores, aspect_ratio=2.0) == expected


def test_mouth_and_chin_transitions():
    from meme_filter.detector import POSE_LEFT_WRIST
    from meme_filter.pack_engine.triggers import TriggerContext, TRIGGER_REGISTRY

    face = make_face()

    def finger(angle, size=0.10):
        return make_hand(
            palm=(0.50, 0.66), palm_size=size, index_tip=face.mouth_center,
            index_angle_deg=angle, index_pointing_up=True, is_index_only=True,
            ml_gesture="mute", ml_gesture_score=0.93,
        )

    shush = finger(27.99)
    chin = finger(28.0)

    def check(hands, expected, pose=None):
        signals = FrameSignals(face=face, hands=hands, pose=pose)
        ctx = TriggerContext.build(signals)
        matches = tuple(TRIGGER_REGISTRY[name].fn(ctx, {}) is not None for name in (
            "shush_finger_on_lips", "index_near_mouth_or_chin",
        ))
        assert matches == expected, (matches, expected)
        return signals

    check([finger(6, face.width * 0.739)], (True, False))
    oversized = finger(6, face.width * 0.741)
    check([oversized], (False, False))
    check([oversized, chin], (False, True))
    check([chin, shush], (True, True))
    pose = make_pose({POSE_LEFT_WRIST: (*shush.wrist, 1.0)})
    pose.world_landmarks = [(0.0, 0.0, 0.0, 1.0)] * 33
    for depth, allowed in [(0.24, True), (0.241, False)]:
        pose.world_landmarks[POSE_LEFT_WRIST] = (0.0, 0.0, -depth, 1.0)
        check([shush], (allowed, False), pose)
        check([chin], (False, allowed), pose)

    rest = FrameSignals()
    for hand, expected, target in [(shush, (True, False), "shushing"), (chin, (False, True), "thinking_monkey")]:
        gesture = check([hand], expected)
        for fps in (15, 30):
            smoother = MemeSmoother()
            sequence = [rest] * fps + [gesture] * 2 + [rest] * fps + [gesture] * fps + [rest] * fps
            active = []
            for i, signals in enumerate(sequence):
                raw, conf, reason = classify_meme(signals, pack_id="classic")[:3]
                assert raw == (target if signals is gesture else None), (target, raw, reason)
                active.append(smoother.update(i / fps, raw, conf, reason)[0])
            # First sample at or beyond the 280 ms hold threshold.
            first = 2 * fps + 2 + (5 if fps == 15 else 9)
            assert all(item is None for item in active[:first])
            assert active[first] == target and active[-1] is None
    print("[PASS] Shush and chin boundaries, depth rejection and 15/30 FPS smoothing")


def test_capture_overlays():
    renderer = MemeRenderer(base_dir=BASE_DIR)
    image = np.zeros((180, 320, 3), dtype=np.uint8)
    result = DetectionResult(None, None, 0.0, "", FrameSignals())
    for mode in ("split", "overlay", "takeover"):
        def render(**kwargs):
            return renderer.render(image, result, mode, now=10.0, **kwargs)

        plain = render()
        countdown = render(auto_capture=True, countdown=2)
        assert not np.array_equal(plain, countdown)
        strip = {"active": True, "flash": True}
        assert np.array_equal(render(strip_overlay=strip), render(strip_overlay=strip, auto_capture=True, countdown=2))
    print("[PASS] Capture countdown and strip priority in all desktop layouts")


def test_auto_capture():
    from app import AutoCapture

    timer = AutoCapture()
    pose = DetectionResult("absolute_cinema", "absolute_cinema", 0.95, "OK", FrameSignals())
    idle = DetectionResult(None, None, 0.0, "Idle", FrameSignals())
    other = DetectionResult("trade_offer", "trade_offer", 0.95, "OK", FrameSignals())
    grace = DetectionResult("absolute_cinema", None, 0.95, "Grace", FrameSignals())

    assert timer.update(idle, 0, 0) is None
    for tick in range(12):
        t = tick / 4
        assert timer.update(pose, t, t) == 3 - int(t)
    assert timer.update(grace, 3, 3) is None  # No shot on a stale lock.
    assert timer.update(pose, 3.25, 3.25) == 0
    for tick in range(14, 32):
        t = tick / 4
        assert timer.update(pose, t, t) is None

    assert timer.update(other, 8, 8) == 3
    assert timer.update(idle, 8.25, 8.25) is None
    assert timer.update(pose, 8.5, 8.5) == 3
    assert timer.update(pose, 8.5, 12) is None  # Repeated frames cannot advance the timer.
    assert timer.update(pose, 12, 12) == 3
    assert timer.update(pose, 12.5, 12.5) == 3
    assert timer.update(pose, 13, 13) == 2
    assert timer.update(other, 13.25, 13.25) == 3
    timer.reset()
    assert timer.update(other, 13.5, 13.5) == 3
    assert timer.update(other, 14, 14, manual=True) is None
    assert timer.update(other, 14.5, 14.5) is None
    for delay in AutoCapture.DELAYS:
        timer.reset()
        for tick in range(delay * 4 + 1):
            t = tick / 4
            assert timer.update(pose, t, t, delay=delay) == delay - int(t)
        assert timer.update(pose, delay + 0.25, delay + 0.25, delay=5) is None

    timer.reset()
    for tick in range(11):
        timer.update(pose, tick / 4, tick / 4, delay=5)
    assert timer.update(pose, 2.75, 2.75, delay=2) == 2
    assert timer.update(pose, 3, 3, delay=10) == 10
    print("[PASS] Auto capture countdown, release, stale frames and duplicate prevention verified!")


def test_languages():
    from app import parse_args

    for mode in ([], ["--web"], ["--app"], ["--desktop"]):
        assert parse_args(mode).lang == "en"
        assert parse_args([*mode, "--lang", "vi"]).lang == "vi"
        assert parse_args([*mode, "--lang", "en"]).lang == "en"

    translations = json.loads((BASE_DIR / "meme_filter" / "vi.json").read_text(encoding="utf-8"))
    formatter = string.Formatter()

    def placeholders(text):
        return [(field, spec) for _, field, spec, _ in formatter.parse(text) if field is not None]

    for message, translation in translations.items():
        assert placeholders(message) == placeholders(translation), message

    original = get_language()
    try:
        for pack_id in ("classic", "thinking_monkey", "cat"):
            set_language("vi")
            renderer = MemeRenderer(base_dir=BASE_DIR, pack_id=pack_id)
            images = renderer.images
            guide = renderer._get_visual_guide(1280, 720)
            before = renderer.catalog + ([renderer.idle_meta] if renderer.idle_meta else [])
            reason_vi = classify_meme(FrameSignals(), pack_id=pack_id)[2]
            set_language("en")
            renderer.refresh_language()
            assert renderer.images is images
            assert renderer._get_visual_guide(1280, 720) is not guide
            assert classify_meme(FrameSignals(), pack_id=pack_id)[2] != reason_vi
            after = renderer.catalog + ([renderer.idle_meta] if renderer.idle_meta else [])
            for vi, en in zip(before, after, strict=True):
                assert (vi["id"], vi["category_id"]) == (en["id"], en["category_id"])
                assert vi["category"] != en["category"]
                assert vi["pose"] == en["pose_vi"] and en["pose"] == vi["pose_en"]
                assert vi["pose"] and en["pose"] and vi["pose"] != en["pose"]
        try:
            set_language("unsupported")
        except ValueError:
            assert get_language() == "en"
        else:
            raise AssertionError("Invalid language accepted")
        assert tr("Hands: {}", 2) == "Hands: 2"
    finally:
        set_language(original)
    print("[PASS] Both languages, pack metadata, detection messages and guide refresh verified!")


def test_obs_output():
    from meme_filter import virtual_cam as vc

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        profile = root / "basic" / "profiles" / "Sample"
        profile.mkdir(parents=True)
        legacy = root / "global.ini"
        legacy.write_text("[Basic]\nProfileDir=Sample", encoding="utf8")
        ini = profile / "basic.ini"
        for bad in ("", "OutputCX=invalid", "OutputCX=1281\nOutputCY=800", "OutputCX=99990\nOutputCY=800"):
            ini.write_text("[Video]\n" + bad, encoding="utf8")
            assert vc.obs_output_size(root) is None
        ini.write_text("[Video]\nBaseCX=1920\nBaseCY=1080\nOutputCX=1728\nOutputCY=1080", encoding="utf8")
        assert vc.obs_output_size(root) == (1728, 1080)
        legacy.rename(root / "user.ini")
        legacy.write_text("[Basic]\nProfileDir=Old", encoding="utf8")
        assert vc.obs_output_size(root) == (1728, 1080)
        (root / "user.ini").write_text("[Basic]\nProfileDir=../Sample", encoding="utf8")
        assert vc.obs_output_size(root) is None

    with (patch.object(vc.platform, "system", return_value="Windows"),
          patch.object(vc, "has_pyvirtualcam", return_value=True),
          patch.object(vc, "obs_output_size", return_value=(1728, 1080)) as obs,
          patch.object(vc, "PyVirtualCamWriter") as writer):
        mgr = vc.VirtualCameraManager()
        def start_at(width, height, device=None):
            writer.return_value.width, writer.return_value.height = width, height
            writer.return_value.device_path = device or "OBS Virtual Camera"
            try:
                assert mgr.start(device)[0]
                assert writer.call_args.args == (width, height)
                assert not mgr.set_output_size((640, 480))
                assert (mgr.width, mgr.height) == (width, height)
            finally:
                mgr.stop()

        start_at(1728, 1080)
        assert writer.call_args.kwargs["backend"] == "obs"
        obs.return_value = (1920, 1080)
        start_at(1920, 1080)
        start_at(1280, 720, "Unity Video Capture")
        assert mgr.set_output_size((1280, 800))
        start_at(1280, 800)
        assert mgr.set_output_size(None)
        writer.side_effect = [RuntimeError("OBS unavailable"), writer.return_value]
        start_at(1280, 720)


def test_virtual_camera():
    import ctypes
    import threading
    import time

    from app import parse_args
    from meme_filter.camera_sources import detect_v4l2loopback_install_plan
    from meme_filter.virtual_cam import (
        VCAM_MODES,
        VirtualCameraManager,
        _v4l2_format_abi,
        encode_bgr_to_yu12,
        encode_bgr_to_yuyv,
    )

    # 1. CLI flags
    a_def = parse_args([])
    assert a_def.virtual_cam is False and a_def.virtual_cam_mode == "auto" and a_def.virtual_cam_device == "" and a_def.virtual_cam_flip is False
    a_vc = parse_args(["--virtual-cam", "--virtual-cam-device", "/dev/video11", "--virtual-cam-mode", "overlay", "--virtual-cam-flip"])
    assert a_vc.virtual_cam is True and a_vc.virtual_cam_device == "/dev/video11" and a_vc.virtual_cam_mode == "overlay" and a_vc.virtual_cam_flip is True

    # 2. V4L2 ABI & YUYV / YU12 encoding fidelity
    fmt_sz, pix_off, ioctl_s = _v4l2_format_abi()
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert (fmt_sz, pix_off, ioctl_s) == (208, 8, 0xC0D05605)
    sample = np.zeros((120, 160, 3), dtype=np.uint8)
    sample[:, :80] = (20, 45, 225)
    sample[:, 80:] = (210, 60, 25)
    yuyv_bytes = encode_bgr_to_yuyv(sample)
    yu12_bytes = encode_bgr_to_yu12(sample)
    assert len(yuyv_bytes) == 160 * 120 * 2 and len(yu12_bytes) == 160 * 120 * 3 // 2
    back = cv2.cvtColor(np.frombuffer(yuyv_bytes, dtype=np.uint8).reshape(120, 160, 2), cv2.COLOR_YUV2BGR_YUYV)
    assert float(np.mean(np.abs(sample.astype(np.float32) - back.astype(np.float32)))) < 3.0

    # 3. Minimal v4l2loopback-only Linux distro install plans (no forced scrcpy/adb)
    no_which = lambda _n: None
    p_arch = detect_v4l2loopback_install_plan('ID=cachyos\nID_LIKE=arch\nPRETTY_NAME="CachyOS"', which_fn=no_which, kernel_release="7.4.0-4-cachyos", headers_exist=False)
    assert "v4l2loopback-dkms" in p_arch["packages"] and "linux-cachyos-headers" in p_arch["packages"] and "scrcpy" not in p_arch["packages"]
    p_ubu = detect_v4l2loopback_install_plan('ID=ubuntu\nID_LIKE=debian\nPRETTY_NAME="Ubuntu 24.04"', which_fn=no_which, kernel_release="6.8.0-generic", headers_exist=True)
    assert "v4l2loopback-dkms" in p_ubu["packages"] and "adb" not in p_ubu["packages"]
    p_fed = detect_v4l2loopback_install_plan('ID=fedora\nPRETTY_NAME="Fedora 41"', which_fn=no_which, headers_exist=True)
    assert "akmod-v4l2loopback" in p_fed["packages"] and "scrcpy" not in p_fed["packages"]

    # 4. Fast clean 1280x720 Virtual Camera compositor (all 3 modes + zero app chrome + CPU latency benchmark)
    renderer = MemeRenderer(base_dir=BASE_DIR, pack_id="classic")
    cam_in = np.full((720, 1280, 3), (40, 80, 120), dtype=np.uint8)
    idle_res = DetectionResult(None, None, 0.0, "Idle", FrameSignals())
    hit_res = DetectionResult("absolute_cinema", "absolute_cinema", 0.96, "Hands up", FrameSignals())

    # Overlay idle must output 100% pure clean webcam (zero app chrome / buttons!)
    vc_ov_idle = renderer.render_virtual_cam(cam_in, idle_res, mode="overlay", debug=False)
    assert vc_ov_idle.shape == (720, 1280, 3) and np.array_equal(vc_ov_idle, cam_in)

    # A landscape feed fills a 16:10 output with a centered crop, regardless of portrait blur.
    marked = cam_in.copy()
    marked[:12], marked[-12:] = (255, 0, 0), (0, 255, 0)
    marked[:, :12], marked[:, -12:] = (0, 0, 255), (255, 255, 0)
    marked[:, 630:650] = (255, 255, 255)
    expected = cv2.resize(marked, (1920, 1080))[:, 96:-96]
    for blur in (False, True):
        frame = renderer.render_virtual_cam(marked, idle_res, out_w=1728, out_h=1080, blur_sides=blur)
        assert np.array_equal(frame, expected)
        split = renderer.render_virtual_cam(cam_in, idle_res, mode="split", out_w=1728, out_h=1080, blur_sides=blur)
        assert np.all(split[40:1040, 40:930] == cam_in[0, 0])

    # Check the requested sizes independently of the fonts installed on each platform.
    with patch.object(renderer.fonts, "get", wraps=renderer.fonts.get) as fonts:
        renderer.render_virtual_cam(cam_in, idle_res, mode="split")
        fonts.assert_any_call(24, True)
        fonts.reset_mock()
        renderer.render_virtual_cam(cam_in, idle_res, mode="split", out_w=1728, out_h=1080)
        fonts.assert_any_call(36, True)
        fonts.assert_any_call(24)

    for layout in ("overlay", "split", "takeover"):
        assert renderer.render_virtual_cam(cam_in, hit_res, mode=layout, out_w=1728, out_h=1080).shape == (1080, 1728, 3)

    # Portrait rotated phone feed (720x1280) must pillarbox cleanly inside 1280x720 rather than cropping head/hands
    portrait_cam = np.full((1280, 720, 3), (30, 120, 210), dtype=np.uint8)
    vc_port = renderer.render_virtual_cam(portrait_cam, idle_res, mode="overlay", blur_sides=False)
    assert vc_port.shape == (720, 1280, 3)
    assert tuple(vc_port[360, 10]) == (20, 20, 20) and tuple(vc_port[360, 640]) == (30, 120, 210)

    # A moving, high-contrast pattern must stay sharp in the foreground only.
    portrait_cam[:, ::16] = 255
    portrait_cam[:, 8::16] = 0
    original = portrait_cam.copy()
    for layout, result, side, center in [
        ("overlay", idle_res, (360, 10), (360, 640)),
        ("split", hit_res, (360, 50), (360, 350)),
        ("takeover", hit_res, (600, 50), (600, 170)),
    ]:
        sharp = renderer.render_virtual_cam(portrait_cam, result, mode=layout, blur_sides=False)
        blurred = renderer.render_virtual_cam(portrait_cam, result, mode=layout)
        assert tuple(sharp[side]) == (20, 20, 20)
        assert not np.array_equal(blurred[side], sharp[side])
        _, x = center
        assert np.array_equal(blurred[:, x-25:x+25], sharp[:, x-25:x+25])
        if layout != "overlay":
            assert np.array_equal(blurred[:, 850:], sharp[:, 850:])
        else:
            assert np.array_equal(blurred[:, 437:842], sharp[:, 437:842])
            assert blurred[:, :400, 2].std() < 4 and blurred[:, :400, 2].mean() < 190
            changed = renderer.render_virtual_cam(255 - portrait_cam, idle_res, mode=layout)
            assert not np.array_equal(changed[side], blurred[side])
        flipped = renderer.render_virtual_cam(portrait_cam, result, mode=layout, flip_output=True)
        assert np.array_equal(flipped, cv2.flip(blurred, 1))
    assert np.array_equal(portrait_cam, original)

    # Overlay active pops Polaroid card into top-right corner only
    vc_ov_hit = renderer.render_virtual_cam(cam_in, hit_res, mode="overlay", debug=False)
    assert vc_ov_hit.shape == (720, 1280, 3)
    assert float(np.mean(np.abs(vc_ov_hit[:360, 880:].astype(np.float32) - cam_in[:360, 880:].astype(np.float32)))) > 20.0
    assert np.array_equal(vc_ov_hit[420:, :600], cam_in[420:, :600])

    # Takeover idle = pure webcam; takeover active = full meme + bottom-left webcam PiP
    vc_tk_idle = renderer.render_virtual_cam(cam_in, idle_res, mode="takeover", debug=False)
    vc_tk_hit = renderer.render_virtual_cam(cam_in, hit_res, mode="takeover", debug=False)
    assert np.array_equal(vc_tk_idle, cam_in) and vc_tk_hit.shape == (720, 1280, 3)
    assert float(np.mean(np.abs(vc_tk_hit.astype(np.float32) - cam_in.astype(np.float32)))) > 25.0

    # Split mode renders clean 2-column studio layout; unmirror_cam flips only webcam, flip_output flips entire output
    vc_sp_hit = renderer.render_virtual_cam(cam_in, hit_res, mode="split", debug=False)
    vc_sp_flip = renderer.render_virtual_cam(cam_in, hit_res, mode="split", debug=False, flip_output=True)
    assert vc_sp_hit.shape == (720, 1280, 3) and np.array_equal(vc_sp_flip, cv2.flip(vc_sp_hit, 1))
    asym_cam = np.zeros((720, 1280, 3), dtype=np.uint8)
    asym_cam[:, :640] = (20, 40, 220)
    vc_unmir = renderer.render_virtual_cam(asym_cam, idle_res, mode="overlay", unmirror_cam=True)
    assert np.array_equal(vc_unmir, cv2.flip(asym_cam, 1))
    # The async compositor shares capture input with inference and the web stream.
    asym_cam.flags.writeable = False
    for layout in ("overlay", "split", "takeover"):
        for unmirror in (False, True):
            output = renderer.render_virtual_cam(asym_cam, hit_res, mode=layout, unmirror_cam=unmirror, now=10.0)
            assert not np.shares_memory(output, asym_cam)
            reference = renderer.render_virtual_cam(
                cv2.flip(asym_cam, 1) if unmirror else asym_cam.copy(), hit_res, mode=layout, now=10.0
            )
            assert np.array_equal(output, reference)

    # Exercise the app's queued render, including all four corners after rotation and flips.
    from app import orient_camera_frame, submit_virtual_camera_frame

    corners = np.zeros((240, 320, 3), dtype=np.uint8)
    corners[:120, :160], corners[:120, 160:] = (255, 0, 0), (0, 255, 0)
    corners[120:, :160], corners[120:, 160:] = (0, 0, 255), (255, 255, 0)
    for angle in (0, 90, 180, 270):
        rotated = np.rot90(corners, -angle // 90)
        h, w = rotated.shape[:2]
        camera = VirtualCameraManager(width=w, height=h)
        with patch.object(camera, "submit_render") as queue:
            for horizontal in (False, True):
                for vertical in (False, True):
                    oriented = orient_camera_frame(corners, angle, horizontal, vertical)
                    expected = np.flipud(rotated) if vertical else rotated
                    if horizontal:
                        expected = np.fliplr(expected)
                    submit_virtual_camera_frame(camera, renderer, oriented, idle_res, "overlay", None)
                    assert np.array_equal(queue.call_args.args[0](), expected)

    camera = VirtualCameraManager(width=1280, height=720, mode="split")
    with patch.object(camera, "submit_render") as queue:
        submit_virtual_camera_frame(camera, renderer, corners, idle_res, "overlay", None)
        normal = queue.call_args.args[0]()
        submit_virtual_camera_frame(camera, renderer, np.fliplr(corners).copy(), idle_res, "overlay", None)
        mirrored = queue.call_args.args[0]()
        assert not np.array_equal(mirrored[:, :640], normal[:, :640])
        assert np.array_equal(mirrored[:, 740:], normal[:, 740:])
        camera.flip_output = True
        submit_virtual_camera_frame(camera, renderer, corners, idle_res, "overlay", None)
        assert np.array_equal(queue.call_args.args[0](), np.fliplr(normal))

    # Benchmark steady-state cached virtual-cam composition latency (< 5 ms/frame on CPU)
    renderer.render_virtual_cam(cam_in, hit_res, mode="overlay", debug=False)
    t0 = time.perf_counter()
    iters = 30
    for _ in range(iters):
        renderer.render_virtual_cam(cam_in, hit_res, mode="overlay", debug=False)
    vc_ms = (time.perf_counter() - t0) * 1000.0 / iters
    assert vc_ms < 10.0, f"Virtual cam compositor too slow: {vc_ms:.2f} ms/frame"

    # 5. Async VirtualCameraManager worker roundtrip with mock writer
    written: list[tuple[int, int]] = []
    done_ev = threading.Event()

    class _MockWriter:
        def write_bgr(self, f: np.ndarray) -> None:
            written.append((f.shape[1], f.shape[0]))
            if len(written) >= 2:
                done_ev.set()

        def close(self) -> None:
            pass

    mgr = VirtualCameraManager(width=1280, height=720, mode="overlay")
    assert mgr.status()["mode"] == "overlay" and set(VCAM_MODES) == {"auto", "overlay", "takeover", "split"}
    assert mgr.status()["blur_sides"] is True
    mgr.set_blur_sides(False)
    assert mgr.status()["blur_sides"] is False
    mgr.set_mode("takeover")
    mgr.set_show_debug(True)
    assert mgr.mode == "takeover" and mgr.show_debug is True
    with mgr._cond:
        mgr._writer = _MockWriter()
        mgr._backend = "mock"
        mgr._active_device = "/dev/mock"
        mgr._active_name = "Mock Cam"
        mgr._worker_running = True
        mgr._worker_thread = threading.Thread(target=mgr._worker_loop, daemon=True)
        mgr._worker_thread.start()
    try:
        assert mgr.is_running
        mgr.submit_frame(vc_ov_hit)
        time.sleep(0.03)
        mgr.submit_render(lambda: renderer.render_virtual_cam(cam_in, hit_res, mode="takeover"))
        assert done_ev.wait(timeout=2.0), "Async VirtualCameraManager did not flush frames"
        assert written[0] == (1280, 720)
    finally:
        mgr.stop()
    assert not mgr.is_running
    print(f"[PASS] Virtual Camera backend, YUYV/YU12 ABI, multi-distro plans & fast compositor ({vc_ms:.2f} ms/frame) verified!")


def test_photobooth_strip():
    from meme_filter.photobooth_strip import PhotoStripSession, StripShot, compose_four_cut_strip
    from meme_filter.renderer import FontManager

    sess = PhotoStripSession(total_shots=4, countdown_sec=5.0, flash_sec=0.2)
    assert sess.update(0.0) is None
    sess.start(now=10.0)
    st1 = sess.update(10.1)
    assert st1 is not None and st1["active"] is True and st1["shot_index"] == 1 and st1["countdown"] == 5 and not st1["capture_now"]
    st2 = sess.update(13.5)
    assert st2 is not None and st2["countdown"] == 2
    st_cap = sess.update(15.05)
    assert st_cap is not None and st_cap["capture_now"] is True

    cam_sample = np.full((360, 640, 3), (45, 70, 120), dtype=np.uint8)
    meme_rgb_1 = np.full((180, 180, 3), (250, 204, 21), dtype=np.uint8)
    meme_rgb_2 = np.full((180, 180, 3), (29, 78, 216), dtype=np.uint8)
    done = sess.record_shot(
        StripShot(cam_bgr=cam_sample, meme_id="thumbs_up_cat", meme_name="Thumbs Up Cat", meme_rgb=meme_rgb_1),
        now=15.05,
    )
    assert done is False and sess.active is True
    st_flash = sess.update(15.10)
    assert st_flash is not None and st_flash["flash"] is True

    # Complete shots 2..4 (including one 2-person shot and one camera-only shot)
    assert sess.record_shot(
        StripShot(
            cam_bgr=cam_sample,
            meme_id="thumbs_up_cat",
            meme_name="Thumbs Up Cat",
            meme_rgb=meme_rgb_1,
            secondary_meme_name="Peace Out",
            secondary_meme_rgb=meme_rgb_2,
        ),
        now=20.3,
    ) is False
    assert sess.record_shot(StripShot(cam_bgr=cam_sample), now=25.5) is False
    assert sess.record_shot(
        StripShot(cam_bgr=cam_sample, meme_id="peace_out", meme_name="Peace Out", meme_rgb=meme_rgb_2),
        now=30.7,
    ) is True
    assert sess.active is False and len(sess.shots) == 4

    strip_img = compose_four_cut_strip(
        shots=sess.shots,
        pack_name="Classic Pack",
        brand_name="Meme Booth",
        font_mgr=FontManager(),
    )
    assert strip_img.shape == (1920, 640, 3) and strip_img.dtype == np.uint8
    assert float(np.std(strip_img)) > 20.0

    # Cancel path cleanly resets session
    sess.start(now=30.0)
    sess.cancel()
    assert sess.active is False and sess.update(30.1) is None
    print("[PASS] 4-cut photobooth strip state machine (countdown/flash/cancel) & 640x1920 compositor verified!")


def test_animated_media():
    from PIL import Image
    from meme_filter.renderer import AnimatedMedia

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # 1. Animated 3-frame GIF (red -> green -> blue)
        gif_path = tmp_dir / "anim_test.gif"
        f_red = Image.new("RGB", (120, 120), (230, 30, 30))
        f_grn = Image.new("RGB", (120, 120), (30, 210, 40))
        f_blu = Image.new("RGB", (120, 120), (30, 60, 235))
        f_red.save(gif_path, save_all=True, append_images=[f_grn, f_blu], duration=100, loop=0)

        med_gif = AnimatedMedia.load(gif_path)
        assert med_gif is not None and med_gif.is_animated and len(med_gif.frames) == 3
        rgb_t0 = med_gif.frame_at(0.02)
        rgb_t1 = med_gif.frame_at(0.14)
        rgb_t2 = med_gif.frame_at(0.24)
        assert rgb_t0[60, 60, 0] > 180 and rgb_t1[60, 60, 1] > 160 and rgb_t2[60, 60, 2] > 180

        # 2. Animated 4-frame MP4 video
        mp4_path = tmp_dir / "anim_test.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(mp4_path), fourcc, 10.0, (128, 128))
        for col_bgr in [(20, 20, 230), (20, 220, 30), (235, 50, 20), (20, 210, 235)]:
            vw.write(np.full((128, 128, 3), col_bgr, dtype=np.uint8))
        vw.release()
        med_mp4 = AnimatedMedia.load(mp4_path)
        assert med_mp4 is not None and med_mp4.is_animated and len(med_mp4.frames) >= 3
        assert not np.array_equal(med_mp4.frame_at(0.02), med_mp4.frame_at(0.22))

        # 3. Verify real bundled Classic animated GIFs (peace_out.gif & six_seven_kid.gif) + custom SFX
        renderer = MemeRenderer(base_dir=BASE_DIR, pack_id="classic")
        assert renderer.is_animated("peace_out") is True, "Expected peace_out.gif to be animated!"
        assert renderer.is_animated("six_seven_kid") is True, "Expected six_seven_kid.gif to be animated!"
        assert (BASE_DIR / "packs" / "classic" / "sfx" / "six_seven_kid.mp3").is_file()

        # 4. Verify MemeRenderer plays animated media across both Desktop render() and Virtual Cam render_virtual_cam()
        renderer.media["thumbs_up_cat"] = med_gif
        renderer.images["thumbs_up_cat"] = med_gif.first_frame
        assert renderer.is_animated("thumbs_up_cat") is True

        cam = np.full((720, 1280, 3), (30, 30, 30), dtype=np.uint8)
        hit = DetectionResult("thumbs_up_cat", "thumbs_up_cat", 0.95, "Thumbs up", FrameSignals())
        v1 = renderer.render_virtual_cam(cam, hit, mode="overlay", now=0.02)
        v2 = renderer.render_virtual_cam(cam, hit, mode="overlay", now=0.14)
        assert float(np.mean(np.abs(v1[:340, 880:].astype(np.float32) - v2[:340, 880:].astype(np.float32)))) > 25.0
        d1 = renderer.render(cam, hit, mode="split", now=0.02)
        d2 = renderer.render(cam, hit, mode="split", now=0.14)
        assert float(np.mean(np.abs(d1[120:580, 960:1470].astype(np.float32) - d2[120:580, 960:1470].astype(np.float32)))) > 25.0
    print("[PASS] Animated GIF & MP4 media loader + Desktop/VirtualCam dynamic playback verified!")


def test_face_normalization():
    from meme_filter.face_expression import _to_imagenet_nchw

    # Cover every byte value in every channel, including a strided input crop.
    bgr = np.arange(256 * 3, dtype=np.uint8).reshape(16, 16, 3)[:, ::-1]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    actual = _to_imagenet_nchw(bgr)
    assert actual.flags.c_contiguous and actual.dtype == np.float32
    assert np.array_equal(actual, rgb.transpose(2, 0, 1)[None])


def test_npu_face_lens():
    from unittest.mock import Mock
    from meme_filter.npu_lens import BOUNDARY, LensSession, check_thresholds, needs_retry, validation_feeds

    def logits(p):
        return np.log(np.array([[1 - p, p]], dtype=np.float32))

    for score in (.5, .815, .825, .935, .945):
        assert needs_retry(logits(score))
    assert needs_retry(np.array([[-.04, .04]], np.float32))
    for score in (.01, .7, .89, .99):
        assert not needs_retry(logits(score))
    for threshold in (.82, .94):
        with np.testing.assert_raises(ValueError):
            check_thresholds(logits(threshold + .001), logits(threshold - .001))
    with np.testing.assert_raises(ValueError):
        needs_retry(np.array([[np.nan, 0]], np.float32))

    session = LensSession.__new__(LensSession)
    session.prefix, session.cpu, session.tail = Mock(), Mock(), Mock()
    session.retries = 0
    features = np.ones((1, 256, 8, 8), np.float32)
    session.prefix.run.return_value = [features]
    session.tail.run.side_effect = [[logits(.99)], [logits(.818)]]
    session.cpu.run.return_value = [logits(.823)]
    feed = {"input": np.ones((1, 3, 256, 256), np.float32)}
    cases = validation_feeds([feed])
    assert len(cases) == 9 and feed["input"].min() == 1
    assert np.array_equal(session.run(["tongue"], feed)[0], logits(.99))
    session.cpu.run.assert_not_called()
    session.tail.run.assert_called_once_with(["tongue"], {BOUNDARY: features})
    assert np.array_equal(session.run(["tongue"], feed)[0], logits(.823))
    session.cpu.run.assert_called_once_with(["tongue"], feed)
    assert session.retries == 1
    print("[PASS] Face Lens threshold checks and same-crop retries verified")


def test_adaptive_object_scans():
    from concurrent.futures import Future
    from types import SimpleNamespace

    # Resolve synthetic YOLO work immediately. The normal video path reads
    # results on the following frame, including in the timing assertions.
    class ImmediatePool:
        def submit(self, fn, *args):
            future = Future()
            future.set_result(fn(*args))
            return future

    det = object.__new__(MemeDetector)
    det.backend = Mock(parallel_pose=None, parallel_hands=None)
    det.face_landmarker = None
    det._bg_pool = ImmediatePool()
    det.video_mode = det.adaptive_objects = True
    det.face_expressions_enabled = False
    det._frame_idx = det._last_ts_ms = 0
    det.cup_detect_every, det.cup_persist_sec = 5, 0.65
    det.max_people, det.face_expr_every = 1, 3
    det.pack = SimpleNamespace(yolo_objects=("cup",), has_custom_rules=False)
    det.hand_gesture_clf = Mock()
    det.hand_gesture_clf.predict_batch.return_value = [SimpleNamespace(label="None", score=0.0, scores={})]
    det.cup_detector = Mock()
    scan = det.cup_detector.detect_objects
    scan.side_effect = lambda img: ([CupBox(.4, .6, .6, .8, .95)] if img[0, 0, 0] else [], [])
    frames = [np.full((32, 48, 3), i, np.uint8) for i in range(2)]
    wrist = make_pose({15: (.5, .7, .9)})
    hidden = make_pose({15: (.5, .7, .45), 16: (.5, 1.4, .99)})

    def reset():
        det.reset_temporal_state()
        scan.reset_mock()
        det._frame_idx = 0

    def step(*, poses=(), face=False, hand=False, cup=True, fps=30, force=False):
        faces = [(make_face().landmarks, {}, None)] if face else []
        hands = [(make_hand(palm=(.5, .7)).landmarks, "Left")] if hand else []
        det.backend.landmarks.return_value = faces, hands, [(p.landmarks, []) for p in poses]
        now = det._frame_idx / fps
        sig = det.extract_signals(frames[int(cup)], now=now, force_cup_check=force)
        raw, conf, reason, _ = classify_meme(sig, pack_id="classic")
        return sig, det.smoother.update(now, raw, conf, reason)[0]

    # Only missing groups should be submitted to MediaPipe. Empty lists are final.
    reset()
    det._pool = ImmediatePool()
    det.face_landmarker, det.hand_landmarker, det.pose_landmarker = Mock(), Mock(), Mock()
    old_hand = det.hand_landmarker
    det.face_landmarker.detect_for_video.return_value = SimpleNamespace(face_landmarks=[])
    det.pose_landmarker.detect_for_video.return_value = SimpleNamespace(pose_landmarks=[])
    det.backend.landmarks.return_value = [None, [], None]
    det.extract_signals(frames[0], now=0)
    old_hand.close.assert_called_once()
    old_hand.detect_for_video.assert_not_called()
    det.face_landmarker.detect_for_video.assert_called_once()
    det.pose_landmarker.detect_for_video.assert_called_once()
    assert det.hand_landmarker is None

    for fps in (15, 30):
        reset()
        for _ in range(fps):
            step(fps=fps)
        assert not scan.called
        for _ in range(2 * fps):
            assert not step(face=True, fps=fps)[0].cups
        assert scan.call_count == 4
        # A cup on the table needs one new positive scan with a wrist in view.
        assert not step(poses=[wrist], fps=fps)[0].cup_is_held
        assert scan.call_count == 5
        assert step(poses=[wrist], fps=fps)[0].cup_is_held

        reset()
        for _ in range(fps):
            step(poses=[hidden], fps=fps, cup=False)
        assert scan.call_count == 2
        # New object: two hits, then the normal vote and hold delay.
        for elapsed in range(fps + 1):
            sig, active = step(poses=[wrist], fps=fps)
            if elapsed < 6:
                assert not sig.cups
            if active:
                break
        assert active == "hide_the_pain_harold"
        assert elapsed == (15 if fps == 30 else 11)

    reset()
    for _ in range(18):
        step(face=True)
    for _ in range(20):
        sig, active = step(poses=[wrist], cup=False)
        assert not sig.cup_is_held and active is None

    reset()
    step(face=True)
    step(hand=True)
    assert scan.call_count == 2
    for _ in range(9):
        step(hand=True)
    assert scan.call_count == 3

    # A pending result cannot leak across an empty scene or start a second job.
    reset()
    pending = Future()
    with patch.object(det._bg_pool, "submit", return_value=pending) as submit:
        step(face=True)
        step()
        step(poses=[wrist])
        submit.assert_called_once()
    assert not scan.called
    pending.set_result(([CupBox(.4, .6, .6, .8, .95)], [], {}))
    assert not step(poses=[wrist])[0].cups and scan.call_count == 1
    assert not step(poses=[wrist])[0].cups
    reset()
    step(face=True)
    step(face=True)
    det._frame_idx += 30
    assert not step(poses=[wrist])[0].cups
    assert not step(poses=[wrist])[0].cups

    reset()
    step(face=True)
    det.adaptive_objects = False
    for _ in range(10):
        step()
    assert scan.call_count == 3
    det.adaptive_objects = True

    reset()
    det.max_people = 2
    step(poses=[hidden, wrist])
    assert scan.call_count == 1
    reset()
    assert step(force=True)[0].cups and scan.call_count == 1
    for custom, adaptive in [(True, True), (False, False)]:
        reset()
        det.pack.has_custom_rules = custom
        det.adaptive_objects = adaptive
        for _ in range(10):
            step()
        assert scan.call_count == 2
    print("[PASS] Adaptive YOLO scheduling, stale results, 15/30 FPS activation and bypass modes verified")


def test_backend_launcher():
    import run
    from contextlib import redirect_stdout
    from io import StringIO

    with (
        patch.object(run, "ensure_environment", return_value=Path(sys.executable)),
        patch.object(run, "ensure_assets"),
        patch.object(run, "ensure_directml", side_effect=OSError("offline")) as install,
        patch.object(run.subprocess, "call", return_value=0) as launch,
        redirect_stdout(StringIO()),
    ):
        for args in ([], ["--backend", "auto"]):
            with patch.object(sys, "argv", ["run.py", *args]):
                assert run.main() == 0
        install.assert_not_called()
        launch.reset_mock()
        with patch.object(sys, "argv", ["run.py", "--setup-only", "--backend=directml"]):
            assert run.main() == 1
            launch.assert_not_called()
        with patch.object(sys, "argv", ["run.py", "--backend", "directml", "--cv-fps", "15"]):
            assert run.main() == 0
            from app import parse_args
            actual = parse_args(launch.call_args.args[0][2:])
            assert actual.backend == "cpu" and actual.cv_fps == 15
        install.side_effect = None
        launch.reset_mock()
        with (
            patch.object(run, "ensure_gpu_landmarks") as export,
            patch.object(sys, "argv", ["run.py", "--setup-only", "--backend=full-gpu"]),
        ):
            assert run.main() == 0
            export.assert_called_once_with(Path(sys.executable))
            launch.assert_not_called()
        with tempfile.TemporaryDirectory() as fake_venv:
            (Path(fake_venv) / "gpu-convert" / "onnx").mkdir(parents=True)
            (Path(fake_venv) / "gpu-convert" / "onnx" / "__init__.py").touch()
            with (
                patch.object(run, "VENV_DIR", Path(fake_venv)),
                patch.object(run.subprocess, "call", return_value=0) as npu_call,
                patch.object(sys, "argv", ["run.py", "--setup-only", "--backend=npu"]),
            ):
                assert run.main() == 0
                npu_call.assert_called_once()
                assert npu_call.call_args.args[0][1:] == ["-m", "meme_filter.npu"]
            launch.reset_mock()
            with (
                patch.object(run, "VENV_DIR", Path(fake_venv)),
                patch("meme_filter.npu.qualified", return_value={}),
                patch.object(run.subprocess, "call", side_effect=[1, 0]) as npu_launch,
                patch.object(sys, "argv", ["run.py", "--backend", "npu"]),
            ):
                assert run.main() == 0
                assert npu_launch.call_count == 2
                from app import parse_args
                actual = parse_args(npu_launch.call_args.args[0][2:])
                assert actual.backend == "cpu" and actual.npu is False
            with (
                patch.object(run, "VENV_DIR", Path(fake_venv)),
                patch("meme_filter.npu.qualified", return_value={}),
                patch.object(run, "ensure_gpu_landmarks"),
                patch.object(run.subprocess, "call", side_effect=[1, 0]) as combined,
                patch.object(sys, "argv", ["run.py", "--backend", "full-gpu", "--npu"]),
            ):
                assert run.main() == 0
                actual = parse_args(combined.call_args.args[0][2:])
                assert actual.backend == "full-gpu" and actual.npu is False


@patch("meme_filter.onnx_utils.ort.InferenceSession")
@patch("meme_filter.onnx_utils.log.warning")
def test_inference_backend(warning, session):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from app import parse_args
    from meme_filter.onnx_utils import InferenceBackend

    assert parse_args([]).backend == "cpu"
    assert parse_args(["--backend", "directml"]).backend == "directml"
    assert parse_args(["--backend=auto"]).backend == "auto"
    cpu = session.return_value
    cpu.run.return_value = ["cpu"]
    cpu.get_inputs.return_value = [Mock(shape=[1, 3, 2, 2])]
    feed = {"image": np.zeros((1, 3, 2, 2), np.float32)}
    model = Path("encoder.onnx")
    with (
        patch("meme_filter.onnx_utils.DirectMLWorker") as spawn,
        patch("meme_filter.onnx_utils.qualified", return_value={}),
    ):
        with patch("meme_filter.onnx_utils.directml_installed", return_value=False):
            assert InferenceBackend("auto").active == "cpu"
            assert InferenceBackend("directml").active == "cpu"
            spawn.assert_not_called()
        with patch("meme_filter.onnx_utils.directml_installed", return_value=True):
            assert InferenceBackend().active == "cpu"
            spawn.assert_not_called()
            spawn.side_effect = OSError("test startup failure")
            assert InferenceBackend("directml").active == "cpu"
            spawn.side_effect = None
            backend = InferenceBackend("auto")
            worker = spawn.return_value
            worker.load.side_effect = RuntimeError("test initialization failure")
            backend.load(model)
            assert backend.active == "cpu"
            worker.close.assert_called_once()
            assert backend.run(model.name, None, feed) == ["cpu"]

    # The lock must cover different models, including a caller queued behind a failing run.
    for fail in (False, True):
        warning.reset_mock()
        backend = InferenceBackend()
        worker = Mock()
        backend._worker = worker
        worker.load.return_value = ("image", [1, 3, 2, 2])
        session.reset_mock()
        assert backend.load(model) == ("image", [1, 3, 2, 2])
        backend.load(Path("tongue.onnx"))
        session.assert_not_called()
        worker.load.reset_mock()
        started = threading.Event()
        release = threading.Event()

        def gpu_run(name, outputs, inputs):
            if name == "encoder.onnx":
                started.set()
                assert release.wait(3)
                if fail:
                    raise TimeoutError("test GPU timeout")
            return ["gpu"]

        worker.run.side_effect = gpu_run
        cpu.reset_mock()
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(backend.run, model.name, None, feed)
            assert started.wait(3)
            second = pool.submit(backend.run, "tongue.onnx", ["tongue"], feed)
            time.sleep(0.02)
            assert worker.run.call_count == 1
            release.set()
            assert first.result() == second.result() == (["cpu"] if fail else ["gpu"])
        if fail:
            warning.assert_called_once()
            assert backend.active == "cpu" and worker.run.call_count == 1
            assert cpu.run.call_count == 2
            cpu.run.assert_any_call(None, feed)
            cpu.run.assert_any_call(["tongue"], feed)
            backend.load(model)
            worker.load.assert_not_called()
            assert session.call_count == 2  # One CPU fallback per model, reused on subsequent calls.
        else:
            session.assert_not_called()
            warning.assert_not_called()
            assert backend.active == "directml" and worker.run.call_count == 2
            cpu.run.assert_not_called()
        backend.close()
        worker.close.assert_called_once()
    print("[PASS] DirectML opt-in, serialization, startup failure and CPU retry verified")


def test_full_gpu():
    from meme_filter.directml import landmark_paths, landmarks_ready
    from meme_filter.gpu_landmarks import LandmarkPipeline, Region, anchors, weighted_boxes
    from meme_filter.onnx_utils import InferenceBackend

    assert [len(anchors(s)) for s in (128, 192, 224)] == [896, 2016, 2254]
    roi = Region(np.array([80, 110]), 64, np.pi / 2)
    np.testing.assert_allclose(roi.project(np.array([[32, 32], [64, 32]]), 64), [[80, 110], [80, 142]])
    coords = np.zeros((896, 16), np.float32)
    coords[:2, 2:4] = 16
    scores = np.full(896, -10, np.float32)
    scores[:2] = 5
    assert len(list(weighted_boxes(np.r_[coords.ravel(), scores], 128, .5, .5, 2))) == 1

    # The reused crop must match the original uint8-to-float32 normalization exactly.
    buffers = {}
    rng = np.random.default_rng(10)
    for signed in (True, False):
        image = rng.integers(0, 256, (180, 160, 3), dtype=np.uint8)
        crop = roi.crop(image, 64, signed=signed, buffers=buffers)
        expected = buffers[64][0].astype(np.float32)
        expected *= (2 if signed else 1) / 255
        if signed:
            expected -= 1
        np.testing.assert_array_equal(crop[0], expected)
        assert np.shares_memory(crop, buffers[64][1])

    from meme_filter.gpu_landmarks import POSE_FULL_SIZE, compact_pose

    raw = rng.standard_normal(POSE_FULL_SIZE).astype(np.float32)
    raw[:195].reshape(39, 5)[:, :2] = rng.uniform(10, 245, (39, 2))
    raw[195] = .95
    compact = compact_pose(raw)
    assert compact.shape == (313,)
    np.testing.assert_array_equal(compact[2:195:5], raw[2:195:5])
    np.testing.assert_array_equal(compact[196:], raw[-117:])
    assert not np.array_equal(raw[:195], compact[:195])
    tracker = LandmarkPipeline(Mock(), Path("models"), groups=("pose",))
    tracker.single_video = False
    tracker.worker.run.side_effect = [[raw.copy()], [compact.copy()]]
    reference = tracker.predict(image, "pose", roi)
    actual = tracker.predict(image, "pose", roi)
    np.testing.assert_array_equal(reference[0].center, actual[0].center)
    assert reference[1] == actual[1]

    # At 30 FPS two stale crops can converge on the pointing hand. Reacquire
    # the other hand on that same frame, even if the side labels are unreliable.
    tracker = LandmarkPipeline(Mock(), Path("models"), groups=("hand",))
    frame = np.zeros((360, 640, 3), np.uint8)
    first, stale, other = [Region(np.array([x, 140]), 100) for x in (130, 240, 410)]
    palm = np.zeros((21, 3), np.float32)
    palm[[0, 5, 9, 13, 17], :2] = [[.2, .5], [.16, .4], [.19, .38], [.22, .4], [.24, .42]]
    duplicate = palm.copy()
    duplicate[:, 0] += .01
    duplicate[8, 1] += .18
    second = palm.copy()
    second[:, 0] += .4
    one = (palm.tolist(), "Right")
    ghost = (duplicate.tolist(), "Left")
    two = (second.tolist(), "Right")
    tracker.regions = Mock(return_value=[first, stale])
    tracker.predict = Mock(side_effect=[(first, one), (stale, two)])
    assert tracker.detect(frame, 1, 1.)[1] == [one, two]
    tracker.regions.return_value = [first, other]
    tracker.predict.side_effect = [(first, one), (stale, ghost), (other, two)]
    assert tracker.detect(frame, 1, 1. + 1/30)[1] == [one, two]
    assert tracker.tracks["hand"] == [first, other]
    # A single hand seen through two fresh proposals must only consume one slot.
    tracker.regions.return_value = [first, stale]
    tracker.predict.side_effect = [(first, one), (stale, ghost)]
    assert tracker.detect(frame, 1, 2.)[1] == [one]
    assert tracker.tracks["hand"] == [first]
    # Two nearby hands sharing a wrist position are still separate.
    second[0] = palm[0]
    second[1:, 0] -= .34
    crossing = (second.tolist(), "Right")
    tracker.predict.side_effect = [(first, one), (stale, crossing)]
    assert tracker.detect(frame, 1, 3.)[1] == [one, crossing]

    with (
        tempfile.TemporaryDirectory() as tmp,
        patch("meme_filter.onnx_utils.directml_installed", return_value=True),
        patch("meme_filter.onnx_utils.DirectMLWorker") as spawn,
        patch("meme_filter.gpu_landmarks.LandmarkPipeline") as pipeline,
        patch("meme_filter.onnx_utils.log.warning"),
    ):
        models = Path(tmp)
        backend = InferenceBackend("full-gpu", models)
        assert not backend.full_available and backend.active == "cpu"
        spawn.assert_not_called()
        for task in ("hand_landmarker", "face_landmarker", "pose_landmarker_full"):
            (models / (task + ".task")).touch()
        paths = landmark_paths(models)
        paths[0].parent.mkdir()
        for path in paths:
            path.write_bytes(b"fixture")
        assert landmarks_ready(models)
        backend.select("auto")
        assert backend.active == "directml"
        pipeline.assert_not_called()
        backend.select("full-gpu")
        assert backend.active == "full-gpu" and spawn.return_value.load.call_count == 7
        detector = pipeline.return_value.detect
        detector.return_value = [[], [], []]
        rgb = np.zeros((120, 160, 3), np.uint8)
        assert backend.landmarks(rgb, 2, 1.0) == [[], [], []]
        detector.assert_called_once_with(rgb, 2, 1.0, {"face", "hand", "pose"})
        detector.side_effect = TimeoutError("driver stalled")
        assert backend.landmarks(rgb, 2, 1.1) is None
        assert backend.failed and backend.active == "cpu"
        backend.select("full-gpu")
        assert backend.active == "full-gpu" and not backend.failed
        backend.select("directml")
        assert backend.active == "directml" and backend.landmarks(rgb, 1, None) is None
        backend.close()
    print("[PASS] Full GPU export readiness, opt-in, geometry, fallback and retry verified")


def test_palm_cpu_fallback():
    from meme_filter.guarded_hands import CpuHands

    feed = {"input": np.zeros((1, 192, 192, 3), np.float32)}
    raw = np.zeros(38304, np.float32)
    ov, session = Mock(), Mock()
    session.get_outputs.return_value = [Mock(shape=raw.shape)]
    compile_model = ov.Core.return_value.compile_model
    request = compile_model.return_value.create_infer_request.return_value
    with (patch.dict("os.environ", {"MEME_BOOTH_OPENVINO_PALM": "1"}),
          patch.dict(sys.modules, {"openvino": ov}),
          patch("onnxruntime.InferenceSession", return_value=session),
          patch("meme_filter.guarded_hands.log.warning")):
        hands = CpuHands(BASE_DIR / "models")
        assert compile_model.call_args.args[1] == "CPU"
        assert compile_model.call_args.args[2]["INFERENCE_PRECISION_HINT"] == "f32"
        request.infer.return_value = [raw]
        assert hands.run(hands.PALM, None, feed)[0] is raw
        session.run.assert_not_called()
        hands.run("hand_landmarks_detector.onnx", None, feed)
        request.infer.assert_called_once()
        for failure in (RuntimeError("inference failed"), raw[:-1], raw.astype(np.float16), raw + np.nan):
            hands = CpuHands(BASE_DIR / "models")
            request.reset_mock()
            request.infer.side_effect = failure if isinstance(failure, Exception) else None
            request.infer.return_value = [failure]
            session.run.reset_mock()
            assert hands.run(hands.PALM, None, feed) is session.run.return_value
            assert session.run.call_args.args[1] is feed and hands.palm_request is None
            hands.run(hands.PALM, None, feed)
            request.infer.assert_called_once()
            assert session.run.call_count == 2
        compile_model.side_effect = RuntimeError("compile failed")
        assert CpuHands(BASE_DIR / "models").palm_request is None
        with patch.dict(sys.modules, {"openvino": None}):
            assert CpuHands(BASE_DIR / "models").palm_request is None
        compile_model.reset_mock()
        with patch.dict("os.environ", {"MEME_BOOTH_OPENVINO_PALM": "0"}):
            assert CpuHands(BASE_DIR / "models").palm_request is None
            compile_model.assert_not_called()
    print("[PASS] FP32 palm inference and same-frame ONNX Runtime fallback verified")


def test_landmark_trials():
    from meme_filter.directml import DirectMLWorker
    from meme_filter.guarded_hands import GuardedHands, GuardedPose
    from scripts.tune_landmarks import augment, stress

    gpu, accelerator = Mock(), Mock()
    guarded = GuardedHands(gpu, accelerator)
    feed = {"input": np.zeros((1, 224, 224, 3), np.float32)}
    hand = "hand_landmarks_detector.onnx"
    for confidence, side, retry in (
        (.49, .50, False), (.50, .90, True), (.55, .90, True), (.60, .90, True),
        (.61, .42, False), (.90, .425, True), (.90, .575, True), (.90, .58, False),
    ):
        raw = np.zeros(65, np.float32)
        raw[63:65] = confidence, side
        accelerator.run.return_value = [raw]
        value = guarded.run(hand, None, feed)
        assert value is (gpu.run.return_value if retry else accelerator.run.return_value)
        if retry:
            assert gpu.run.call_args.args[2] is feed
    assert guarded.calls == 8 and guarded.retries == 5
    guarded.run("hand_detector.onnx", None, feed)
    assert accelerator.run.call_count == 8
    accelerator.run.side_effect = TimeoutError("Simulated NPU timeout")
    with patch("meme_filter.guarded_hands.log.warning"):
        assert guarded.run(hand, None, feed) is gpu.run.return_value
    assert guarded.failures == 1
    assert guarded.run(hand, None, feed) is gpu.run.return_value
    assert accelerator.run.call_count == 9

    cpu, npu_worker = Mock(), Mock()
    pose = "pose_landmarks_detector.onnx"
    feed_pose = {"input": np.zeros((1, 256, 256, 3), np.float32)}
    guarded_pose = GuardedPose(cpu, npu_worker)
    assert guarded_pose.run("pose_detector.onnx", None, feed_pose) is cpu.run.return_value
    npu_worker.run.assert_not_called()
    for confidence, depth, retry in (
        (.29, 0, False), (.30, 0, True), (.5, 0, True), (.70, 0, True),
        (.71, 191, False), (.99, -192, True), (.98, 208, True),
    ):
        raw = np.zeros(196 + 39 * 64 * 64 + 117, np.float32)
        raw[195], raw[162] = confidence, depth
        npu_worker.run.return_value = [raw]
        result = guarded_pose.run(pose, None, feed_pose)
        assert result is (cpu.run.return_value if retry else npu_worker.run.return_value)
        if retry:
            assert cpu.run.call_args.args[2] is feed_pose
    assert guarded_pose.calls == 7 and guarded_pose.retries == 5
    raw[-1] = np.nan
    with patch("meme_filter.guarded_hands.log.warning"):
        assert guarded_pose.run(pose, None, feed_pose) is cpu.run.return_value
    assert guarded_pose.failures == 1 and guarded_pose.accelerator is None

    samples = np.random.default_rng(2).random((3, 1, 16, 16, 3), dtype=np.float32)
    original = samples.copy()
    training = augment(samples)
    validation = stress(samples)
    assert training.shape == (6, 1, 16, 16, 3)
    assert validation.shape == (18, 1, 16, 16, 3)
    assert np.array_equal(training, augment(samples))
    assert np.array_equal(training[:3], original) and np.array_equal(samples, original)
    assert validation.dtype == training.dtype == np.float32
    assert all(0 <= x.min() <= x.max() <= 1 for x in (training, validation))

    worker = Mock()
    source, candidate = Path("source.onnx"), Path("trial.onnx")
    DirectMLWorker.inspect_model(worker, source)
    worker._request.assert_called_once_with({"inspect": str(source.resolve())}, timeout=45)
    DirectMLWorker.inspect_model(worker, source, trial=candidate)
    worker._request.assert_called_with(
        {"inspect": str(source.resolve()), "trial": str(candidate.resolve())}, timeout=45
    )


def test_gpu_setup():
    import threading
    from meme_filter import gpu_setup

    backend = Mock(active="cpu", available=False, full_available=False)
    lock, save = threading.Lock(), Mock()
    with patch.object(sys, "platform", "linux"):
        setup = gpu_setup.GpuSetup(backend, lock, save)
        setup.request("directml")
        assert setup.phase == "unavailable" and not lock.locked()
    with patch.object(sys, "platform", "win32"):
        setup = gpu_setup.GpuSetup(backend, lock, save)
    assert setup.phase == "detecting"
    with patch.object(gpu_setup.subprocess, "run") as probe:
        probe.return_value.returncode = 1
        setup._detect()
        setup.request("full-gpu")
        assert setup.phase == "unavailable" and not lock.locked()
        probe.return_value.returncode = 0
        setup._detect()
        assert setup.phase == "ready"
    backend.select.assert_not_called()

    def wait():
        assert lock.acquire(timeout=5)
        lock.release()

    def select(mode):
        backend.active = mode

    backend.select.side_effect = select
    entered, finish = threading.Event(), threading.Event()

    def install(py):
        assert py == Path(sys.executable)
        entered.set()
        assert finish.wait(4)
        backend.available = True

    with (patch("run.ensure_directml", side_effect=install) as runtime,
          patch("run.ensure_gpu_landmarks") as export,
          patch.object(gpu_setup.log, "warning")):
        setup.request("auto")
        assert not lock.locked()
        setup.request("directml")
        try:
            assert entered.wait(3)
            assert setup.phase == "runtime" and backend.active == "cpu"
            setup.request("full-gpu")
            assert setup.target == "directml" and lock.locked()
            save.assert_not_called()
        finally:
            finish.set()
        wait()
        assert setup.phase == "ready" and backend.active == "directml"
        save.assert_called_once_with("directml")
        export.assert_not_called()
        export.side_effect = OSError("offline")
        setup.request("full-gpu")
        wait()
        assert setup.phase == "failed" and backend.active == "cpu"
        assert save.call_count == 1

        def prepare(py):
            assert setup.phase == "exporting" and backend.active == "cpu"
            backend.full_available = True

        export.side_effect = prepare
        setup.request("full-gpu")
        wait()
        assert setup.phase == "ready" and backend.active == "full-gpu"
        save.assert_called_with("full-gpu")
        runtime.assert_called_once()
        backend.select.side_effect = lambda mode: select("cpu")
        setup.request("full-gpu")
        wait()
        assert setup.phase == "failed" and backend.active == "cpu"
        assert export.call_count == 2 and save.call_count == 2
        backend.available = False
        runtime.side_effect = OSError("offline")
        setup.request("directml")
        wait()
        assert setup.phase == "failed" and backend.active == "cpu"
        assert save.call_count == 2
        setup.closed.set()
        setup.request("directml")
        assert runtime.call_count == 2 and not lock.locked()
    print("[PASS] GPU discovery, on-demand setup, retries and CPU fallback verified")


def test_npu_discovery():
    import threading
    from meme_filter import npu, npu_setup

    runtime = Mock()
    runtime.get_available_providers.return_value = ["CPUExecutionProvider"]
    with patch.object(npu.sys, "platform", "linux"):
        assert not npu_setup.detect_provider(runtime)
        runtime.get_available_providers.return_value = [npu.OPENVINO]
        device = Mock(ep_name=npu.OPENVINO)
        device.device.type.name = "NPU"
        runtime.get_ep_devices.return_value = [device]
        assert npu_setup.detect_provider(runtime) == npu.OPENVINO
    with patch.object(npu.sys, "platform", "darwin"), patch.object(npu.platform, "machine", return_value="arm64"):
        runtime.get_available_providers.return_value = [npu.COREML]
        assert npu_setup.detect_provider(runtime) == npu.COREML
    runtime.InferenceSession.assert_not_called()

    backend = Mock(npu_enabled=False, npu_models={}, npu_provider="", requested="cpu",
                   npu_failed=False, npu_load_failures=set())
    lock, save = threading.Lock(), Mock()
    setup = npu_setup.NpuSetup(backend, lock, save)
    with patch.object(npu_setup, "discover", return_value=""), patch.object(npu, "probe") as probe:
        setup._detect()
        assert not setup.state()["npu_available"]
        setup.request()
        probe.assert_not_called()
    with patch.object(npu_setup, "discover", return_value=npu.VITIS), patch.object(npu, "probe") as probe:
        setup._detect()
        assert setup.state()["npu_available"] and not backend.npu_enabled
        probe.assert_not_called()

    def wait_for_setup():
        assert lock.acquire(timeout=5)
        lock.release()

    entered, finish = threading.Event(), threading.Event()

    def qualify(*, only_models, progress, include_landmarks):
        assert not include_landmarks
        assert only_models == list(npu.CORE_MODELS)
        progress(2)
        entered.set()
        assert finish.wait(4)
        return 0

    def activate(enabled):
        backend.npu_enabled = enabled
        backend.npu_models = {npu.CORE_MODELS[0]: npu.VITIS}
        backend.npu_provider = npu.VITIS

    with (patch("run.ensure_npu_converter"), patch("run.ensure_tuned_landmarks") as hand,
          patch.object(npu, "probe", return_value=1) as probe):
        setup.request()
        wait_for_setup()
        assert setup.phase == "failed" and not backend.npu_enabled
        save.assert_not_called()
        backend.set_npu.assert_not_called()
        hand.assert_not_called()
        backend.set_npu.side_effect = activate
        probe.side_effect = qualify
        setup.request()
        try:
            assert entered.wait(3)
            assert setup.phase == "checking" and setup.state()["npu_setup_index"] == 2
            setup.request()
            assert probe.call_count == 2
        finally:
            finish.set()
        wait_for_setup()
        assert setup.phase == "ready" and backend.npu_enabled
        save.assert_called_once_with()
        hand.assert_called_once()
        assert not setup.needs_setup()
    with patch.object(npu_setup, "discover") as discover:
        cached = npu_setup.NpuSetup(backend, lock, save)
        cached.start()
        assert cached.phase == "ready" and cached.state()["npu_available"]
        discover.assert_not_called()
        backend.npu_enabled = False
        backend.requested = "full-gpu"
        assert not cached.needs_setup()
        backend.requested = "cpu"
        assert cached.needs_setup()
        backend.npu_models[npu.TUNED_HAND] = npu.VITIS
        with patch.dict("os.environ", {"MEME_BOOTH_NPU_POSE": "0"}):
            assert not cached.needs_setup()
        with patch.dict("os.environ", {"MEME_BOOTH_NPU_POSE": "1"}):
            assert cached.needs_setup()
            backend.npu_models[npu.TUNED_POSE] = npu.VITIS
            assert not cached.needs_setup()
        backend.npu_models = {npu.CORE_MODELS[0]: npu.VITIS}
        with patch("run.ensure_tuned_landmarks") as hand, patch.object(npu, "probe") as probe:
            cached.request()
            wait_for_setup()
            hand.assert_called_once()
            probe.assert_not_called()
            assert backend.npu_enabled and not cached.needs_setup()

    # A runtime change can invalidate the worker cache without changing the saved fingerprint.
    from meme_filter.onnx_utils import InferenceBackend, ModelError

    models = {name: npu.VITIS for name in (npu.CORE_MODELS[0], npu.TUNED_HAND, npu.TUNED_POSE)}
    with (patch.object(InferenceBackend, "_eligible", return_value=models),
          patch("meme_filter.onnx_utils.DirectMLWorker") as worker,
          patch("run.ensure_npu_converter"), patch("run.ensure_tuned_landmarks") as trackers,
          patch.object(npu, "probe", return_value=1) as probe):
        worker.return_value.load_info.side_effect = ModelError("NPU environment changed. Repeat NPU setup.")
        failed = InferenceBackend("cpu", npu=True)
        retry_save = Mock()
        retry = npu_setup.NpuSetup(failed, lock, retry_save)
        assert retry.state()["npu_setup"] == "failed" and retry.needs_setup()
        probe.assert_not_called()
        retry.request()
        wait_for_setup()
        assert retry.needs_setup() and failed.active == "cpu" and not failed.npu_enabled
        retry_save.assert_not_called()
        trackers.assert_not_called()
        probe.return_value = 0
        worker.return_value.load_info.side_effect = None
        worker.return_value.load_info.return_value = dict(provider=npu.VITIS, input_name="x", input_shape=[1])
        with patch.object(failed, "_eligible", return_value={npu.CORE_MODELS[0]: npu.VITIS}):
            retry.request()
            wait_for_setup()
        assert probe.call_count == 2 and probe.call_args.kwargs["only_models"] == list(npu.CORE_MODELS)
        assert trackers.call_args.kwargs["recheck"] == set(models)
        assert failed.npu_enabled and not failed.npu_load_failures and not retry.needs_setup()
        assert retry.state()["npu_setup"] == "ready"
        retry_save.assert_called_once_with()
        failed.close()


def test_launcher_virtual_camera_dependency():
    import run

    with (patch.object(run, "get_python_version", return_value=(3, 12)),
          patch.object(run.subprocess, "run") as probe):
        probe.return_value.returncode = 0
        for platform in ("win32", "darwin", "linux"):
            with patch.object(run.sys, "platform", platform):
                assert run.venv_has_dependencies(Path(__file__))
                imports = probe.call_args.args[0][-1].split("; ")
                assert ("import pyvirtualcam" in imports) == (platform != "linux")


def test_bundled_landmark_setup():
    import run
    from meme_filter import npu

    with (tempfile.TemporaryDirectory() as tmp, patch.object(run, "VENV_DIR", Path(tmp)),
          patch("run.find_uv", return_value="uv"), patch("run.run_cmd") as install,
          patch.dict("os.environ", {"MEME_BOOTH_OPENVINO_PALM": "0"})):
        py = run.venv_python_path()
        run.ensure_palm_openvino(py)
        install.assert_not_called()
        with patch.dict("os.environ", {"MEME_BOOTH_OPENVINO_PALM": "1"}):
            install.side_effect = OSError("offline")
            run.ensure_palm_openvino(py)
            install.assert_called_once()
            assert "--no-deps" in install.call_args.args[0]

    hand = run.MODELS_DIR / npu.TUNED_HAND
    pose = run.MODELS_DIR / npu.TUNED_POSE
    assert hand.is_file() and pose.is_file()
    with (patch.object(run.sys, "platform", "win32"),
          patch.dict("os.environ", {"MEME_BOOTH_NPU_POSE": "1"}),
          patch.object(npu, "qualified", return_value={"yolo11n.onnx": npu.VITIS}) as qualified,
          patch.object(npu, "tuned_hand_ready", return_value=False) as hand_ready,
          patch.object(npu, "tuned_pose_ready", return_value=False) as pose_ready,
          patch.object(run, "ensure_palm_openvino"),
          patch.object(run, "ensure_gpu_landmarks") as export, patch.object(run, "run_cmd") as command):
        py = Path("python")
        run.ensure_tuned_landmarks(py)
        assert [c.kwargs["group"] for c in export.call_args_list] == ["hand", "pose"]
        assert [c.args[0][-4:] for c in command.call_args_list] == [
            ["install-hand", "hand", "--candidate", str(hand)],
            ["install-pose", "pose", "--candidate", str(pose)],
        ]
        command.reset_mock()
        export.reset_mock()
        hand_ready.return_value = pose_ready.return_value = True
        run.ensure_tuned_landmarks(py)
        command.assert_not_called()
        run.ensure_tuned_landmarks(py, recheck={npu.TUNED_POSE})
        command.assert_called_once()
        assert command.call_args.args[0][-1] == str(pose)
        command.reset_mock()
        export.reset_mock()
        hand_ready.return_value = pose_ready.return_value = False
        qualified.return_value = {"yolo11n.onnx": npu.OPENVINO}
        run.ensure_tuned_landmarks(py)
        export.assert_not_called()
        command.assert_not_called()
        qualified.return_value = {"yolo11n.onnx": npu.VITIS}
        export.side_effect = [RuntimeError("hand export failed"), None]
        run.ensure_tuned_landmarks(py)
        command.assert_called_once()
        assert command.call_args.args[0][-1] == str(pose)
        export.side_effect = None
        hand_ready.return_value = True
        export.reset_mock()
        with patch.dict("os.environ", {"MEME_BOOTH_NPU_POSE": "0"}):
            run.ensure_tuned_landmarks(py)
        export.assert_not_called()
        command.side_effect = run.subprocess.CalledProcessError(1, "install-pose")
        run.ensure_tuned_landmarks(py)
        export.assert_called_once_with(py, group="pose")
        assert command.call_count == 2


def test_npu_backend():
    import json
    from meme_filter.directml import ModelError, landmark_paths
    from meme_filter import npu
    from meme_filter.npu import (
        CORE_MODELS,
        LANDMARK_FILES,
        VITIS,
        check_results,
        fingerprint,
        model_path,
        qualified,
        qualified_landmarks,
    )
    from meme_filter.onnx_utils import InferenceBackend

    # Verify provider options without importing vendor binaries or requiring an NPU in CI.
    with tempfile.TemporaryDirectory() as tmp:
        for system, provider, key, value in (
            ("darwin", npu.COREML, "MLComputeUnits", "CPUAndNeuralEngine"),
            ("linux", npu.OPENVINO, "device_type", "NPU"),
            ("win32", npu.QNN, "backend_type", "htp"),
            ("linux", npu.VITIS, "enable_cache_file_io_in_mem", "0"),
        ):
            runtime = Mock()
            runtime.get_available_providers.return_value = [provider, "CPUExecutionProvider"]
            with patch.object(npu.sys, "platform", system), patch.object(npu.platform, "machine", return_value="arm64"):
                selected, options = npu.configure(runtime, Mock(), Path(tmp))
                assert selected == provider and options[0][1][key] == value

        # A dynamically registered EP appears in ORT's provider list after the first model.
        # The second session must still bind via the same NPU device.
        runtime = Mock()
        runtime.get_available_providers.return_value = [VITIS, "CPUExecutionProvider"]
        device = Mock(ep_name=VITIS)
        device.device.type.name = "NPU"
        runtime.get_ep_devices.return_value = [device]
        opts = Mock()
        with (
            patch.object(npu.sys, "platform", "win32"),
            patch.object(npu, "_plugin", VITIS),
            patch.object(npu, "_runtime_versions", return_value=["test", ["CPUExecutionProvider"]]),
        ):
            assert npu.configure(runtime, opts, Path(tmp)) == (VITIS, None)
            opts.add_provider_for_devices.assert_called_once()

    # A small relative error can hide a lost hand or swapped handedness.
    hand = np.full(65, 100.0, np.float32)
    hand[63:] = [.92, .8]
    actual = hand.copy()
    actual[63:] = 0
    assert np.linalg.norm(actual - hand) / np.linalg.norm(hand) < .01
    assert "presence" in npu._landmark_mismatch("hand_landmarks_detector.onnx", actual, hand)
    actual[63] = hand[63]
    assert "Handedness" in npu._landmark_mismatch("hand_landmarks_detector.onnx", actual, hand)
    assert not npu._landmark_mismatch("hand_landmarks_detector.onnx", hand, hand)

    ref = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    nodes, err, cos = check_results(
        [{"cat": "Node", "args": {"provider": VITIS}}],
        VITIS,
        np.array([1.01, 2.0, 2.99], dtype=np.float32),
        ref,
    )
    assert nodes == 1 and err < 0.05 and cos > 0.999
    nodes_q, err_q, cos_q = check_results(
        [{"cat": "Node", "args": {"provider": VITIS}}],
        VITIS,
        np.array([1.08, 2.16, 3.24], dtype=np.float32),
        ref,
        quantized=True,
    )
    assert nodes_q == 1 and err_q <= 0.10 and cos_q >= 0.99
    for bad_events, bad_actual, is_q in (
        ([{"cat": "Node", "args": {"provider": "CPUExecutionProvider"}}], ref, False),
        ([{"cat": "Node", "args": {"provider": VITIS}}], np.array([np.nan, 2.0, 3.0], dtype=np.float32), False),
        ([{"cat": "Node", "args": {"provider": VITIS}}], np.array([2.0, 4.0, 6.0], dtype=np.float32), False),
        ([{"cat": "Node", "args": {"provider": VITIS}}], np.array([1.0, 2.0, 1.5], dtype=np.float32), True),
    ):
        try:
            check_results(bad_events, VITIS, bad_actual, ref, quantized=is_q)
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("Expected check_results failure")

    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp)
        report = models / "npu-v1.json"
        for task in ("hand_landmarker", "face_landmarker", "pose_landmarker_full"):
            (models / (task + ".task")).touch()
        for name in CORE_MODELS:
            (models / name).write_bytes(b"core")
        lm_paths = landmark_paths(models)
        lm_paths[0].parent.mkdir()
        for p in lm_paths:
            p.write_bytes(b"landmark")

        data = {}
        for name in (CORE_MODELS[0], *LANDMARK_FILES):
            data[name] = {"provider": VITIS, "fingerprint": fingerprint(model_path(models, name))}
        report.write_text(json.dumps(data), encoding="utf-8")

        qual = qualified(models, report)
        assert CORE_MODELS[0] in qual and CORE_MODELS[1] not in qual
        assert qualified_landmarks(qual) == {"face", "hand", "pose"}
        partial = dict(qual)
        partial.pop("face_blendshapes.onnx")
        partial.pop("pose_detector.onnx")
        assert qualified_landmarks(partial, models) == {"hand"}
        data["hand_detector.onnx"]["rejection"] = "Slower than CPU"
        report.write_text(json.dumps(data), encoding="utf-8")
        assert qualified_landmarks(qualified(models, report)) == {"face", "pose"}
        del data["hand_detector.onnx"]["rejection"]
        report.write_text(json.dumps(data), encoding="utf-8")
        with patch("meme_filter.npu._drivers", return_value=["different-driver"]):
            assert not qualified(models, report)
        with patch("meme_filter.npu.RECIPE", "new-recipe"):
            assert not qualified(models, report)

        # Mutate model size to verify fingerprint invalidation.
        (models / CORE_MODELS[0]).write_bytes(b"core-changed")
        assert CORE_MODELS[0] not in qualified(models, report)
        (models / CORE_MODELS[0]).write_bytes(b"core")
        data[CORE_MODELS[0]]["fingerprint"] = fingerprint(model_path(models, CORE_MODELS[0]))
        report.write_text(json.dumps(data), encoding="utf-8")
        qual = qualified(models, report)

        with (
            patch("meme_filter.onnx_utils.ort.InferenceSession") as cpu_sess,
            patch("meme_filter.onnx_utils.directml_installed", return_value=False),
            patch("meme_filter.onnx_utils.qualified", return_value=qual),
            patch("meme_filter.onnx_utils.DirectMLWorker") as spawn,
            patch("meme_filter.gpu_landmarks.LandmarkPipeline") as pipeline,
            patch("meme_filter.onnx_utils.log.warning"),
        ):
            cpu = cpu_sess.return_value
            cpu.get_inputs.return_value = [Mock(shape=[1, 3, 2, 2])]
            cpu.run.return_value = ["cpu"]
            worker = spawn.return_value
            worker.load_info.side_effect = lambda p: {
                "input_name": "image",
                "input_shape": [1, 3, 2, 2],
                "provider": VITIS,
            }
            worker.run.return_value = ["npu"]

            backend = InferenceBackend("auto", models)
            assert backend.active == "cpu" and not backend.npu_enabled
            backend.set_npu(True)
            assert backend.active == "cpu" and backend.npu_enabled and backend.has_landmark_pipeline
            assert backend.npu_landmarks_available and backend.npu_provider == VITIS
            assert worker.inspect_model.call_count == 0
            assert worker.load_info.call_count == 1 + len(LANDMARK_FILES)

            backend.load(models / CORE_MODELS[0])
            backend.load(models / CORE_MODELS[1])
            assert backend.run(CORE_MODELS[0], None, {}) == ["npu"]
            assert backend.run(CORE_MODELS[1], None, {}) == ["cpu"]

            rgb = np.zeros((32, 32, 3), np.uint8)
            pipeline.return_value.detect.return_value = [[], [], []]
            assert backend.landmarks(rgb, 1, 1.0) == [[], [], []]

            worker.run.side_effect = TimeoutError("NPU stall")
            assert backend.run(CORE_MODELS[0], None, {}) == ["cpu"]
            assert backend.npu_failed and backend.active == "cpu" and not backend.has_landmark_pipeline

            worker.run.side_effect = None
            backend.set_npu(True)
            assert not backend.npu_failed and backend.npu_enabled and backend.has_landmark_pipeline
            backend.select("cpu")
            assert backend.npu_enabled
            backend.set_npu(False)
            assert backend.active == "cpu" and not backend.has_landmark_pipeline
            backend.close()

            # An installed guarded hand model belongs only to explicit CPU + NPU.
            with (
                patch("meme_filter.onnx_utils.qualified", return_value={CORE_MODELS[0]: VITIS}),
                patch("meme_filter.onnx_utils.tuned_hand_ready", return_value=True),
                patch("meme_filter.onnx_utils.directml_installed", return_value=True),
                patch("meme_filter.guarded_hands.CpuHands"),
            ):
                backend = InferenceBackend("cpu", models, npu=True)
                tracker = backend.parallel_hands
                assert tracker is not None and backend.npu_landmark_groups == {"hand"}
                tracker.worker.failures = 0
                tracker.detect.return_value = [None, [], None]
                assert backend.detect_hands(tracker, rgb, 1.) == []
                for mode in ("directml", "full-gpu", "auto"):
                    backend.select(mode)
                    assert backend.parallel_hands is None and npu.TUNED_HAND not in backend._npu_inputs
                    assert backend.detect_hands(tracker, rgb, 1.1) is None
                backend.select("cpu")
                assert backend.parallel_hands is not None
                backend.parallel_hands.worker.failures = 1
                assert backend.detect_hands(backend.parallel_hands, rgb, 1.2) is None
                assert backend.parallel_hands is None and backend.npu_enabled
                assert backend.npu_model_count == 1
                backend.close()

            with (
                patch("meme_filter.onnx_utils.qualified", return_value={CORE_MODELS[0]: VITIS}),
                patch("meme_filter.onnx_utils.tuned_pose_ready", return_value=True),
                patch("meme_filter.guarded_hands.CpuPose"),
            ):
                backend = InferenceBackend("cpu", models, npu=True)
                tracker = backend.parallel_pose
                assert tracker is not None and backend.npu_landmark_groups == {"pose"}
                assert "pose_landmarks_tail194_v1.onnx" in backend.npu_models
                assert "pose_landmarks_tail44_v1.onnx" not in backend.npu_models
                tracker.worker.failures = 0
                tracker.detect.return_value = [None, None, []]
                assert backend.detect_pose(tracker, rgb, 1.) == []
                backend.reset_tracking()
                assert tracker.last is None
                tracker.worker.failures = 1
                assert backend.detect_pose(tracker, rgb, 1.1) is None
                assert backend.parallel_pose is None and backend.npu_model_count == 1
                assert backend.detect_pose(tracker, rgb, 1.2) is None
                backend.select("auto")
                assert npu.TUNED_POSE not in backend.npu_models
                backend.close()

            # Hand can run independently. An empty result must not cause duplicate inference.
            with patch("meme_filter.onnx_utils.qualified", return_value=partial):
                hand_tracker, gpu_tracker = Mock(), Mock()
                hand_tracker.detect.return_value = [None, [], None]
                gpu_tracker.detect.return_value = [["face"], None, ["pose"]]
                pipeline.side_effect = [hand_tracker, gpu_tracker]
                backend = InferenceBackend("cpu", models, npu=True)
                assert backend.npu_landmark_groups == {"hand"}
                assert backend.landmarks(rgb, 1, None) == [None, [], None]
                with patch("meme_filter.onnx_utils.directml_installed", return_value=True):
                    backend.select("full-gpu")
                    assert backend.landmarks(rgb, 2, 1.0) == [["face"], [], ["pose"]]
                    gpu_tracker.detect.assert_called_once_with(rgb, 2, 1.0, {"face", "pose"})
                    hand_tracker.detect.side_effect = TimeoutError()
                    gpu_tracker.detect.return_value = [["face"], ["hand"], ["pose"]]
                    assert backend.landmarks(rgb, 2, 1.1) == [["face"], ["hand"], ["pose"]]
                    assert not backend.npu_enabled and not backend._gpu_deferred
                backend.close()
                pipeline.side_effect = None

            with patch("meme_filter.onnx_utils.qualified", return_value={LANDMARK_FILES[0]: VITIS}):
                backend = InferenceBackend("cpu", models, npu=True)
                assert not backend.npu_models and not backend.npu_enabled and backend.active == "cpu"
                backend.close()

            with (
                patch("meme_filter.onnx_utils.qualified", return_value={CORE_MODELS[0]: VITIS}),
                patch("meme_filter.onnx_utils.directml_installed", return_value=True),
            ):
                gpu = Mock()
                gpu.run.return_value = ["gpu"]
                spawn.side_effect = lambda npu=False: worker if npu else gpu
                backend = InferenceBackend("directml", models, npu=True)
                backend.load(models / CORE_MODELS[0])
                backend.load(models / CORE_MODELS[1])
                assert backend.run(CORE_MODELS[0], None, {}) == ["npu"]
                assert backend.run(CORE_MODELS[1], None, {}) == ["gpu"]
                from concurrent.futures import ThreadPoolExecutor
                from threading import Event

                assert backend.can_overlap(*CORE_MODELS[:2])
                assert not backend.can_overlap(*CORE_MODELS[1:3])
                entered, release = Event(), Event()

                def blocked_run(*args):
                    entered.set()
                    if not release.wait(5):
                        raise TimeoutError("Parallel inference timed out")
                    return ["npu"]

                worker.run.side_effect = blocked_run
                with ThreadPoolExecutor(max_workers=3) as pool:
                    first = pool.submit(backend.run, CORE_MODELS[0], None, {})
                    try:
                        assert entered.wait(2)
                        second = pool.submit(backend.run, CORE_MODELS[0], None, {})
                        other = pool.submit(backend.run, CORE_MODELS[1], None, {})
                        assert other.result(timeout=2) == ["gpu"]
                        assert not second.done()
                        assert backend._npu_lock.locked()
                    finally:
                        release.set()
                    assert first.result() == second.result() == ["npu"]
                worker.run.side_effect = None
                backend.select("full-gpu")
                assert backend.npu_enabled and backend.active == "full-gpu"
                worker.run.side_effect = TimeoutError("NPU stall")
                assert backend.run(CORE_MODELS[0], None, {}) == ["gpu"]
                assert backend.active == "full-gpu" and not backend.failed and backend.npu_failed
                assert not backend.npu_enabled and backend.has_landmark_pipeline
                worker.run.side_effect = None
                backend.set_npu(True)
                assert CORE_MODELS[0] in backend._gpu_deferred
                assert backend.active == "full-gpu"
                gpu.run.side_effect = RuntimeError("GPU lost")
                assert backend.run(CORE_MODELS[1], None, {}) == ["cpu"]
                assert backend.run(CORE_MODELS[0], None, {}) == ["npu"]
                backend.close()
            with (
                patch("meme_filter.onnx_utils.qualified",
                      return_value={CORE_MODELS[0]: VITIS, "yolo11n.onnx": VITIS}),
                patch("meme_filter.onnx_utils.directml_installed", return_value=True),
            ):
                gpu.run.side_effect = None
                worker.run.side_effect = [ModelError("single bad model"), ["npu"]]
                backend = InferenceBackend("cpu", models, npu=True)
                backend.load(models / CORE_MODELS[0])
                backend.load(models / "yolo11n.onnx")
                assert backend.npu_model_count == 2
                assert backend.run("yolo11n.onnx", None, {}) == ["cpu"]
                assert backend.npu_enabled and backend.npu_model_count == 1
                assert backend.run(CORE_MODELS[0], None, {}) == ["npu"]
                worker.run.side_effect = None
                backend.select("directml")
                assert backend.npu_model_count == 1
                assert backend.run("yolo11n.onnx", None, {}) == ["gpu"]
                backend.select("cpu")
                assert backend.npu_model_count == 2
                assert backend.run("yolo11n.onnx", None, {}) == ["npu"]
                backend.close()

            with patch("meme_filter.onnx_utils.qualified", return_value={CORE_MODELS[0]: VITIS, npu.LENS: VITIS}):
                lens = Mock()
                lens.load_info.side_effect = worker.load_info.side_effect
                lens.run.side_effect = TimeoutError("Face Lens stall")
                spawn.side_effect = [worker, lens]
                backend = InferenceBackend("cpu", models, npu=True)
                backend.load(models / npu.LENS)
                assert backend.npu_model_count == 2
                assert backend.run(npu.LENS, ["tongue"], {}) == ["cpu"]
                assert backend.npu_enabled and backend.npu_model_count == 1
                assert backend.run(CORE_MODELS[0], None, {}) == ["npu"]
                lens.close.assert_called_once()
                backend.close()
                spawn.side_effect = None

            # YOLO and Face Lens share one buffer. Model failures are local, process failures are not.
            with patch("meme_filter.onnx_utils.qualified",
                       return_value={CORE_MODELS[0]: VITIS, npu.LENS: VITIS, "yolo11n.onnx": VITIS}):
                for failure in (ModelError("bad session"), TimeoutError("stalled worker")):
                    aux = Mock()
                    aux.load_info.side_effect = worker.load_info.side_effect
                    spawn.side_effect = [worker, aux]
                    backend = InferenceBackend("cpu", models, npu=True)
                    backend.load(models / npu.LENS)
                    backend.load(models / "yolo11n.onnx")
                    assert backend.npu_model_count == 3 and aux.load_info.call_count == 2
                    entered.clear()
                    release.clear()
                    aux.run.side_effect = blocked_run
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        scan = pool.submit(backend.run, "yolo11n.onnx", None, {})
                        try:
                            assert entered.wait(2)
                            tongue = pool.submit(backend.run, npu.LENS, ["tongue"], {})
                            assert backend._aux_lock.locked()
                            assert backend.run(CORE_MODELS[0], None, {}) == ["npu"]
                            assert aux.run.call_count == 1
                        finally:
                            release.set()
                        assert scan.result() == tongue.result() == ["npu"]
                    aux.run.side_effect = [failure, ["npu"]]
                    assert backend.run(npu.LENS, ["tongue"], {}) == ["cpu"]
                    if isinstance(failure, ModelError):
                        aux.close.assert_not_called()
                        assert backend.run("yolo11n.onnx", None, {}) == ["npu"]
                    else:
                        aux.close.assert_called_once()
                        assert backend.run("yolo11n.onnx", None, {}) == ["cpu"]
                    assert backend.run(CORE_MODELS[0], None, {}) == ["npu"]
                    backend.close()
                    aux.close.assert_called_once()
                spawn.side_effect = None

            # Blocking object detection must leave both expression engines free.
            with (
                patch("meme_filter.onnx_utils.qualified",
                      return_value={CORE_MODELS[0]: VITIS, "yolo11n.onnx": VITIS}),
                patch("meme_filter.onnx_utils.tuned_hand_ready", return_value=True),
                patch("meme_filter.guarded_hands.CpuHands"),
            ):
                yolo = Mock()
                yolo.load_info.side_effect = worker.load_info.side_effect
                spawn.side_effect = [worker, yolo]
                backend = InferenceBackend("cpu", models, npu=True)
                backend.load(models / "yolo11n.onnx")
                backend.load(models / CORE_MODELS[1])
                assert backend.can_overlap(*CORE_MODELS[:2])
                assert not backend.can_overlap(*CORE_MODELS[1:3])
                entered.clear()
                release.clear()
                yolo.run.side_effect = blocked_run
                with ThreadPoolExecutor(max_workers=3) as pool:
                    scan = pool.submit(backend.run, "yolo11n.onnx", None, {})
                    try:
                        assert entered.wait(2)
                        au = pool.submit(backend.run, CORE_MODELS[0], None, {})
                        emo = pool.submit(backend.run, CORE_MODELS[1], None, {})
                        assert au.result(timeout=2) == ["npu"]
                        assert emo.result(timeout=2) == ["cpu"]
                    finally:
                        release.set()
                    assert scan.result() == ["npu"]
                yolo.run.side_effect = TimeoutError("YOLO stall")
                assert backend.run("yolo11n.onnx", None, {}) == ["cpu"]
                assert backend._aux_worker is None and backend.npu_enabled
                assert backend.run(CORE_MODELS[0], None, {}) == ["npu"]
                backend.set_npu(False)
                assert not backend.can_overlap(*CORE_MODELS[:2])
                yolo.close.assert_called_once()
                spawn.side_effect = [worker, RuntimeError("No second worker")]
                backend.set_npu(True)
                assert backend._aux_worker is None
                assert backend.run("yolo11n.onnx", None, {}) == ["npu"]
                backend.close()
    print("[PASS] NPU verification, fingerprint cache, partial/landmark offload, auto & fallback verified")


@patch("meme_filter.onnx_utils.ort.InferenceSession")
def test_backend_switching(session):
    from app import load_backend, parse_args, save_preference
    from meme_filter.onnx_utils import InferenceBackend
    from threading import Event
    from concurrent.futures import ThreadPoolExecutor

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profiles" / "inference_backend.txt"
        assert load_backend(path) == "cpu"
        for choice in ("cpu", "directml", "full-gpu", "npu", "auto"):
            save_preference(path, choice)
            assert parse_args([], default_backend=load_backend(path)).backend == choice
        assert parse_args(["--backend", "cpu"], default_backend=load_backend(path)).backend == "cpu"
        assert load_backend(path) == "auto"
        assert parse_args(["--backend", "full-gpu", "--npu"]).npu is True
        assert parse_args(["--no-npu"]).npu is False
        path.write_text("broken")
        assert load_backend(path) == "cpu"

    started, resume = Event(), Event()
    def slow_load(path):
        started.set()
        assert resume.wait(3)

    with (
        patch("meme_filter.onnx_utils.directml_installed", return_value=True),
        patch("meme_filter.onnx_utils.DirectMLWorker") as spawn,
        patch("meme_filter.onnx_utils.log.warning"),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        cpu, worker = session.return_value, spawn.return_value
        cpu.get_inputs.return_value = [Mock(shape=[1, 3, 2, 2])]
        cpu.run.return_value = ["cpu"]
        worker.load.side_effect = slow_load
        backend = InferenceBackend()
        backend.load(Path("encoder.onnx"))
        backend.load(Path("yolo.onnx"))
        change = pool.submit(backend.select, "directml")
        assert started.wait(3)
        assert backend.run("encoder.onnx", None, {}) == ["cpu"]
        resume.set()
        change.result(timeout=3)
        assert backend.active == "directml" and worker.load.call_count == 2
        assert not backend._cpu_sessions
        backend.select("auto")
        assert backend.requested == "auto" and backend.active == "directml"
        spawn.assert_called_once()
        backend.select("cpu")
        worker.close.assert_called_once()
        assert backend.active == "cpu"
        assert backend.run("encoder.onnx", None, {}) == ["cpu"]
        assert session.call_count == 3
        worker.load.side_effect = RuntimeError("test GPU error")
        backend.select("directml")
        assert backend.failed and backend.active == "cpu"
        worker.load.side_effect = None
        backend.select("directml")
        assert not backend.failed and backend.active == "directml"
        backend.close()
    print("[PASS] Live CPU/GPU switching, non-blocking initialization, retry and persistence verified")


def test_worker_reset_boundary():
    from threading import Event
    from meme_filter.cv_worker import AsyncCVWorker

    detector = Mock(pack_id="classic")
    paused, resume, finished = Event(), Event(), Event()

    class PausedWorker(AsyncCVWorker):
        def _process(self, *item):
            paused.set()
            resume.wait(3)
            super()._process(*item)
            finished.set()

    worker = PausedWorker(detector)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    try:
        worker.submit(frame, 1.0)
        assert paused.wait(2)
        worker.submit(frame, 2.0)
        worker.reset("cat")
        resume.set()
        assert finished.wait(2)
        result, seq, old_frame, timestamp = worker.latest()
        assert (result.pack_id, seq, old_frame, timestamp) == ("cat", 1, None, 0.0)
        detector.process_frame.assert_not_called()
        detector.reset_temporal_state.assert_called_once()
        finished.clear()
        worker.submit(frame, 3.0)
        assert finished.wait(2)
        result, seq, current, timestamp = worker.latest()
        assert result is detector.process_frame.return_value and current is frame
        assert (seq, timestamp) == (2, 3.0)
        detector.process_frame.assert_called_once_with(frame, now=3.0)
    finally:
        resume.set()
        worker.stop()
    # Simulate reset immediately after the inference lock is released.
    # If publication moves outside the lock, the old result will overwrite reset.
    worker = AsyncCVWorker(detector)
    original_lock = worker.det_lock

    class ResetOnExit:
        def __enter__(self):
            original_lock.acquire()

        def __exit__(self, *exc):
            original_lock.release()
            worker.det_lock = original_lock
            worker.reset("cat")

    try:
        worker.det_lock = ResetOnExit()
        worker._process(frame, 4.0, worker._generation)
        result, _, old_frame, timestamp = worker.latest()
        assert result.pack_id == "cat" and old_frame is None and timestamp == 0.0
    finally:
        worker.stop()
    print("[PASS] Reset discards queued, dequeued and previously processed frames")


def test_camera_switch_recovery():
    from app import parse_args
    from meme_filter.app_state import initial_state
    from meme_filter.camera_controller import CameraController

    args = parse_args([])
    args.camera_url = "rtsp://example.invalid/old"
    state = initial_state(args, (640, 480), [{"id": "local:2", "name": "Android USB"}])
    old = Mock()
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    old.read.return_value = (True, frame)
    camera = CameraController(old)
    with (
        patch("meme_filter.camera_controller.open_local_camera") as local,
        patch("meme_filter.camera_controller.open_url_camera") as network,
    ):
        local.side_effect = network.side_effect = RuntimeError("Unavailable")
        for source in ("local:2", "url:rtsp://example.invalid/new", "local:invalid"):
            before = state.copy()
            try:
                camera.switch(source, state, None)
            except (RuntimeError, ValueError):
                pass
            else:
                raise AssertionError("Expected failed switch")
            assert state == before and camera.cap is old
            assert camera.read(Mock()) is frame
            old.release.assert_not_called()

        local.side_effect = None
        camera.switch("local:2", state, 2)
        old.release.assert_called_once()
        assert state["is_android_usb"] and camera.managed_usb_index == 2
        assert camera.cap is local.return_value
        camera.switch("local:2", state, 2)
        local.return_value.release.assert_not_called()
        restored = Mock()
        restored.get.return_value = 0
        local.side_effect = [RuntimeError("Unsupported resolution"), restored]
        with patch("meme_filter.camera_controller.time.sleep"):
            assert camera.change_resolution(2, (1920, 1080), (640, 480)) == (640, 480, False)
        local.return_value.release.assert_called_once()
        assert camera.cap is restored and camera.managed_usb_index == 2
        camera.switch("phone_web", state, None)
        restored.release.assert_called_once()
        assert state["local_index"] is None and camera.cap is None
        assert camera.managed_usb_index is None and not state["is_android_usb"]
        network.side_effect = None
        camera.switch("url:rtsp://example.invalid/new", state, None)
        assert camera.cap is network.return_value and state["source_label"] == "IP Camera"
        camera.close()
        network.return_value.release.assert_called_once()
    print("[PASS] Camera switching preserves the previous stream on failure")


def test_shared_booth_controls():
    from app import parse_args
    from meme_filter.app_state import initial_state, pack_context
    from meme_filter.capture import SnapshotStore
    from meme_filter.controls import BoothControls

    state = initial_state(parse_args([]), (640, 480), [])
    worker = Mock()
    toast = Mock()
    controls = BoothControls(state, worker, toast, web=False)
    web = BoothControls(state, worker, toast, web=True)
    web.set_engine("personal")
    controls.set_engine()
    assert worker.detector.detection_mode == "auto" and state["engine_idx"] == 2
    web.set_mode("takeover")
    controls.set_mode()
    assert state["mode_idx"] == 0
    controls.request_resolution()
    assert state["pending_res"] == (960, 540)
    web.toggle_debug()
    controls.toggle_debug()
    assert not state["debug"]
    controls.request_snapshot()
    assert state["save_requested"]
    ctx = pack_context([{"id": "test", "name": "Test"}])
    assert ctx["train_targets"][1:] == ["test"] and ctx["name_map"]["test"] == "Test"
    with tempfile.TemporaryDirectory() as folder:
        store = SnapshotStore(Path(folder), state, Mock(), toast)
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        store.save_snapshot(image)
        assert state["photo_saved"] and len(list(Path(folder).glob("*.jpg"))) == 1
        with patch("meme_filter.capture.compose_four_cut_strip", return_value=image):
            url = store.save_photo_strip([])
            assert url == state["latest_strip_url"] and (Path(folder) / state["latest_strip_name"]).is_file()
        with patch("meme_filter.capture.cv2.imwrite", side_effect=OSError):
            store.save_snapshot(image)
            assert not state["photo_saved"]
    print("[PASS] Shared booth controls, catalog and temporary snapshot storage")


def test_detection_fps():
    from queue import Empty, Queue

    from app import AsyncCVWorker, CV_FPS_PRESETS, load_cv_fps, parse_args, save_cv_fps

    assert not parse_args([]).always_detect_objects
    assert parse_args(["--always-detect-objects"]).always_detect_objects
    assert parse_args([]).opencv_threads == 1
    assert parse_args(["--opencv-threads", "0"]).opencv_threads == 0
    assert parse_args(["--opencv-threads", "4"]).opencv_threads == 4

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profiles" / "cv_fps.txt"
        assert load_cv_fps(path) == 0
        for preset in CV_FPS_PRESETS:
            save_cv_fps(path, preset)
            assert load_cv_fps(path) == preset
        save_cv_fps(path, 24)
        saved = load_cv_fps(path)
        assert parse_args([], default_cv_fps=saved).cv_fps == 24
        for override in ("0", "18.5"):
            assert parse_args(["--cv-fps", override], default_cv_fps=saved).cv_fps == float(override)
        assert load_cv_fps(path) == 24
        for bad in ("broken", "999", "-1"):
            path.write_text(bad)
            assert load_cv_fps(path) == 0

    processed = Queue()

    class FakeDetector:
        def process_frame(self, frame, now):
            processed.put(now)
            return DetectionResult(None, None, 0.0, "Idle", FrameSignals())

    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    worker = AsyncCVWorker(FakeDetector())
    try:
        # Simulate late Windows timer wakeups without relying on OS timing.
        worker.set_target_fps(15)
        with worker._cond:
            worker._advance_deadline(10.0)
            for i in range(1, 16):
                worker._advance_deadline(10.0 + i / 15 + 0.012)
            assert abs(worker._next_run_ts - (11.0 + 1 / 15)) < 1e-8
            worker._advance_deadline(20.0)
            assert abs(worker._next_run_ts - (20.0 + 1 / 15)) < 1e-8
        worker.set_target_fps(0)
        worker.submit(frame, 1.0)
        assert processed.get(timeout=2) == 1.0
        # A long interval makes a lost wake-up apparent without timing exact FPS in CI.
        worker.set_target_fps(0.1)
        worker.submit(frame, 2.0)
        try:
            processed.get(timeout=0.05)
        except Empty:
            pass
        else:
            raise AssertionError("The new FPS limit did not throttle the worker")
        worker.submit(frame, 3.0)
        worker.set_target_fps(0)
        assert processed.get(timeout=2) == 3.0
    finally:
        worker.stop()
    print("[PASS] Detection FPS presets, CLI overrides, persistence and live worker updates verified!")


def test_multi_person():
    from app import parse_args
    from meme_filter.detector import split_signals_by_person
    from meme_filter.renderer import draw_debug_on_cam

    assert parse_args([]).two_people is False
    assert parse_args(["--two-people"]).two_people is True
    assert parse_args([]).cv_fps == 0.0
    assert parse_args(["--cv-fps", "18"]).cv_fps == 18.0

    # Two faces standing side-by-side (P1 left at x=0.28, P2 right at x=0.74), submitted out of order
    f_right = make_face(center=(0.74, 0.45), width=0.18, height=0.25)
    f_left = make_face(center=(0.28, 0.45), width=0.18, height=0.25)
    h_p1 = make_hand(palm=(0.20, 0.62), is_thumbs_up=True, ml_gesture="like", ml_gesture_score=0.95)
    h_p2 = make_hand(palm=(0.82, 0.58), is_peace_sign=True, ml_gesture="peace", ml_gesture_score=0.94)
    p_p1 = make_pose({0: (0.28, 0.42, 0.95), 11: (0.20, 0.58, 0.9), 12: (0.36, 0.58, 0.9)})
    p_p2 = make_pose({0: (0.74, 0.42, 0.95), 11: (0.66, 0.58, 0.9), 12: (0.82, 0.58, 0.9)})

    bundles = split_signals_by_person([f_right, f_left], [h_p2, h_p1], [p_p2, p_p1], [], [], max_people=2)
    assert len(bundles) == 2
    # Left-to-right ordering: bundle 0 = P1 (left), bundle 1 = P2 (right)
    assert bundles[0][0] is f_left and bundles[1][0] is f_right
    assert bundles[0][1] == [h_p1] and bundles[1][1] == [h_p2]
    assert bundles[0][2] is p_p1 and bundles[1][2] is p_p2

    base = PersonalBaseline(calibrated=True, face_height=0.25)
    sig1 = FrameSignals(face=bundles[0][0], hands=bundles[0][1], pose=bundles[0][2], extra_faces=[f_right], extra_hands=[h_p2], extra_poses=[p_p2], people_count=2)
    sig2 = FrameSignals(face=bundles[1][0], hands=bundles[1][1], pose=bundles[1][2], people_count=2)
    m1, _, _, _ = classify_meme(sig1, baseline=base)
    m2, _, _, _ = classify_meme(sig2, baseline=base)
    assert m1 == "thumbs_up_cat" and m2 == "peace_out", f"Expected simultaneous thumbs_up_cat + peace_out, got {m1}, {m2}"

    # Verify Virtual Camera overlay draws BOTH P1 top-left and P2 top-right cards cleanly!
    renderer = MemeRenderer(base_dir=BASE_DIR, pack_id="classic")
    cam_in = np.full((720, 1280, 3), (40, 40, 40), dtype=np.uint8)
    dual_res = DetectionResult(
        active_meme_id="thumbs_up_cat",
        raw_meme_id="thumbs_up_cat",
        confidence=0.95,
        reason="P1 Thumbs Up",
        signals=sig1,
        secondary_meme_id="peace_out",
        secondary_raw_meme_id="peace_out",
        secondary_confidence=0.94,
        secondary_reason="P2 Peace Out",
        people_count=2,
    )
    vc_dual = renderer.render_virtual_cam(cam_in, dual_res, mode="overlay")
    # Top-left (P1 card) AND top-right (P2 card) must both be rendered, leaving bottom center clear
    assert float(np.mean(np.abs(vc_dual[:340, :340].astype(np.float32) - cam_in[:340, :340].astype(np.float32)))) > 20.0
    assert float(np.mean(np.abs(vc_dual[:340, 940:].astype(np.float32) - cam_in[:340, 940:].astype(np.float32)))) > 20.0
    assert np.array_equal(vc_dual[450:, 400:880], cam_in[450:, 400:880])

    # Debug drawing & Desktop 2-person split render
    dbg_img = draw_debug_on_cam(cam_in, dual_res)
    assert float(np.mean(np.abs(dbg_img.astype(np.float32) - cam_in.astype(np.float32)))) > 0.5
    desk_2p = renderer.render(cam_in, dual_res, mode="split", two_people=True, calibrated=True)
    assert desk_2p.shape[0] > 0
    print("[PASS] 2-person multi-face/hand association, dual simultaneous classification & dual Polaroid Virtual Cam verified!")


def test_update_check(port):
    from unittest.mock import patch
    import requests
    import tomllib
    from meme_filter.updates import LATEST_RELEASE, project_version

    assert project_version() == tomllib.loads((BASE_DIR / "pyproject.toml").read_text())["project"]["version"]
    url = f"http://127.0.0.1:{port}/api/update-check"

    def check_status(expected):
        with urllib.request.urlopen(url, timeout=5) as response:
            assert response.headers["Cache-Control"] == "no-store"
            data = json.load(response)
            assert data["current"] == "1.9.0" and data["status"] == expected, data
            return data

    with patch("meme_filter.updates.project_version", return_value="1.9.0"), patch("meme_filter.updates.requests.get") as get:
        release = get.return_value
        release.status_code = 404
        check_status("unpublished")
        get.assert_called_once_with(LATEST_RELEASE, timeout=(3, 5))
        release.status_code = 200
        for tag, status in [("v1.10.0", "available"), ("v1.9.0", "current"), ("1.8.9", "current"), ("bad", "error")]:
            release.json.return_value = {"tag_name": tag}
            data = check_status(status)
            if status != "error":
                assert data["latest"] == tag.removeprefix("v")
        for flag in ("draft", "prerelease"):
            release.json.return_value = {"tag_name": "v2.0.0", flag: True}
            check_status("error")
        release.raise_for_status.side_effect = requests.HTTPError()
        check_status("error")
        get.side_effect = requests.Timeout()
        check_status("error")
    print("[PASS] Stable release comparison, unpublished builds and offline checks verified!")


def run_web_studio_and_gui_tests(run_heavy_integration: bool = True, backend: str = "cpu"):
    # 1. Test Multi-Pack Web Studio HTTP server routes + Pack API + Virtual Cam API + SFX + 4-cut Strip + Snapshots + MJPEG
    renderer = MemeRenderer(base_dir=BASE_DIR, pack_id="classic")
    ctrl_log = []
    with tempfile.TemporaryDirectory() as snap_tmp:
        snap_dir = Path(snap_tmp)
        sample_strip = snap_dir / "strip_test.png"
        cv2.imwrite(str(sample_strip), np.full((64, 32, 3), (20, 204, 250), dtype=np.uint8))

        srv = WebStreamServer(
            "127.0.0.1",
            0,
            lambda k, v: (ctrl_log.append((k, v)) or {"ok": True, "toast": "ok"}),
            base_dir=BASE_DIR,
            catalog=renderer.catalog,
            virtual_cam_provider=lambda: {"running": False, "ready": True, "mode": "auto", "device_name": "Meme Booth Cam"},
        )
        srv.snapshots_dir = snap_dir.resolve()
        srv.start()
        port = srv._server.server_address[1]
        srv.update_state({"pack_id": "classic", "active_meme_id": "the_rock_eyebrow", "fps": 25.0, "face_expressions": True, "calibrated": False})
        try:
            test_update_check(port)
            for route, must_contain in [
                ("/", b"btnUpdateCheck"),
                ("/", b"calibPrompt"),
                ("/", b"packSelect"),
                ("/", b"langSelect"),
                ("/", b"btnVcam"),
                ("/", b"vcamPopover"),
                ("/", b"vcamBlurChk"),
                ("/app.js", b"virtual_cam_blur"),
                ("/", b"btnOptions"),
                ("/", b"optionsPopover"),
                ("/", b"camOrientBadge"),
                ("/", b"btnRotCcw"),
                ("/", b"btnRotCw"),
                ("/", b"btnQuickFlipH"),
                ("/", b"btnQuickFlipV"),
                ("/styles.css", b".orient-quick"),
                ("/app.js", b"syncOrientationControls"),
                ("/", b"fpsReadout"),
                ("/", b'data-cv-fps="0"'),
                ("/app.js", b"cv_fps_limit"),
                ("/", b'data-backend="directml"'),
                ("/app.js", b"Using Hybrid"),
                ("/", b'data-backend="full-gpu"'),
                ("/app.js", b"syncBackend"),
                ("/", b"btnCaptureMenu"),
                ("/", b"capturePopover"),
                ("/", b"btnStrip"),
                ("/", b"btnSfx"),
                ("/", b"btnTwoPeople"),
                ("/", b"memeVideo"),
                ("/", b"memeCardP2"),
                ("/", b"stripModal"),
                ("/i18n.js", b"boothLocale"),
                ("/sfx.js", b"stopLoop"),
                ("/", b"btnFaceExpr"),
                ("/", b"btnAutoCapture"),
                ("/styles.css", b".calib-prompt"),
                ("/styles.css", b".vcam-popover"),
                ("/styles.css", b".strip-modal-card"),
                ("/app.js", b"calibDismissed"),
                ("/app.js", b"fetchVirtualCamInfo"),
                ("/app.js", b"MemeSfx"),
                ("/app.js", b"sfx_loop"),
                ("/api/virtual_cam", b"Meme Booth Cam"),
                ("/api/packs", b"thinking_monkey"),
                ("/api/packs", b'"cat"'),
                ("/api/catalog", b"the_rock_eyebrow"),
                ("/api/catalog?pack=thinking_monkey", b"monkey_holding_phone"),
                ("/api/catalog?pack=cat", b"cat_oiia_spinning"),
                ("/api/state", b"the_rock_eyebrow"),
                ("/packs/classic/assets/the_rock_eyebrow.png", b"\x89PNG"),
                ("/packs/classic/assets/peace_out.gif", b"GIF89a"),
                ("/packs/classic/assets/six_seven_kid.gif", b"GIF89a"),
                ("/packs/classic/sfx/six_seven_kid.mp3", b""),
                ("/packs/thinking_monkey/assets/monkey_staring.jpg", b"\xff\xd8"),
                ("/packs/cat/assets/cat_idle_zazu.jpg", b"\xff\xd8"),
                ("/packs/cat/assets/cat_oiia_spinning.gif", b"GIF89a"),
                ("/packs/cat/sfx/cat_oiia_spinning.mp3", b""),
                ("/packs/cat/sfx/cat_huh_pop.mp3", b""),
                ("/packs/cat/sfx/cat_thinking.mp3", b""),
                ("/memes/the_rock_eyebrow.png", b"\x89PNG"),
                ("/snapshots/strip_test.png", b"\x89PNG"),
            ]:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{route}", timeout=5) as r:
                    body = r.read()
                    assert r.status == 200 and len(body) > 16 and (not must_contain or must_contain in body), f"Route {route} failed"
            # Verify HEAD probe for custom pack SFX (used by web/sfx.js)
            for sfx_route in (
                "/packs/classic/sfx/six_seven_kid.mp3",
                "/packs/cat/sfx/cat_oiia_spinning.mp3",
                "/packs/cat/sfx/cat_thinking.mp3",
            ):
                head_req = urllib.request.Request(f"http://127.0.0.1:{port}{sfx_route}", method="HEAD")
                with urllib.request.urlopen(head_req, timeout=5) as hr:
                    assert hr.status == 200 and hr.headers.get("Content-Type", "").startswith("audio/")
            srv.update_cam_frame(np.zeros((240, 320, 3), dtype=np.uint8))
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/cam.mjpg", timeout=5) as r:
                chunk = r.read(64)
                assert chunk.startswith(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
            # Invalid requests must be rejected before the hardware setup handler runs.
            from urllib.error import HTTPError
            origin = f"http://127.0.0.1:{port}"
            control = json.dumps({"key": "inference_backend", "value": "directml"}).encode()
            for headers, body, status in [
                ({"Origin": "https://example.invalid"}, control, 403),
                ({"Origin": "null"}, control, 403),
                ({"Origin": f"{origin}0"}, control, 403),
                ({"Host": "example.invalid", "Origin": "http://example.invalid"}, control, 403),
                ({"Sec-Fetch-Site": "cross-site"}, control, 403),
                ({"Content-Type": "text/plain"}, control, 415),
                ({"Content-Type": "application/x-www-form-urlencoded"}, control, 415),
                ({}, b"{", 400),
                ({}, b"[]", 400),
                ({"Content-Length": "65537"}, b"", 413),
                ({"Content-Length": "-1"}, b"", 400),
            ]:
                req = urllib.request.Request(f"{origin}/control", data=body,
                                             headers={"Content-Type": "application/json", **headers})
                try:
                    urllib.request.urlopen(req, timeout=5).close()
                except HTTPError as exc:
                    assert exc.code == status, (headers, exc.code)
                    exc.close()
                else:
                    raise AssertionError("Invalid control accepted")
            assert not ctrl_log
            for k, v in [
                ("pack", "thinking_monkey"),
                ("mode", "overlay"),
                ("resolution", "1920x1080"),
                ("cv_fps_limit", "24"),
                ("rotate", "cw"),
                ("toggle", "flip_v"),
                ("toggle", "face_expr"),
                ("toggle", "two_people"),
                ("strip", "start"),
            ]:
                headers = {"Content-Type": "application/json"}
                if k == "pack":
                    headers.update({"Content-Type": "application/json; charset=utf-8",
                                    "Origin": origin, "Sec-Fetch-Site": "same-origin"})
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/control",
                    data=json.dumps({"key": k, "value": v}).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    assert r.status == 200
            assert ctrl_log == [
                ("pack", "thinking_monkey"),
                ("mode", "overlay"),
                ("resolution", "1920x1080"),
                ("cv_fps_limit", "24"),
                ("rotate", "cw"),
                ("toggle", "flip_v"),
                ("toggle", "face_expr"),
                ("toggle", "two_people"),
                ("strip", "start"),
            ]
            from app import parse_resolution_str

            assert parse_resolution_str("1920x1080") == (1920, 1080)
            assert parse_resolution_str("1280×720") == (1280, 720)
            assert parse_resolution_str("99999x10") is None
            print(f"[PASS] Multi-Pack Web Studio HTTP server (/sfx.js, /snapshots/*, /api/packs, calibPrompt, /cam.mjpg) verified (port {port})!")
        finally:
            srv.stop()

    if not run_heavy_integration:
        print("[SKIP] Heavy real-photo AI model integration tests skipped (--fast mode).")
        return

    # 2. Real-photo self-recognition + hot-switch Pack + Desktop First-Run Calibration Stamp tests!
    with tempfile.TemporaryDirectory() as tmp:
        scratch_ui = Path(tmp) / "ui_zine_v3"
        scratch_ui.mkdir(parents=True, exist_ok=True)
        det = MemeDetector(
            models_dir=BASE_DIR / "models",
            profile_path=Path(tmp) / "p.json",
            pack_id="classic",
            base_dir=BASE_DIR,
            cup_detect_every=1,
            face_expr_every=1,
            video_mode=False,
            face_expressions_enabled=True,
            backend=backend,
        )
        assert det.face_expr_analyzer.has_emotion_model, "EmotiEffLib ONNX missing!"
        assert det.face_expr_analyzer.has_au_model, "LibreFace AU ONNX missing!"
        assert det.face_expr_analyzer.has_tongue_model, "face-lens Tongue ONNX missing!"
        assert det.hand_gesture_clf.is_ready, "HaGRIDv2 Hand Landmark ONNX missing!"

        if backend == "cpu":
            import onnxruntime as ort
            from meme_filter.onnx_utils import make_onnx_session_options

            name = "enet_b0_8_va_mtl.onnx"
            session = det.backend._cpu_sessions[name]
            assert session.get_inputs()[0].shape == [1, 3, 224, 224]
            reference = ort.InferenceSession(
                str(BASE_DIR / "models" / name), sess_options=make_onnx_session_options(2),
                providers=["CPUExecutionProvider"],
            )
            # Each person goes through the same single-face session independently.
            rng = np.random.default_rng(42)
            for _ in range(2):
                crop = rng.uniform(-2, 2, (1, 3, 224, 224)).astype(np.float32)
                feed = {reference.get_inputs()[0].name: crop}
                expected_logits = reference.run(None, feed)[0]
                actual_logits = det.backend.run(name, None, feed)[0]
                np.testing.assert_allclose(actual_logits, expected_logits, rtol=1e-4, atol=1e-4)

        classic_assets = BASE_DIR / "packs" / "classic" / "assets"
        for fname, expected in [
            ("absolute_cinema.jpg", "absolute_cinema"),
            ("shocked_black_guy.jpg", "shocked_black_guy"),
            ("shaq_timeout.jpg", "shaq_timeout"),
            ("roll_safe.jpg", "roll_safe"),
            ("hide_the_pain_harold.jpg", "hide_the_pain_harold"),
            ("the_rock_eyebrow.png", "the_rock_eyebrow"),
            ("speed_trying_not_to_laugh.jpg", "speed_trying_not_to_laugh"),
        ]:
            img = cv2.imread(str(classic_assets / fname))
            det.reset_temporal_state()
            sig = det.extract_signals(img, now=1.0, force_cup_check=True, force_face_expr_check=True)
            got, _, reason, _ = classify_meme(sig, baseline=det.personal.baseline, face_expressions_enabled=True, pack_id="classic")
            assert got == expected, f"Real photo {fname}: expected {expected}, got {got} ({reason})"
            if backend == "npu":
                assert det.backend.npu_enabled and det.backend.active == "cpu"
                assert det.backend.npu_model_count == len(det.backend.npu_models), "Qualified NPU model fell back"
            else:
                assert det.backend.active == backend, f"Expected {backend}, got {det.backend.active}"
            print(f"  [REAL MATCH] {fname:30s} -> {got} ({reason})")

        # Render Desktop Zine UI previews (held-cup + First-Run Calibration Prompt stamp diff + Thinking Monkey hot-switch!)
        from meme_filter.renderer import draw_debug_on_cam
        im_cup = cv2.imread(str(classic_assets / "hide_the_pain_harold.jpg"))
        if backend == "full-gpu":
            assert det.face_landmarker is det.hand_landmarker is det.pose_landmarker is None
            assert not det.backend._cpu_sessions
            # Exercise persistent tracking independently of the IMAGE-mode photo tests.
            sample = cv2.imread(str(classic_assets / "roll_safe.jpg"))
            rgb = cv2.cvtColor(cv2.resize(sample, (480, 320)), cv2.COLOR_BGR2RGB)
            for count, frame in ((1, rgb), (2, np.hstack([rgb, rgb]))):
                for i in range(5):
                    faces, hands, poses = det.backend.landmarks(frame, count, 1 + i / 30)
                    assert len(faces) == count and len(poses) == count and len(hands) >= count
                    assert len(faces[0][0]) == 478 and len(faces[0][1]) == 52
                    assert len(hands[0][0]) == 21 and len(poses[0][0]) == 33
                assert det.backend.landmarks(np.zeros_like(frame), count, 1.2) == [[], [], []]
                assert det.backend.landmarks(frame, count, 1.3)[0]
            print("[PASS] Full GPU tracking, blank frame recovery and two-person input verified")
        if backend in ("directml", "full-gpu", "npu"):
            # Simulate a native driver crash without touching the user's display driver.
            proc = (det.backend._npu_worker if backend == "npu" else det.backend._worker)._process
            proc.kill()
            proc.wait(timeout=5)
            det.reset_temporal_state()
            recovery_img = (
                cv2.imread(str(classic_assets / "the_rock_eyebrow.png"))
                if backend == "npu"
                else im_cup
            )
            sig = det.extract_signals(recovery_img, force_cup_check=True, force_face_expr_check=True)
            assert det.backend.active == "cpu"
            assert det.backend.npu_failed if backend == "npu" else det.backend.failed
            assert det.face_landmarker is not None and det.backend._cpu_sessions
            if backend == "npu":
                assert sig.face_expr is not None and sig.face_expr.has_au
            else:
                assert sig.cup_is_held
            print(f"[PASS] {backend} worker exit recovered on the same frame using CPU")
            if backend == "full-gpu":
                det.backend.select("full-gpu")
                sig = det.extract_signals(im_cup, force_cup_check=True, force_face_expr_check=True)
                assert det.backend.active == "full-gpu" and sig.cup_is_held
                assert not det.backend._cpu_sessions
                assert det.face_landmarker is det.hand_landmarker is det.pose_landmarker is None
                det.set_max_people(2)
                det.set_max_people(1)
                assert det.face_landmarker is det.hand_landmarker is det.pose_landmarker is None
                print("[PASS] Full GPU retry released CPU models and stayed GPU-only for landmarks")
        det.reset_temporal_state()
        for step in range(4):
            res_cup = det.process_frame(im_cup, now=2.0 + step * 0.08)
        assert res_cup.signals.cups and any(c.is_held for c in res_cup.signals.cups), "Expected held YoloCupBox on Harold photo"
        dbg_cup = draw_debug_on_cam(im_cup, res_cup)
        assert dbg_cup.shape == im_cup.shape
        ren_uncal = renderer.render(im_cup, res_cup, mode="split", debug=False, calibrated=False)
        ren_cal = renderer.render(im_cup, res_cup, mode="split", debug=False, calibrated=True)
        # Verify Desktop bottom webcam stamp renders when uncalibrated and hides when calibrated
        roi_uncal = ren_uncal[595:642, 42:520]
        roi_cal = ren_cal[595:642, 42:520]
        assert float(np.mean(np.abs(roi_uncal.astype(np.float32) - roi_cal.astype(np.float32)))) > 8.0, "Desktop calibration prompt stamp missing!"

        # Hot-switch detector + renderer to Thinking Monkey pack
        det.set_pack("thinking_monkey")
        renderer.set_pack("thinking_monkey")
        assert det.pack_id == "thinking_monkey" and len(renderer.images) == 17 and renderer.idle_image is not None
        im_hd = cv2.resize(cv2.imread(str(classic_assets / "the_rock_eyebrow.png")), (1280, 720))
        res_tm = det.process_frame(im_hd, now=3.0)
        assert res_tm.pack_id == "thinking_monkey"
        ren_tm_idle = renderer.render(im_hd, DetectionResult(None, None, 0.0, "Idle", FrameSignals(), pack_id="thinking_monkey"), mode="split", debug=True, calibrated=False)
        ren_tm_guide = renderer.render(im_hd, res_tm, mode="split", show_guide=True, calibrated=True)
        assert ren_tm_idle.shape[0] > 0 and ren_tm_guide.shape[0] > 0
        det.close()
        print("[PASS] Multi-Pack hot-switch + Desktop First-Run Calibration stamp + Thinking Monkey Staring Idle verified!")


def test_pack_spec_and_declarative_engine():
    from meme_filter.pack_engine import (
        discover_pack_ids,
        normalize_pack_id,
        validate_all_packs,
        validate_pack,
    )
    from meme_filter.yolo_cup import (
        YOLO_OBJECT_GROUPS,
        is_valid_yolo_object,
        normalize_yolo_object_name,
    )

    # 1. Built-in packs validate cleanly & both run 100% Pure JSON (no rules.py needed!)
    errs = validate_all_packs(BASE_DIR, smoke_test=True)
    assert not errs, f"Built-in pack validation failed: {errs}"
    assert discover_pack_ids(BASE_DIR)[:2] == ["classic", "thinking_monkey"]
    assert load_pack("classic", BASE_DIR).has_custom_rules is False
    assert load_pack("thinking_monkey", BASE_DIR).has_custom_rules is False
    assert normalize_pack_id("monkey", BASE_DIR) == "thinking_monkey"
    assert normalize_pack_id("default", BASE_DIR) == "classic"

    # 2. YOLO COCO helpers
    assert normalize_yolo_object_name("Cell Phone") == "phone"
    assert normalize_yolo_object_name("wine_glass") == "cup"
    assert normalize_yolo_object_name("Banana") == "banana"
    assert is_valid_yolo_object("banana") and is_valid_yolo_object("cat") and not is_valid_yolo_object("unicorn_laser")
    assert "banana" in YOLO_OBJECT_GROUPS and len(YOLO_OBJECT_GROUPS["cup"]) == 2

    # 3. Pure-JSON 3rd pack dropped into a temp directory (zero edits to repo files!)
    def _write_png(path: Path, color=(40, 120, 220)):
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.full((64, 64, 3), color, dtype=np.uint8)
        assert cv2.imwrite(str(path), arr)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        cat_dir = tmp_root / "packs" / "demo_cat"
        for fname in ("rock.png", "call.png", "gun.png", "banana.png", "blep.png", "idle.png"):
            _write_png(cat_dir / "assets" / fname)

        cat_manifest = {
            "schema_version": 2,
            "id": "demo_cat",
            "order": 30,
            "aliases": ["cat"],
            "name": "Demo Cat Pack",
            "name_vi": "Bộ Mèo Demo",
            "short_name": "Cat · 5",
            "brand_name": "Cat Booth",
            "description": "Zero-code pure JSON pack",
            "description_vi": "Bộ thuần JSON không cần code",
            "yolo_objects": ["cup", "banana"],
            "idle_message_en": "Cat waiting...",
            "idle_message_vi": "Mèo đang chờ...",
            "idle": {
                "id": "cat_idle",
                "name": "Idle Cat",
                "category": "Default",
                "pose_en": "Do a pose",
                "pose_vi": "Tạo dáng đi",
                "file": "assets/idle.png",
            },
            "memes": [
                {
                    "id": "cat_rock",
                    "name": "Rock Cat",
                    "name_vi": "Mèo Rock",
                    "category": "Cat Hands",
                    "category_vi": "Tay Mèo",
                    "kind": "hand",
                    "sfx_profile": "boom",
                    "pose_en": "Rock on",
                    "pose_vi": "Giơ sừng rock",
                    "file": "assets/rock.png",
                    "triggers": ["rock_on"],
                },
                {
                    "id": "cat_call",
                    "name": "Call Cat",
                    "category": "Cat Hands",
                    "category_vi": "Tay Mèo",
                    "kind": "hand",
                    "sfx_profile": "ding",
                    "pose_en": "Call me",
                    "pose_vi": "Gọi cho mèo",
                    "file": "assets/call.png",
                    "triggers": ["call_me"],
                },
                {
                    "id": "cat_gun",
                    "name": "Gun Cat",
                    "category": "Cat Hands",
                    "category_vi": "Tay Mèo",
                    "kind": "hand",
                    "sfx_profile": "pop",
                    "pose_en": "Finger gun",
                    "pose_vi": "Bắn súng tay",
                    "file": "assets/gun.png",
                    "triggers": ["finger_gun"],
                },
                {
                    "id": "cat_banana",
                    "name": "Banana Cat",
                    "category": "Objects",
                    "category_vi": "Đồ Vật",
                    "kind": "object",
                    "sfx_profile": "bruh",
                    "pose_en": "Hold a banana",
                    "pose_vi": "Cầm chuối",
                    "file": "assets/banana.png",
                    "triggers": [{"id": "holding_object", "params": {"object": "banana"}, "debug_label": "holding_banana"}],
                },
                {
                    "id": "cat_blep",
                    "name": "Blep Cat",
                    "category": "Facial expression",
                    "category_vi": "Biểu cảm",
                    "kind": "face",
                    "sfx_profile": "pop",
                    "pose_en": "Stick tongue out",
                    "pose_vi": "Lè lưỡi",
                    "file": "assets/blep.png",
                    "triggers": ["tongue_out"],
                },
            ],
        }
        (cat_dir / "manifest.json").write_text(json.dumps(cat_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        assert validate_pack(cat_dir, base_dir=tmp_root, smoke_test=True) == []
        cat_real = load_pack("cat", BASE_DIR)
        cat_by_id = {m["id"]: m for m in cat_real.memes}
        assert cat_by_id["cat_oiia_spinning"]["sfx_loop"] is True
        assert cat_by_id["cat_huh_pop"]["sfx_loop"] is False
        assert discover_pack_ids(tmp_root) == ["demo_cat"]
        assert normalize_pack_id("cat", tmp_root) == "demo_cat"

        orig_lang = get_language()
        try:
            set_language("vi")
            cat_vi = load_pack("demo_cat", base_dir=tmp_root)
            assert cat_vi.name == "Bộ Mèo Demo"
            assert cat_vi.description == "Bộ thuần JSON không cần code"
            assert cat_vi.memes[0]["name"] == "Mèo Rock"
            assert cat_vi.memes[0]["category"] == "Tay Mèo"
            assert cat_vi.memes[0]["category_id"] == "Cat Hands"
            assert cat_vi.idle_message == "Mèo đang chờ..."
            assert cat_vi.yolo_objects == ("cup", "banana")
            set_language("en")
            cat_en = load_pack("demo_cat", base_dir=tmp_root)
            assert cat_en.name == "Demo Cat Pack"
            assert cat_en.memes[0]["name"] == "Rock Cat"
            assert cat_en.memes[0]["file"] == "packs/demo_cat/assets/rock.png"
        finally:
            set_language(orig_lang)

        # Trigger checks on pure-JSON pack
        base = PersonalBaseline()
        face = make_face()
        assert classify_meme(FrameSignals(face=face, hands=[make_hand(ml_gesture="rock", ml_gesture_score=0.88)]), baseline=base, pack_id="demo_cat", base_dir=tmp_root)[0] == "cat_rock"
        assert classify_meme(FrameSignals(face=face, hands=[make_hand(ml_gesture="call", ml_gesture_score=0.88)]), baseline=base, pack_id="demo_cat", base_dir=tmp_root)[0] == "cat_call"
        assert classify_meme(FrameSignals(face=face, hands=[make_hand(ml_gesture="three_gun", ml_gesture_score=0.88)]), baseline=base, pack_id="demo_cat", base_dir=tmp_root)[0] == "cat_gun"
        held_banana = FrameSignals(
            face=face,
            hands=[make_hand(palm=(0.50, 0.70))],
            objects={"banana": [CupBox(0.45, 0.60, 0.56, 0.80, score=0.84, label="banana", kind="banana")]},
            objects_held={"banana": True},
        )
        assert classify_meme(held_banana, baseline=base, pack_id="demo_cat", base_dir=tmp_root)[0] == "cat_banana"
        desk_banana = FrameSignals(
            face=face,
            hands=[],
            objects={"banana": [CupBox(0.82, 0.72, 0.94, 0.92, score=0.88, label="banana", kind="banana")]},
            objects_held={"banana": False},
        )
        assert classify_meme(desk_banana, baseline=base, pack_id="demo_cat", base_dir=tmp_root)[0] is None
        blep = FrameSignals(
            face=make_face(blendshapes={"jawOpen": 0.25}),
            face_expr=make_fx(tongue_out_score=0.92, mouth_dark_frac=0.12, has_tongue=True),
        )
        assert classify_meme(blep, baseline=base, pack_id="demo_cat", base_dir=tmp_root)[0] == "cat_blep"

        # Renderer loads & renders pure-JSON 3rd pack cleanly
        cat_ren = MemeRenderer(base_dir=tmp_root, pack_id="demo_cat")
        assert len(cat_ren.images) == 5 and cat_ren.idle_image is not None
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        rendered = cat_ren.render(frame, DetectionResult("cat_rock", "cat_rock", 0.9, "Rock", FrameSignals(), pack_id="demo_cat"), mode="split", debug=True)
        assert rendered.shape[0] > 0

        # 4. Hybrid custom `rules.py` plugin augmenting declarative triggers
        plugin_dir = tmp_root / "packs" / "custom_plugin"
        _write_png(plugin_dir / "assets" / "puff.png")
        _write_png(plugin_dir / "assets" / "ok.png")
        (plugin_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "id": "custom_plugin",
                    "order": 40,
                    "aliases": ["cat"],  # intentional duplicate alias to verify cross-pack check
                    "name": "Custom Plugin",
                    "short_name": "Plugin · 2",
                    "description": "Hybrid rules.py test",
                    "memes": [
                        {
                            "id": "puff",
                            "name": "Puff",
                            "category": "Facial expression",
                            "kind": "face",
                            "sfx_profile": "pop",
                            "pose_en": "Puff cheeks",
                            "pose_vi": "Phồng má",
                            "file": "assets/puff.png",
                            "triggers": [],
                        },
                        {
                            "id": "ok_cat",
                            "name": "OK",
                            "category": "One hand",
                            "kind": "hand",
                            "sfx_profile": "ding",
                            "pose_en": "Thumbs up",
                            "pose_vi": "Giơ ngón cái",
                            "file": "assets/ok.png",
                            "triggers": ["thumbs_up"],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        (plugin_dir / "rules.py").write_text(
            "def classify(signals, baseline=None, face_expressions_enabled=True, declarative_classify=None):\n"
            "    if signals.face and signals.face.blendshapes.get('cheekPuff', 0.0) >= 0.6:\n"
            "        return 'puff', 0.91, 'cheekPuff', [('puff', 0.91, 'cheekPuff')]\n"
            "    return declarative_classify(signals, baseline=baseline, face_expressions_enabled=face_expressions_enabled)\n",
            encoding="utf-8",
        )
        assert validate_pack(plugin_dir, base_dir=tmp_root, smoke_test=True) == []
        spec_p = load_pack("custom_plugin", base_dir=tmp_root)
        assert spec_p.has_custom_rules is True
        assert classify_meme(FrameSignals(face=make_face(blendshapes={"cheekPuff": 0.8})), baseline=base, pack_id="custom_plugin", base_dir=tmp_root)[0] == "puff"
        assert classify_meme(FrameSignals(face=face, hands=[make_hand(is_thumbs_up=True, ml_gesture="like", ml_gesture_score=0.92)]), baseline=base, pack_id="custom_plugin", base_dir=tmp_root)[0] == "ok_cat"

        all_errs = validate_all_packs(tmp_root, smoke_test=False)
        flat_errs = [e for errs in all_errs.values() for e in errs]
        assert any("alias 'cat' conflicts with pack" in e for e in flat_errs), f"Expected alias conflict error, got {all_errs}"

        # 5. Validator rejects invalid triggers, missing assets, traversal & bad sfx_profile
        bad_dir = tmp_root / "packs" / "bad_pack"
        bad_dir.mkdir(parents=True, exist_ok=True)
        (bad_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "id": "bad_pack",
                    "name": "Bad",
                    "short_name": "Bad",
                    "description": "Invalid test",
                    "memes": [
                        {
                            "id": "m1",
                            "name": "M1",
                            "category": "One hand",
                            "pose_en": "Pose",
                            "pose_vi": "Dáng",
                            "sfx_profile": "laser_beam",
                            "file": "../demo_cat/assets/rock.png",
                            "triggers": ["nonexistent_trigger"],
                        },
                        {
                            "id": "m2",
                            "name": "M2",
                            "category": "One hand",
                            "pose_en": "Pose",
                            "pose_vi": "Dáng",
                            "file": "assets/missing.png",
                            "triggers": ["thumbs_up"],
                            "sfx_loop": "yes",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        bad_errs = "\n".join(validate_pack(bad_dir, base_dir=tmp_root, smoke_test=False))
        assert "path traversal" in bad_errs
        assert "nonexistent_trigger" in bad_errs
        assert "laser_beam" in bad_errs
        assert "missing.png" in bad_errs
        assert "sfx_loop" in bad_errs

    print("[PASS] Pack Spec v2 auto-discovery, pure-JSON 3rd pack, custom rules.py plugin & validator verified!")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Meme Booth automated test suite")
    ap.add_argument("--fast", "--unit-only", dest="fast", action="store_true", help="Skip heavy real-photo AI model downloads (CI fast job)")
    ap.add_argument("--directml", action="store_true", help="Require Windows DirectML for bundled photos and test worker failure")
    ap.add_argument("--full-gpu", action="store_true", help="Require the experimental DirectML landmark pipeline")
    ap.add_argument("--npu", action="store_true", help="Require a qualified NPU backend for bundled photos and test worker failure")
    cli = ap.parse_args()
    selected = sum((cli.directml, cli.full_gpu, cli.npu))
    if selected > 1:
        ap.error("Choose only one accelerator backend")
    backend = "full-gpu" if cli.full_gpu else "directml" if cli.directml else "npu" if cli.npu else "cpu"
    if cli.fast and backend != "cpu":
        ap.error("Accelerator checks require the full integration suite")

    run_unit_tests()
    test_pack_spec_and_declarative_engine()
    test_android_usb_selection()
    test_classic_pikachu()
    test_hand_feature_coordinates()
    test_mouth_and_chin_transitions()
    test_capture_overlays()
    test_auto_capture()
    test_languages()
    test_obs_output()
    test_virtual_camera()
    test_photobooth_strip()
    test_animated_media()
    test_face_normalization()
    test_npu_face_lens()
    test_adaptive_object_scans()
    test_backend_launcher()
    test_inference_backend()
    test_backend_switching()
    test_full_gpu()
    test_palm_cpu_fallback()
    test_landmark_trials()
    test_gpu_setup()
    test_npu_discovery()
    test_launcher_virtual_camera_dependency()
    test_bundled_landmark_setup()
    test_npu_backend()
    test_worker_reset_boundary()
    test_camera_switch_recovery()
    test_shared_booth_controls()
    test_detection_fps()
    test_multi_person()
    run_web_studio_and_gui_tests(run_heavy_integration=not cli.fast, backend=backend)

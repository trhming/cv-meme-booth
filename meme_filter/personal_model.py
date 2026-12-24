"""Personal Baseline Auto-Calibrator and Pack-Aware Few-Shot Pose + Facial Expression Classifier.

Combines:
- Calibrated MediaPipe Blendshapes (including tongueOut + asymmetric wink) + Hands (including middle-only) + Pose + YOLO Cup/Phone features
- Option 1: EmotiEffLib (8 AffectNet emotions + Valence/Arousal)
- Option 2: LibreFace 2.0 (12 FACS AU presence + 12 AU intensities + 512-dim ResNet-18 AU embedding)

Persists per-pack profiles cleanly under `profiles/<pack_id>_profile.json`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Collection

import numpy as np

from meme_filter.i18n import tr
from meme_filter.face_expression import AU_INTENSITY_IDS, AU_PRESENCE_IDS, EMOTION_NAMES

if TYPE_CHECKING:
    from meme_filter.detector import FrameSignals, HandFeatures

GESTURE_NAMES = [
    "like",
    "dislike",
    "peace",
    "peace_inverted",
    "two_up",
    "fist",
    "palm",
    "stop",
    "one",
    "point",
    "mute",
    "ok",
    "middle_finger",
    "holy",
    "rock",
    "no_gesture",
]
_SINGLE_HAND_DIM = 14 + len(GESTURE_NAMES) + 9

KEY_BLENDSHAPES = [
    "jawOpen",
    "mouthFunnel",
    "mouthPucker",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeLookOutLeft",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookInLeft",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
    "tongueOut",
]

NEUTRAL_CLASS = "neutral"

CLASSIC_FACE_MEME_IDS: frozenset[str] = frozenset(
    {
        "the_rock_eyebrow",
        "monkey_puppet",
        "surprised_pikachu",
        "speed_trying_not_to_laugh",
        "megamind_no_bitches",
        "chill_guy",
    }
)

THINKING_MONKEY_FACE_MEME_IDS: frozenset[str] = frozenset(
    {
        "monkey_angry",
        "monkey_shocked",
        "monkey_winking",
        "monkey_demonic",
        "monkey_tongue_out",
        "monkey_side_eye",
        "monkey_speed_laugh",
    }
)

# Combined default set across all built-in packs
FACE_MEME_IDS: frozenset[str] = CLASSIC_FACE_MEME_IDS | THINKING_MONKEY_FACE_MEME_IDS


@dataclass
class PersonalBaseline:
    """Median neutral resting-face measurements for the current user & webcam setup."""

    calibrated: bool = False
    brow_l: float = 0.05
    brow_r: float = 0.05
    brow_in: float = 0.05
    brow_down: float = 0.06
    smile: float = 0.06
    jaw_open: float = 0.03
    mouth_pucker: float = 0.03
    mouth_press: float = 0.03
    eye_look_left: float = 0.12
    eye_look_right: float = 0.12
    iris_gaze_x: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    face_height: float = 0.30
    au12_pre: float = 0.10
    au1_pre: float = 0.08
    au4_pre: float = 0.10

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PersonalBaseline":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calibrate_baseline_from_frames(signals_list: list["FrameSignals"]) -> PersonalBaseline:
    """Compute robust per-user median neutral baseline from resting frames."""
    faces = [s.face for s in signals_list if s.face is not None]
    if not faces:
        return PersonalBaseline(calibrated=False)

    fxs = [s.face_expr for s in signals_list if s.face_expr is not None and s.face_expr.has_au]

    def med(vals: list[float], default: float = 0.0) -> float:
        return float(np.median(vals)) if vals else default

    return PersonalBaseline(
        calibrated=True,
        brow_l=med([f.blendshapes.get("browOuterUpLeft", 0.0) for f in faces], 0.05),
        brow_r=med([f.blendshapes.get("browOuterUpRight", 0.0) for f in faces], 0.05),
        brow_in=med([f.blendshapes.get("browInnerUp", 0.0) for f in faces], 0.05),
        brow_down=med(
            [(f.blendshapes.get("browDownLeft", 0.0) + f.blendshapes.get("browDownRight", 0.0)) * 0.5 for f in faces],
            0.06,
        ),
        smile=med(
            [(f.blendshapes.get("mouthSmileLeft", 0.0) + f.blendshapes.get("mouthSmileRight", 0.0)) * 0.5 for f in faces],
            0.06,
        ),
        jaw_open=med([f.blendshapes.get("jawOpen", 0.0) for f in faces], 0.03),
        mouth_pucker=med([f.blendshapes.get("mouthPucker", 0.0) for f in faces], 0.03),
        mouth_press=med(
            [max(f.blendshapes.get("mouthPressLeft", 0.0), f.blendshapes.get("mouthPressRight", 0.0)) for f in faces],
            0.03,
        ),
        eye_look_left=med(
            [(f.blendshapes.get("eyeLookOutLeft", 0.0) + f.blendshapes.get("eyeLookInRight", 0.0)) * 0.5 for f in faces],
            0.12,
        ),
        eye_look_right=med(
            [(f.blendshapes.get("eyeLookOutRight", 0.0) + f.blendshapes.get("eyeLookInLeft", 0.0)) * 0.5 for f in faces],
            0.12,
        ),
        iris_gaze_x=med([getattr(f, "iris_gaze_x", 0.0) for f in faces], 0.0),
        yaw_deg=med([f.yaw_deg for f in faces], 0.0),
        pitch_deg=med([f.pitch_deg for f in faces], 0.0),
        face_height=max(0.12, med([f.height for f in faces], 0.30)),
        au12_pre=med([fx.au_presence.get(12, 0.10) for fx in fxs], 0.10),
        au1_pre=med([fx.au_presence.get(1, 0.08) for fx in fxs], 0.08),
        au4_pre=med([fx.au_presence.get(4, 0.10) for fx in fxs], 0.10),
    )


def _dist2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _encode_single_hand(hand: "HandFeatures | None", face) -> list[float]:
    """Encode 1 hand slot into a scale/position-normalized feature vector with HaGRIDv2 softmax scores."""
    if hand is None:
        return [0.0] * _SINGLE_HAND_DIM

    fw = face.width if face is not None else 0.22
    fcx, fcy = face.center if face is not None else (0.5, 0.45)

    rel_x = np.clip((hand.palm_center[0] - fcx) / max(fw, 0.05), -4.0, 4.0) * 0.4
    rel_y = np.clip((hand.palm_center[1] - fcy) / max(fw, 0.05), -4.0, 4.0) * 0.4

    if face is not None:
        d_mouth = np.clip(_dist2d(hand.index_tip, face.mouth_center) / max(fw, 0.05), 0.0, 3.0) / 3.0
        d_temple = (
            np.clip(
                min(_dist2d(hand.index_tip, face.left_temple), _dist2d(hand.index_tip, face.right_temple))
                / max(fw, 0.05),
                0.0,
                3.0,
            )
            / 3.0
        )
        d_chin = np.clip(_dist2d(hand.index_tip, face.chin) / max(fw, 0.05), 0.0, 3.0) / 3.0
    else:
        d_mouth, d_temple, d_chin = 1.0, 1.0, 1.0

    flags = [
        1.5,
        float(rel_x),
        float(rel_y),
        float(d_mouth),
        float(d_temple),
        float(d_chin),
        1.0 if hand.thumb_up else 0.0,
        1.0 if hand.index_extended else 0.0,
        1.0 if hand.middle_extended else 0.0,
        1.0 if hand.ring_extended else 0.0,
        1.0 if hand.pinky_extended else 0.0,
        1.4 if getattr(hand, "is_middle_only", False) else 0.0,
        float(np.clip(hand.pinch_ratio, 0.0, 2.0) * 0.5),
        float(np.clip(hand.index_angle_deg / 90.0, 0.0, 1.5)),
    ]

    ml_scores = [hand.ml_gesture_scores.get(g, 0.0) * 1.4 for g in GESTURE_NAMES]

    ps = max(hand.palm_size, 0.025)
    px, py = hand.palm_center
    tips = []
    for lm_idx in (4, 8, 12, 20):
        lx, ly = hand.landmarks[lm_idx][0], hand.landmarks[lm_idx][1]
        tips.append(float(np.clip((lx - px) / ps, -2.5, 2.5) * 0.4))
        tips.append(float(np.clip((ly - py) / ps, -2.5, 2.5) * 0.4))
    tips.append(1.0 if hand.is_open_palm else 0.0)
    return flags + ml_scores + tips


def extract_feature_vector(signals: "FrameSignals", baseline: PersonalBaseline) -> np.ndarray:
    """Build a normalized structured feature vector:
    Face BS (31) + Hands w/ HaGRIDv2 softmax (82) + Pose (8) + Cup/Phone/Motion (6) + EmotiEffLib (10) + LibreFace AU (24).
    """
    face = signals.face
    bs = face.blendshapes if face else {}

    # 1. Face blendshapes (23, with real face-lens ONNX tongue_out_score fused into tongueOut slot) + calibrated deltas (8) = 31 dims
    fx_cur = getattr(signals, "face_expr", None)
    tongue_val = max(
        float(bs.get("tongueOut", 0.0)),
        float(fx_cur.tongue_out_score) if (fx_cur is not None and fx_cur.has_tongue) else 0.0,
    )
    bs_vec = [tongue_val if name == "tongueOut" else float(bs.get(name, 0.0)) for name in KEY_BLENDSHAPES]
    if face is not None:
        brow_l_d = bs.get("browOuterUpLeft", 0.0) - baseline.brow_l
        brow_r_d = bs.get("browOuterUpRight", 0.0) - baseline.brow_r
        brow_asym = abs(brow_l_d - brow_r_d) * 1.8
        blink_asym = abs(bs.get("eyeBlinkLeft", 0.0) - bs.get("eyeBlinkRight", 0.0)) * 2.0
        zoom_delta = float(np.clip((face.height / max(baseline.face_height, 0.12)) - 1.0, -0.5, 1.5)) * 1.4
        yaw_delta = float(np.clip((face.yaw_deg - baseline.yaw_deg) / 45.0, -1.5, 1.5)) * 1.2
        pitch_delta = float(np.clip((face.pitch_deg - baseline.pitch_deg) / 35.0, -1.5, 1.5)) * 0.8
        eyes_shut_t = float(np.clip(signals.eyes_closed_duration, 0.0, 1.0)) * 1.6
        jaw_delta = float(max(0.0, bs.get("jawOpen", 0.0) - baseline.jaw_open)) * 1.5
        iris_delta = float(np.clip((getattr(face, "iris_gaze_x", 0.0) - baseline.iris_gaze_x) * 2.5, -1.8, 1.8))
    else:
        brow_asym = blink_asym = zoom_delta = yaw_delta = pitch_delta = eyes_shut_t = jaw_delta = iris_delta = 0.0

    face_block = bs_vec + [brow_asym, blink_asym, zoom_delta, yaw_delta, pitch_delta, eyes_shut_t, jaw_delta, iris_delta]

    # 2. Hands (left slot + right slot = 60 dims + 4 relational dims = 64 dims)
    fcx = face.center[0] if face is not None else 0.5
    left_hand = None
    right_hand = None
    if len(signals.hands) == 1:
        h0 = signals.hands[0]
        if h0.palm_center[0] < fcx:
            left_hand = h0
        else:
            right_hand = h0
    elif len(signals.hands) >= 2:
        hs = sorted(signals.hands[:2], key=lambda h: h.palm_center[0])
        left_hand, right_hand = hs[0], hs[1]

    hand_block = _encode_single_hand(left_hand, face) + _encode_single_hand(right_hand, face)

    if left_hand is not None and right_hand is not None:
        fw = face.width if face is not None else 0.22
        hand_sep_x = float(np.clip(abs(left_hand.palm_center[0] - right_hand.palm_center[0]) / max(fw, 0.05), 0.0, 5.0) * 0.3)
        hand_dist = float(np.clip(_dist2d(left_hand.palm_center, right_hand.palm_center) / max(fw, 0.05), 0.0, 5.0) * 0.3)
        hand_avg_y = (left_hand.palm_center[1] + right_hand.palm_center[1]) * 0.5
        two_hands_flag = 1.6
    else:
        hand_sep_x = hand_dist = hand_avg_y = two_hands_flag = 0.0

    hand_block += [two_hands_flag, hand_sep_x, hand_dist, hand_avg_y]

    # 3. Pose Full upper body (8 dims)
    pose_block = [0.0] * 8
    if signals.pose is not None and len(signals.pose.landmarks) > 16:
        lms = signals.pose.landmarks
        ls, rs = lms[11], lms[12]
        le, re = lms[13], lms[14]
        lw, rw = lms[15], lms[16]
        if ls[2] > 0.45 and rs[2] > 0.45:
            sw = max(abs(ls[0] - rs[0]), 0.10)
            shoulder_y = (ls[1] + rs[1]) * 0.5
            elbow_w = abs(le[0] - re[0]) / sw if (le[2] > 0.4 and re[2] > 0.4) else 1.0
            wrist_w = abs(lw[0] - rw[0]) / sw if (lw[2] > 0.4 and rw[2] > 0.4) else 1.0
            lw_rel = (lw[1] - shoulder_y) / sw if lw[2] > 0.4 else 0.5
            rw_rel = (rw[1] - shoulder_y) / sw if rw[2] > 0.4 else 0.5
            le_rel = (le[1] - shoulder_y) / sw if le[2] > 0.4 else 0.5
            re_rel = (re[1] - shoulder_y) / sw if re[2] > 0.4 else 0.5
            wrists_crossed = 1.5 if (lw[2] > 0.45 and rw[2] > 0.45 and (lw[0] - rw[0]) * (ls[0] - rs[0]) < -0.02 * sw) else 0.0
            pose_block = [
                1.0,
                float(np.clip(elbow_w * 0.5, 0.0, 2.0)),
                float(np.clip(wrist_w * 0.5, 0.0, 2.0)),
                float(np.clip(lw_rel * 0.5, -1.5, 1.5)),
                float(np.clip(rw_rel * 0.5, -1.5, 1.5)),
                float(np.clip(le_rel * 0.5, -1.5, 1.5)),
                float(np.clip(re_rel * 0.5, -1.5, 1.5)),
                wrists_crossed,
            ]

    # 4. YOLO Cup + Phone + Motion (6 dims)
    cup_held_flag = 2.0 if signals.cup_is_held else 0.0
    cup_score = max((c.score for c in signals.cups), default=0.0) if signals.cup_is_held else 0.0
    phone_held_flag = 2.0 if getattr(signals, "phone_is_held", False) else 0.0
    phones = getattr(signals, "phones", [])
    phone_score = max((p.score for p in phones), default=0.0) if phone_held_flag > 0 else 0.0
    obj_block = [cup_held_flag, cup_score, phone_held_flag, phone_score, signals.six_seven_score * 1.8, float(len(signals.hands)) * 0.5]

    # 5. Option 1: EmotiEffLib (8 emotions + valence + arousal = 10 dims)
    fx = getattr(signals, "face_expr", None)
    if fx is not None and fx.has_emotion:
        emo_block = [float(fx.emotions.get(e, 0.0)) * 1.3 for e in EMOTION_NAMES] + [
            float(np.clip(fx.valence, -1.0, 1.0)),
            float(np.clip(fx.arousal, -1.0, 1.0)),
        ]
    else:
        emo_block = [0.0] * 10

    # 6. Option 2: LibreFace 2.0 FACS AU (12 presence + 12 intensity/5 = 24 dims)
    if fx is not None and fx.has_au:
        au_block = [float(fx.au_presence.get(au, 0.0)) * 1.2 for au in AU_PRESENCE_IDS] + [
            float(np.clip(fx.au_intensity.get(au, 0.0) / 5.0, 0.0, 1.0)) * 1.2 for au in AU_INTENSITY_IDS
        ]
    else:
        au_block = [0.0] * 24

    return np.asarray(face_block + hand_block + pose_block + obj_block + emo_block + au_block, dtype=np.float32)


class PersonalMemeClassifier:
    """Pack-aware few-shot personal classifier combining structured features + LibreFace 512-dim AU embeddings."""

    def __init__(
        self,
        profile_path: Path | str | None = None,
        face_meme_ids: Collection[str] | None = None,
    ):
        self.profile_path = (
            Path(profile_path)
            if profile_path is not None
            else Path(__file__).resolve().parent.parent / "profiles" / "classic_profile.json"
        )
        self.face_meme_ids: frozenset[str] = (
            frozenset(face_meme_ids) if face_meme_ids is not None else FACE_MEME_IDS
        )
        self.baseline = PersonalBaseline()
        self.samples: dict[str, list[list[float]]] = {}
        self.au_embeddings: dict[str, list[list[float]]] = {}
        self._centroids: dict[str, np.ndarray] = {}
        self._au_centroids: dict[str, np.ndarray] = {}
        self._inv_scale: np.ndarray | None = None
        self._dim: int = 0
        self.load()

    def load(self):
        self.baseline = PersonalBaseline()
        self.samples = {}
        self.au_embeddings = {}
        if not self.profile_path.exists():
            self._rebuild_index()
            return
        try:
            data = json.loads(self.profile_path.read_text(encoding="utf-8"))
            self.baseline = PersonalBaseline.from_dict(data.get("baseline", {}))
            raw_samples = data.get("samples", {})
            self.samples = {
                str(k): [[float(x) for x in vec] for vec in vecs]
                for k, vecs in raw_samples.items()
                if isinstance(vecs, list) and vecs
            }
            raw_au = data.get("au_embeddings", {})
            self.au_embeddings = {
                str(k): [[float(x) for x in vec] for vec in vecs]
                for k, vecs in raw_au.items()
                if isinstance(vecs, list) and vecs
            }
            self._rebuild_index()
        except Exception:
            self.baseline = PersonalBaseline()
            self.samples = {}
            self.au_embeddings = {}
            self._rebuild_index()

    def save(self):
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 5,
            "baseline": self.baseline.to_dict(),
            "samples": self.samples,
            "au_embeddings": self.au_embeddings,
        }
        self.profile_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def set_baseline_from_frames(self, signals_list: list["FrameSignals"]):
        self.baseline = calibrate_baseline_from_frames(signals_list)
        vecs = [extract_feature_vector(s, self.baseline).tolist() for s in signals_list]
        if vecs:
            self.samples[NEUTRAL_CLASS] = vecs[-80:]
        embs = [
            s.face_expr.au_embedding.tolist()
            for s in signals_list
            if s.face_expr is not None and s.face_expr.au_embedding is not None
        ]
        if embs:
            self.au_embeddings[NEUTRAL_CLASS] = embs[-80:]
        self._rebuild_index()
        self.save()

    def add_recorded_batch(
        self,
        meme_id: str,
        signals_list: list["FrameSignals"],
        replace: bool = False,
    ) -> int:
        vecs = [extract_feature_vector(s, self.baseline).tolist() for s in signals_list]
        if not vecs:
            return len(self.samples.get(meme_id, []))
        if replace or meme_id not in self.samples:
            self.samples[meme_id] = vecs[-90:]
        else:
            self.samples[meme_id] = (self.samples[meme_id] + vecs)[-120:]

        embs = [
            s.face_expr.au_embedding.tolist()
            for s in signals_list
            if s.face_expr is not None and s.face_expr.au_embedding is not None
        ]
        if embs:
            if replace or meme_id not in self.au_embeddings:
                self.au_embeddings[meme_id] = embs[-90:]
            else:
                self.au_embeddings[meme_id] = (self.au_embeddings[meme_id] + embs)[-120:]

        self._rebuild_index()
        self.save()
        return len(self.samples[meme_id])

    def clear_class(self, meme_id: str):
        changed = False
        if meme_id in self.samples:
            del self.samples[meme_id]
            changed = True
        if meme_id in self.au_embeddings:
            del self.au_embeddings[meme_id]
            changed = True
        if changed:
            self._rebuild_index()
            self.save()

    def trained_meme_ids(self) -> list[str]:
        return sorted(k for k, v in self.samples.items() if k != NEUTRAL_CLASS and len(v) >= 5)

    def sample_count(self, meme_id: str) -> int:
        return len(self.samples.get(meme_id, []))

    def _rebuild_index(self):
        self._centroids = {}
        self._au_centroids = {}
        self._inv_scale = None
        self._dim = 0

        dims = [len(v[0]) for v in self.samples.values() if v]
        if not dims:
            return
        target_dim = max(dims)
        self._dim = target_dim

        all_vecs = [
            np.asarray(v, dtype=np.float32)
            for v in self.samples.values()
            if len(v) >= 3 and len(v[0]) == target_dim
        ]
        if all_vecs:
            stacked = np.vstack(all_vecs)
            std = np.std(stacked, axis=0)
            self._inv_scale = 1.0 / np.maximum(std, 0.25)
            for cid, vecs in self.samples.items():
                if len(vecs) >= 3 and len(vecs[0]) == target_dim:
                    arr = np.asarray(vecs, dtype=np.float32)
                    self._centroids[cid] = np.median(arr, axis=0)

        for cid, embs in self.au_embeddings.items():
            if len(embs) >= 3:
                arr = np.asarray(embs, dtype=np.float32)
                mean_v = np.mean(arr, axis=0)
                n = float(np.linalg.norm(mean_v))
                if n > 1e-6:
                    self._au_centroids[cid] = mean_v / n

    def _scaled_dist(self, a: np.ndarray, b: np.ndarray) -> float:
        d = (a - b) * self._inv_scale if self._inv_scale is not None else (a - b)
        return float(np.sqrt(np.mean(d * d)))

    def predict(
        self,
        signals: "FrameSignals",
        face_expressions_enabled: bool = True,
    ) -> tuple[str | None, float, str]:
        """Classify live frame using personal recorded prototypes (+ LibreFace 512-dim AU cosine fusion)."""
        if not self._centroids:
            return None, 0.0, tr("No personal training data")

        trained_memes = [k for k in self._centroids if k != NEUTRAL_CLASS]
        if not trained_memes:
            return None, 0.0, tr("No memes taught yet")

        vec = extract_feature_vector(signals, self.baseline)
        if self._dim > 0 and len(vec) != self._dim:
            vec = vec[: self._dim] if len(vec) > self._dim else np.pad(vec, (0, self._dim - len(vec)))

        fx = getattr(signals, "face_expr", None)
        live_au_emb = fx.au_embedding if (fx is not None and fx.au_embedding is not None) else None
        is_talking = bool(getattr(signals, "is_talking", False))

        scores: dict[str, float] = {}
        au_cos_map: dict[str, float] = {}
        for cid, cent in self._centroids.items():
            if cid in self.face_meme_ids:
                if (not face_expressions_enabled) or is_talking or len(signals.hands) > 0:
                    continue

            arr = np.asarray(self.samples[cid], dtype=np.float32)
            d_cent = self._scaled_dist(vec, cent)
            if self._inv_scale is not None:
                diffs = (arr - vec[None, :]) * self._inv_scale[None, :]
            else:
                diffs = arr - vec[None, :]
            dists = np.sqrt(np.mean(diffs * diffs, axis=1))
            k = min(5, len(dists))
            d_knn = float(np.mean(np.partition(dists, k - 1)[:k]))
            dist = 0.45 * d_cent + 0.55 * d_knn
            struct_sim = math.exp(-dist * 1.15)

            if live_au_emb is not None and cid in self._au_centroids and (cid in self.face_meme_ids or cid == NEUTRAL_CLASS):
                cos_sim = float(np.clip(np.dot(live_au_emb, self._au_centroids[cid]), -1.0, 1.0))
                au_cos_map[cid] = cos_sim
                au_sim = max(0.0, (cos_sim - 0.15) / 0.85)
                scores[cid] = 0.50 * struct_sim + 0.50 * au_sim
            else:
                scores[cid] = struct_sim

        neutral_sim = scores.get(NEUTRAL_CLASS, 0.0)
        meme_scores = sorted(
            ((cid, sc) for cid, sc in scores.items() if cid != NEUTRAL_CLASS),
            key=lambda x: x[1],
            reverse=True,
        )
        if not meme_scores:
            return None, 0.0, tr("No matching trained meme")

        best_id, best_sim = meme_scores[0]
        second_sim = meme_scores[1][1] if len(meme_scores) > 1 else 0.0

        min_sim = 0.62 if best_id in self.face_meme_ids else 0.58
        if best_sim < min_sim:
            return None, best_sim, tr("Personal ML: no match ({} {:.0%})", best_id, best_sim)
        if neutral_sim > 0.0 and best_sim < neutral_sim + 0.06:
            return None, best_sim, tr("Personal ML: close to neutral ({:.0%})", neutral_sim)
        if second_sim > 0.0 and (best_sim - second_sim) < 0.035:
            return None, best_sim, tr("Personal ML: ambiguous match {}/{}", best_id, meme_scores[1][0])

        conf = min(0.99, best_sim)
        au_note = f" | AU-emb {au_cos_map[best_id]:.0%}" if best_id in au_cos_map else ""
        return best_id, conf, tr("Personal ML matched {} ({:.0%}{})", best_id, conf, au_note)

"""Lightweight ONNXRuntime HaGRIDv2 34-class (33 gestures + no_gesture) Hand Landmark Classifier.

Runs directly on MediaPipe HandLandmarker's 21 normalized hand landmarks (< 0.3 ms/hand on CPU),
eliminating redundant RGB hand-crop CNNs and all heuristic/fake confidence percentages.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort

# Exact alphabetical 34-class taxonomy matching HaGRIDv2 official JSON annotations
HAGRID_CLASSES: tuple[str, ...] = (
    "call",
    "dislike",
    "fist",
    "four",
    "grabbing",
    "grip",
    "hand_heart",
    "hand_heart2",
    "holy",
    "like",
    "little_finger",
    "middle_finger",
    "mute",
    "no_gesture",
    "ok",
    "one",
    "palm",
    "peace",
    "peace_inverted",
    "point",
    "rock",
    "stop",
    "stop_inverted",
    "take_picture",
    "three",
    "three2",
    "three3",
    "three_gun",
    "thumb_index",
    "thumb_index2",
    "timeout",
    "two_up",
    "two_up_inverted",
    "xsign",
)

HAGRID_CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(HAGRID_CLASSES)}
NUM_CLASSES = len(HAGRID_CLASSES)
FEATURE_DIM = 102

# Clean Open_Palm-style display names for Debug wrist overlay (paired with real ONNX softmax %)
HAGRID_DISPLAY_LABELS: dict[str, str] = {
    "call": "Call",
    "dislike": "Thumb_Down",
    "fist": "Closed_Fist",
    "four": "Four",
    "grabbing": "Grabbing",
    "grip": "Grip",
    "hand_heart": "Heart",
    "hand_heart2": "Heart",
    "holy": "Hands_Clasped",
    "like": "Thumb_Up",
    "little_finger": "Pinky",
    "middle_finger": "Middle_Finger",
    "mute": "Shush",
    "no_gesture": "No_Gesture",
    "ok": "OK_Pinch",
    "one": "Pointing_Up",
    "palm": "Open_Palm",
    "peace": "Victory",
    "peace_inverted": "Victory",
    "point": "Pointing",
    "rock": "Rock",
    "stop": "Open_Palm",
    "stop_inverted": "Open_Palm",
    "take_picture": "Frame",
    "three": "Three",
    "three2": "Three",
    "three3": "Three",
    "three_gun": "Gun",
    "thumb_index": "Thumb_Index",
    "thumb_index2": "Thumb_Index",
    "timeout": "Timeout",
    "two_up": "Victory",
    "two_up_inverted": "Victory",
    "xsign": "X_Sign",
}

# Precomputed landmark index arrays for vectorized feature extraction (102 dims)
_JOINT_TRIPLETS = np.asarray(
    [
        (0, 1, 2), (1, 2, 3), (2, 3, 4),        # Thumb
        (0, 5, 6), (5, 6, 7), (6, 7, 8),        # Index
        (0, 9, 10), (9, 10, 11), (10, 11, 12),  # Middle
        (0, 13, 14), (13, 14, 15), (14, 15, 16),# Ring
        (0, 17, 18), (17, 18, 19), (18, 19, 20),# Pinky
    ],
    dtype=np.int64,
)
_JA = _JOINT_TRIPLETS[:, 0]
_JB = _JOINT_TRIPLETS[:, 1]
_JC = _JOINT_TRIPLETS[:, 2]

_TIP_PAIRS = np.asarray(
    [
        (4, 8), (4, 12), (4, 16), (4, 20),
        (8, 12), (8, 16), (8, 20),
        (12, 16), (12, 20),
        (16, 20),
    ],
    dtype=np.int64,
)
_TPA = _TIP_PAIRS[:, 0]
_TPB = _TIP_PAIRS[:, 1]

_FINGER_MCP = np.asarray([2, 5, 9, 13, 17], dtype=np.int64)
_FINGER_TIP = np.asarray([4, 8, 12, 16, 20], dtype=np.int64)


def extract_landmark_features_batch(
    coords_xy: np.ndarray,
    aspect_ratios: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Vectorized 102-dim feature extraction for a batch of 21-point 2D hand landmarks.

    Args:
        coords_xy: shape (N, 21, 2) float32 normalized coordinates.
        aspect_ratios: scalar or shape (N,) multiplier applied to X so coordinates
            are isotropic (e.g. W/H for webcam frames, ~0.75-1.0 for HaGRIDv2).

    Returns:
        float32 array of shape (N, 102).
    """
    pts = np.asarray(coords_xy, dtype=np.float32)
    if pts.ndim == 2:
        pts = pts[None, :, :]
    n = pts.shape[0]

    # Translate to wrist origin (landmark 0) & apply aspect ratio on X
    rel = pts - pts[:, 0:1, :]
    if isinstance(aspect_ratios, np.ndarray):
        rel = rel.copy()
        rel[:, :, 0] *= aspect_ratios.reshape(n, 1).astype(np.float32)
    elif aspect_ratios != 1.0:
        rel = rel.copy()
        rel[:, :, 0] *= np.float32(aspect_ratios)

    # Scale normalize by palm size = max(||lm9 - lm0||, ||lm5 - lm17||)
    d_palm_mid = np.linalg.norm(rel[:, 9, :], axis=-1)
    d_palm_knuckle = np.linalg.norm(rel[:, 5, :] - rel[:, 17, :], axis=-1)
    scale = np.maximum(np.maximum(d_palm_mid, d_palm_knuckle), 1e-4).reshape(n, 1, 1)
    norm = np.clip(rel / scale, -4.0, 4.0)

    # 1. Normalized 21 (x, y) coords -> 42 dims
    feat_coords = norm.reshape(n, 42)

    # 2. Distances from wrist to joints 1..20 -> 20 dims
    feat_wrist_d = np.linalg.norm(norm[:, 1:, :], axis=-1)

    # 3. 15 joint bend cosines -> 15 dims
    v1 = norm[:, _JA, :] - norm[:, _JB, :]
    v2 = norm[:, _JC, :] - norm[:, _JB, :]
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    dot = np.sum(v1 * v2, axis=-1)
    feat_cos = np.clip(dot / np.maximum(n1 * n2, 1e-6), -1.0, 1.0)

    # 4. 10 pairwise fingertip distances -> 10 dims
    feat_tips = np.linalg.norm(norm[:, _TPA, :] - norm[:, _TPB, :], axis=-1)

    # 5. 5 finger unit directions (10) + MCP->Tip reach lengths (5) -> 15 dims
    f_vec = norm[:, _FINGER_TIP, :] - norm[:, _FINGER_MCP, :]
    f_len = np.linalg.norm(f_vec, axis=-1)
    f_dir = f_vec / np.maximum(f_len[:, :, None], 1e-6)
    feat_fdir = f_dir.reshape(n, 10)

    return np.concatenate(
        [feat_coords, feat_wrist_d, feat_cos, feat_tips, feat_fdir, f_len],
        axis=1,
    ).astype(np.float32, copy=False)


def extract_landmark_features(
    raw_landmarks: Sequence[tuple[float, float, float]] | Sequence[Sequence[float]],
    aspect_ratio: float = 1.0,
) -> np.ndarray:
    """Extract 102-dim feature vector for a single 21-point hand."""
    xy = np.asarray([[p[0], p[1]] for p in raw_landmarks[:21]], dtype=np.float32)
    return extract_landmark_features_batch(xy[None, :, :], aspect_ratios=aspect_ratio)[0]


# Semantic HaGRIDv2 class groups used by downstream pack rules (backward-compatible with legacy test names)
HAGRID_OPEN_PALM_CLASSES: tuple[str, ...] = ("palm", "stop", "stop_inverted", "Open_Palm")
HAGRID_FIST_CLASSES: tuple[str, ...] = ("fist", "Closed_Fist")
HAGRID_VICTORY_CLASSES: tuple[str, ...] = ("peace", "peace_inverted", "two_up", "two_up_inverted", "Victory")
HAGRID_THUMBS_UP_CLASSES: tuple[str, ...] = ("like", "Thumb_Up")
HAGRID_POINT_UP_CLASSES: tuple[str, ...] = ("one", "mute", "Pointing_Up")
HAGRID_POINT_CLASSES: tuple[str, ...] = ("point", "one", "mute", "Pointing_Up")
HAGRID_OK_CLASSES: tuple[str, ...] = ("ok",)
HAGRID_MIDDLE_CLASSES: tuple[str, ...] = ("middle_finger",)
HAGRID_MUTE_CLASSES: tuple[str, ...] = ("mute",)
HAGRID_HOLY_CLASSES: tuple[str, ...] = ("holy",)


def hagrid_group_score(scores: dict[str, float] | None, group: tuple[str, ...]) -> float:
    """Sum real ONNX softmax probabilities across synonymous HaGRIDv2 classes."""
    if not scores:
        return 0.0
    return float(min(1.0, sum(scores.get(name, 0.0) for name in group)))


def format_hagrid_label(
    gesture_name: str,
    score: float,
    scores: dict[str, float] | None = None,
) -> str:
    """Format a HaGRIDv2 class + real ONNX softmax score into a concise Debug wrist badge."""
    if not gesture_name or gesture_name == "None":
        return "No_Gesture"
    display = HAGRID_DISPLAY_LABELS.get(gesture_name, gesture_name)
    final_score = float(score)
    if scores:
        # Marginalize exact softmax mass over classes sharing the same display label (e.g. palm+stop -> Open_Palm)
        grouped = sum(
            float(sc)
            for cls, sc in scores.items()
            if HAGRID_DISPLAY_LABELS.get(cls, cls) == display
        )
        final_score = min(1.0, max(final_score, grouped))
    return f"{display} {final_score:.0%}" if final_score > 0.0 else display


@dataclass(frozen=True)
class HandGesturePrediction:
    """Pure ONNX softmax classification output for one hand."""

    label: str
    score: float
    scores: dict[str, float]


class HaGridHandGestureClassifier:
    """Pure ONNXRuntime CPU classifier for HaGRIDv2 34 classes (33 gestures + no_gesture)."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        num_threads: int = 1,
    ):
        self.model_path = (
            Path(model_path)
            if model_path is not None
            else Path(__file__).resolve().parent.parent / "models" / "hagridv2_landmarks.onnx"
        )
        self.session: ort.InferenceSession | None = None
        self.input_name: str = "features"
        self.output_name: str = "probs"

        if self.model_path.exists():
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, num_threads)
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name

    @property
    def is_ready(self) -> bool:
        return self.session is not None

    def predict_batch(
        self,
        hands_landmarks: Sequence[Sequence[Sequence[float]]],
        aspect_ratio: float = 1.0,
    ) -> list[HandGesturePrediction]:
        if not hands_landmarks:
            return []
        if self.session is None:
            return [HandGesturePrediction("no_gesture", 0.0, {}) for _ in hands_landmarks]

        xy = np.asarray(
            [[[p[0], p[1]] for p in h[:21]] for h in hands_landmarks],
            dtype=np.float32,
        )
        feats = extract_landmark_features_batch(xy, aspect_ratios=aspect_ratio)
        probs_batch = self.session.run([self.output_name], {self.input_name: feats})[0]

        results: list[HandGesturePrediction] = []
        for probs in probs_batch:
            top_idx = int(np.argmax(probs))
            top_lbl = HAGRID_CLASSES[top_idx]
            top_sc = float(probs[top_idx])
            # Keep top classes + all classes >= 0.01 for clean downstream rule checks
            score_map = {HAGRID_CLASSES[i]: float(probs[i]) for i in range(NUM_CLASSES) if probs[i] >= 0.01}
            score_map[top_lbl] = top_sc
            results.append(HandGesturePrediction(label=top_lbl, score=top_sc, scores=score_map))
        return results

    def predict(
        self,
        raw_landmarks: Sequence[Sequence[float]],
        aspect_ratio: float = 1.0,
    ) -> HandGesturePrediction:
        return self.predict_batch([raw_landmarks], aspect_ratio=aspect_ratio)[0]

    def close(self):
        self.session = None

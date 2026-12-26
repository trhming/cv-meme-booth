"""Option 1 + Option 2 + Option 3 Facial Expression ONNX Engine:
- Option 1: EmotiEffLib / HSEmotion (`enet_b0_8_va_mtl.onnx`) -> 8 AffectNet emotions + Valence/Arousal
- Option 2: LibreFace 2.0 (`libreface_au_encoder/intensity/presence.onnx`) -> 12 FACS AU presence,
  12 FACS AU intensities (0..5), and a 512-dim ResNet-18 facial-muscle embedding for Personal ML.
- Option 3: face-lens (`face_lens_student.onnx`, CC BY 4.0, snakajima/face-lens) -> Mouth-gated
  ONNX tongue-out classifier (0 ms CPU when mouth closed; combined with CIE-Lab dark-cavity guard).

100% pure ONNX Runtime + OpenCV + NumPy (zero PyTorch dependency).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from meme_filter.onnx_utils import InferenceBackend, make_onnx_session_options

EMOTION_NAMES: tuple[str, ...] = (
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise",
)

# Exact official LibreFace 2.0 AU index ordering (DISFA intensity & BP4D presence)
AU_INTENSITY_IDS: tuple[int, ...] = (1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26)
AU_PRESENCE_IDS: tuple[int, ...] = (1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23, 24)

# MediaPipe 478-landmark indices for left/right eye contours, mouth corners, inner lips & cheek skin
MP_LEFT_EYE_RING = (33, 133, 160, 159, 158, 144, 145, 153)
MP_RIGHT_EYE_RING = (362, 263, 387, 386, 385, 373, 374, 380)
MP_MOUTH_CORNERS = (61, 291)
MP_INNER_LIP_RING = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)
MP_CHEEK_LEFT = (116, 123, 147, 187, 205, 50)
MP_CHEEK_RIGHT = (345, 352, 376, 411, 425, 280)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class FaceExpressionSignals:
    """Combined Option 1 (EmotiEffLib) + Option 2 (LibreFace FACS AU) inference output."""

    emotions: dict[str, float] = field(default_factory=dict)
    top_emotion: str = "Neutral"
    top_emotion_score: float = 0.0
    valence: float = 0.0
    arousal: float = 0.0
    au_presence: dict[int, float] = field(default_factory=dict)
    au_intensity: dict[int, float] = field(default_factory=dict)
    au_embedding: np.ndarray | None = None
    has_emotion: bool = False
    has_au: bool = False
    tongue_out_score: float = 0.0
    mouth_dark_frac: float = 0.0
    has_tongue: bool = False

    def active_au_tags(self, pres_thr: float = 0.50, int_thr: float = 1.2) -> list[str]:
        tags: list[str] = []
        if self.has_tongue and self.tongue_out_score >= 0.45:
            tags.append(f"tongue:{self.tongue_out_score:.0%}")
        seen: set[int] = set()
        for au in AU_PRESENCE_IDS:
            p = self.au_presence.get(au, 0.0)
            if p >= pres_thr:
                tags.append(f"AU{au}")
                seen.add(au)
        for au in AU_INTENSITY_IDS:
            if au not in seen and self.au_intensity.get(au, 0.0) >= int_thr:
                tags.append(f"AU{au}")
        return tags


def _to_imagenet_nchw(bgr_224: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_224, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    rgb = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - float(np.max(x))
    e = np.exp(z)
    return e / max(float(np.sum(e)), 1e-8)


def crop_face_tight(
    bgr_frame: np.ndarray,
    face_landmarks: list[tuple[float, float, float]],
    margin: float = 0.14,
) -> np.ndarray | None:
    """Tight upright RGB-ready face crop for EmotiEffLib (224x224)."""
    h, w = bgr_frame.shape[:2]
    if not face_landmarks or h < 16 or w < 16:
        return None
    xs = [lm[0] * w for lm in face_landmarks]
    ys = [lm[1] * h for lm in face_landmarks]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    fw, fh = x2 - x1, y2 - y1
    if fw < 20 or fh < 20:
        return None
    pad_x = fw * margin
    pad_y = fh * margin
    ix1 = max(0, int(round(x1 - pad_x)))
    iy1 = max(0, int(round(y1 - pad_y * 1.25)))
    ix2 = min(w, int(round(x2 + pad_x)))
    iy2 = min(h, int(round(y2 + pad_y)))
    if ix2 - ix1 < 16 or iy2 - iy1 < 16:
        return None
    crop = bgr_frame[iy1:iy2, ix1:ix2]
    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)


def align_face_libreface(
    bgr_frame: np.ndarray,
    face_landmarks: list[tuple[float, float, float]],
) -> np.ndarray | None:
    """Fast OpenCV affine face alignment matching LibreFace `image_align` (256->224 center crop)."""
    h, w = bgr_frame.shape[:2]
    if len(face_landmarks) < 400 or h < 16 or w < 16:
        return None

    # Compute eye centers & mouth center in pixel coordinates
    eye_a = np.mean([[face_landmarks[i][0] * w, face_landmarks[i][1] * h] for i in MP_LEFT_EYE_RING], axis=0)
    eye_b = np.mean([[face_landmarks[i][0] * w, face_landmarks[i][1] * h] for i in MP_RIGHT_EYE_RING], axis=0)
    # Ensure eye_left is geometrically on the left in image coordinates (handles mirrored webcam!)
    if eye_a[0] <= eye_b[0]:
        eye_left, eye_right = eye_a, eye_b
    else:
        eye_left, eye_right = eye_b, eye_a

    m1 = np.array([face_landmarks[MP_MOUTH_CORNERS[0]][0] * w, face_landmarks[MP_MOUTH_CORNERS[0]][1] * h])
    m2 = np.array([face_landmarks[MP_MOUTH_CORNERS[1]][0] * w, face_landmarks[MP_MOUTH_CORNERS[1]][1] * h])
    eye_avg = (eye_left + eye_right) * 0.5
    eye_to_eye = eye_right - eye_left
    mouth_avg = (m1 + m2) * 0.5
    eye_to_mouth = mouth_avg - eye_avg

    # Match LibreFace's FFHQ-style oriented square quad (em_scale=0.1)
    x_vec = eye_to_eye - np.array([-eye_to_mouth[1], eye_to_mouth[0]], dtype=np.float64)
    norm_x = float(np.hypot(x_vec[0], x_vec[1]))
    if norm_x < 4.0:
        return crop_face_tight(bgr_frame, face_landmarks)
    x_vec = x_vec / norm_x
    scale = max(float(np.hypot(*eye_to_eye)) * 2.0, float(np.hypot(*eye_to_mouth)) * 1.8)
    x_vec *= scale
    y_vec = np.array([-x_vec[1], x_vec[0]], dtype=np.float64)
    center = eye_avg + eye_to_mouth * 0.1

    # 3 corners of the source quad -> 256x256 output
    src_pts = np.array(
        [
            center - x_vec - y_vec,  # top-left
            center + x_vec - y_vec,  # top-right
            center - x_vec + y_vec,  # bottom-left
        ],
        dtype=np.float32,
    )
    dst_pts = np.array([[0.0, 0.0], [256.0, 0.0], [0.0, 256.0]], dtype=np.float32)
    mat = cv2.getAffineTransform(src_pts, dst_pts)
    aligned_256 = cv2.warpAffine(
        bgr_frame,
        mat,
        (256, 256),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    # Match LibreFace `transforms.CenterCrop(224)` on 256x256 aligned image
    return aligned_256[16:240, 16:240]


def crop_face_lens(
    bgr_frame: np.ndarray,
    face_landmarks: list[tuple[float, float, float]],
    scale: float = 1.7,
    shift_y: float = -0.12,
    out_size: int = 256,
) -> np.ndarray | None:
    """Exact square crop around MediaPipe face landmark box matching snakajima/face-lens (`student.onnx`)."""
    h, w = bgr_frame.shape[:2]
    if not face_landmarks or h < 16 or w < 16:
        return None
    xs = [lm[0] for lm in face_landmarks]
    ys = [lm[1] for lm in face_landmarks]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    fw = (max_x - min_x) * w
    fh = (max_y - min_y) * h
    size = max(fw, fh) * scale
    if size < 16.0:
        return None
    cx = ((min_x + max_x) * 0.5) * w
    cy = ((min_y + max_y) * 0.5) * h + fh * shift_y
    x0 = cx - size * 0.5
    y0 = cy - size * 0.5
    k = out_size / size
    mat = np.array([[k, 0.0, -x0 * k], [0.0, k, -y0 * k]], dtype=np.float32)
    return cv2.warpAffine(
        bgr_frame,
        mat,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def compute_mouth_dark_fraction(
    bgr_frame: np.ndarray,
    face_landmarks: list[tuple[float, float, float]],
) -> float:
    """Fraction of dark hollow throat pixels inside the inner-lip polygon relative to user's cheek luminance.

    A real protruding tongue fills the inner-lip opening with illuminated tissue (~0.01..0.28),
    whereas a wide-open shocked/yawning O-mouth leaves a dark cavity (~0.45..0.75).
    """
    h, w = bgr_frame.shape[:2]
    if len(face_landmarks) < 430 or h < 16 or w < 16:
        return 0.0

    # Work only on a tight face ROI to keep latency < 0.15 ms on CPU
    roi_idxs = MP_INNER_LIP_RING + MP_CHEEK_LEFT + MP_CHEEK_RIGHT
    pxs = [int(round(face_landmarks[i][0] * w)) for i in roi_idxs]
    pys = [int(round(face_landmarks[i][1] * h)) for i in roi_idxs]
    rx1 = max(0, min(pxs) - 2)
    ry1 = max(0, min(pys) - 2)
    rx2 = min(w, max(pxs) + 3)
    ry2 = min(h, max(pys) + 3)
    if rx2 - rx1 < 8 or ry2 - ry1 < 8:
        return 0.0

    roi_lab = cv2.cvtColor(bgr_frame[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2LAB)
    rh, rw = roi_lab.shape[:2]

    def _mask(idxs: tuple[int, ...]) -> np.ndarray:
        pts = np.array(
            [[int(round(face_landmarks[i][0] * w)) - rx1, int(round(face_landmarks[i][1] * h)) - ry1] for i in idxs],
            dtype=np.int32,
        )
        m = np.zeros((rh, rw), dtype=np.uint8)
        cv2.fillPoly(m, [pts], 255)
        return m > 0

    m_inner = _mask(MP_INNER_LIP_RING)
    if int(m_inner.sum()) < 10:
        return 0.0
    m_cheek = _mask(MP_CHEEK_LEFT) | _mask(MP_CHEEK_RIGHT)
    if int(m_cheek.sum()) < 12:
        return 0.0

    ck_l = float(roi_lab[:, :, 0][m_cheek].mean())
    in_l = roi_lab[:, :, 0][m_inner]
    dark_thr = min(65.0, ck_l * 0.42)
    return float((in_l < dark_thr).mean())


class DualFaceExpressionAnalyzer:
    """Runs Option 1 (EmotiEffLib ONNX) + Option 2 (LibreFace 2.0 AU ONNX) in pure ONNX Runtime."""

    def __init__(self, models_dir: Path | str | None = None, num_threads: int = 2,
                 backend: InferenceBackend | None = None):
        self.backend = backend or InferenceBackend()
        self.models_dir = (
            Path(models_dir) if models_dir is not None else Path(__file__).resolve().parent.parent / "models"
        )
        opts = make_onnx_session_options(num_threads)

        self._emo_sess: ort.InferenceSession | None = None
        self._emo_in: str = "input"
        self._au_enc: ort.InferenceSession | None = None
        self._au_int: ort.InferenceSession | None = None
        self._au_pre: ort.InferenceSession | None = None
        self._tongue_sess: ort.InferenceSession | None = None
        self._tongue_in: str = "input"

        emo_path = self.models_dir / "enet_b0_8_va_mtl.onnx"
        self._emo_name = emo_path.name
        if emo_path.exists():
            self._emo_sess = ort.InferenceSession(
                str(emo_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._emo_in = self._emo_sess.get_inputs()[0].name
            self.backend.load(emo_path)

        enc_path = self.models_dir / "libreface_au_encoder.onnx"
        self._encoder_name = enc_path.name
        int_path = self.models_dir / "libreface_au_intensity.onnx"
        pre_path = self.models_dir / "libreface_au_presence.onnx"
        if enc_path.exists() and int_path.exists() and pre_path.exists():
            self._au_enc = ort.InferenceSession(
                str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._au_int = ort.InferenceSession(
                str(int_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._au_pre = ort.InferenceSession(
                str(pre_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.backend.load(enc_path)

        tongue_path = self.models_dir / "face_lens_student.onnx"
        self._tongue_name = tongue_path.name
        if tongue_path.exists():
            self._tongue_sess = ort.InferenceSession(
                str(tongue_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._tongue_in = self._tongue_sess.get_inputs()[0].name
            self.backend.load(tongue_path)

    @property
    def has_emotion_model(self) -> bool:
        return self._emo_sess is not None

    @property
    def has_au_model(self) -> bool:
        return self._au_enc is not None and self._au_int is not None and self._au_pre is not None

    @property
    def has_tongue_model(self) -> bool:
        return self._tongue_sess is not None

    def analyze(
        self,
        bgr_frame: np.ndarray,
        face_landmarks: list[tuple[float, float, float]],
        run_tongue: bool = False,
    ) -> FaceExpressionSignals:
        out = FaceExpressionSignals()
        if not face_landmarks or (not self.has_emotion_model and not self.has_au_model and not self.has_tongue_model):
            return out

        # Option 1: EmotiEffLib enet_b0_8_va_mtl (8 emotions + Valence/Arousal)
        if self._emo_sess is not None:
            crop = crop_face_tight(bgr_frame, face_landmarks)
            if crop is not None:
                x_emo = _to_imagenet_nchw(crop)
                raw = self.backend.run(self._emo_name, self._emo_sess, None, {self._emo_in: x_emo})[0][0]
                probs = _softmax(raw[:8])
                out.emotions = {name: float(probs[i]) for i, name in enumerate(EMOTION_NAMES)}
                best_idx = int(np.argmax(probs))
                out.top_emotion = EMOTION_NAMES[best_idx]
                out.top_emotion_score = float(probs[best_idx])
                if len(raw) >= 10:
                    out.valence = float(np.clip(raw[8], -1.5, 1.5))
                    out.arousal = float(np.clip(raw[9], -1.5, 1.5))
                out.has_emotion = True

        # Option 2: LibreFace 2.0 AU Encoder + Intensity + Presence + 512-dim AU embedding
        if self.has_au_model:
            aligned = align_face_libreface(bgr_frame, face_landmarks)
            if aligned is not None:
                x_au = _to_imagenet_nchw(aligned)
                feat = self.backend.run(self._encoder_name, self._au_enc, None, {"image": x_au})[0].reshape(1, 512)
                raw_int = self._au_int.run(None, {"feature": feat})[0][0]
                raw_pre = self._au_pre.run(None, {"feature": feat})[0][0]

                out.au_intensity = {
                    au: float(np.clip(raw_int[i] * 5.0, 0.0, 5.0)) for i, au in enumerate(AU_INTENSITY_IDS)
                }
                out.au_presence = {
                    au: float(np.clip(raw_pre[i], 0.0, 1.0)) for i, au in enumerate(AU_PRESENCE_IDS)
                }
                emb = feat[0].astype(np.float32)
                norm = float(np.linalg.norm(emb))
                out.au_embedding = (emb / norm) if norm > 1e-6 else emb
                out.has_au = True

        # Option 3: Mouth-gated face-lens ONNX tongue-out classifier (0 ms when mouth closed!)
        if run_tongue and self._tongue_sess is not None:
            fl_crop = crop_face_lens(bgr_frame, face_landmarks)
            if fl_crop is not None:
                x_t = _to_imagenet_nchw(fl_crop)
                logits = self.backend.run(self._tongue_name, self._tongue_sess, ["tongue"], {self._tongue_in: x_t})[0][0]
                probs = _softmax(logits[:2])
                out.tongue_out_score = float(probs[1])
                out.mouth_dark_frac = compute_mouth_dark_fraction(bgr_frame, face_landmarks)
                out.has_tongue = True

        return out

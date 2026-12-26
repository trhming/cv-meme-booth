"""YOLO11n / YOLOv8n ONNX detector for held COCO objects (default: cups, wine glasses & smartphones)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from meme_filter.onnx_utils import InferenceBackend

# Exact COCO 80-class taxonomy matching Ultralytics YOLO11n / YOLOv8n outputs
COCO_CLASS_NAMES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
)

# Standard COCO 80-class indices for built-in defaults
COCO_WINE_GLASS = 40
COCO_CUP = 41
COCO_CELL_PHONE = 67

TARGET_CLASS_MAP: dict[int, tuple[str, str]] = {
    COCO_WINE_GLASS: ("wine glass", "cup"),
    COCO_CUP: ("cup", "cup"),
    COCO_CELL_PHONE: ("cell phone", "phone"),
}

YOLO_OBJECT_GROUPS: dict[str, tuple[int, ...]] = {
    name: (idx,) for idx, name in enumerate(COCO_CLASS_NAMES)
}
YOLO_OBJECT_GROUPS["cup"] = (COCO_WINE_GLASS, COCO_CUP)
YOLO_OBJECT_GROUPS["phone"] = (COCO_CELL_PHONE,)

_YOLO_ALIASES: dict[str, str] = {
    "cell phone": "phone",
    "cell_phone": "phone",
    "smartphone": "phone",
    "wine glass": "cup",
    "wine_glass": "cup",
    "mug": "cup",
}


def normalize_yolo_object_name(name: str) -> str:
    """Normalize a pack-declared YOLO COCO object name (maps aliases like 'cell phone' -> 'phone')."""
    raw = str(name or "").strip().lower()
    raw_space = raw.replace("_", " ")
    if raw in _YOLO_ALIASES:
        return _YOLO_ALIASES[raw]
    if raw_space in _YOLO_ALIASES:
        return _YOLO_ALIASES[raw_space]
    if raw_space in YOLO_OBJECT_GROUPS:
        return raw_space
    return raw


def is_valid_yolo_object(name: str) -> bool:
    """Return True if `name` maps to a supported COCO object class or semantic group."""
    return normalize_yolo_object_name(name) in YOLO_OBJECT_GROUPS


@dataclass
class YoloCupBox:
    """Normalized [0..1] bounding box for a detected handheld object (cup/mug or cell phone)."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    label: str = "cup"
    kind: str = "cup"  # "cup" or "phone"
    is_held: bool = False

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)


# Semantic alias
YoloObjectBox = YoloCupBox


def _letterbox(
    bgr: np.ndarray,
    target: int = 640,
) -> tuple[np.ndarray, float, int, int]:
    """Resize with aspect-ratio padding (standard Ultralytics letterbox)."""
    h, w = bgr.shape[:2]
    scale = min(target / max(w, 1), target / max(h, 1))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x = (target - nw) // 2
    pad_y = (target - nh) // 2
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


class YoloCupDetector:
    """ONNXRuntime YOLO11n/v8n detector filtering for COCO cup, wine glass, and cell phone in 1 pass."""

    def __init__(
        self,
        model_path: Path | str,
        score_threshold: float = 0.42,
        phone_threshold: float = 0.40,
        iou_threshold: float = 0.45,
        num_threads: int = 2,
        backend: InferenceBackend | None = None,
    ):
        self.model_path = Path(model_path)
        self.score_threshold = score_threshold
        self.phone_threshold = phone_threshold
        self.iou_threshold = iou_threshold

        self._owns_backend = backend is None
        self.backend = backend or InferenceBackend()
        self.input_name, shape = self.backend.load(self.model_path, num_threads)
        self.input_size = int(shape[2]) if isinstance(shape[2], int) else 640

    def detect_all_objects(
        self,
        bgr: np.ndarray,
        extra_objects: Sequence[str] = (),
    ) -> tuple[list[YoloCupBox], list[YoloCupBox], dict[str, list[YoloCupBox]]]:
        """Detect cups/wine glasses, cell phones, and optional pack-declared COCO classes in 1 ONNX pass."""
        h_orig, w_orig = bgr.shape[:2]
        padded, scale, pad_x, pad_y = _letterbox(bgr, self.input_size)

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None, ...]

        out = self.backend.run(self.model_path.name, None, {self.input_name: blob})[0]
        return self.decode(out, w_orig, h_orig, scale, pad_x, pad_y, extra_objects,
                           self.score_threshold, self.phone_threshold, self.iou_threshold)

    @staticmethod
    def decode(out, w_orig, h_orig, scale, pad_x, pad_y, extra_objects, score_threshold,
               phone_threshold, iou_threshold):
        """Decode a prediction with the same thresholds for live and qualification runs."""
        preds = out[0].T  # [8400, 84]

        def _extract_group(
            class_ids: list[int],
            thr: float,
            override_kind: str | None = None,
        ) -> list[YoloCupBox]:
            cls_scores = np.stack([preds[:, 4 + cid] for cid in class_ids], axis=1)
            best_col = np.argmax(cls_scores, axis=1)
            best_scores = cls_scores[np.arange(len(preds)), best_col]

            mask = best_scores >= thr
            if not np.any(mask):
                return []

            sel_preds = preds[mask]
            sel_scores = best_scores[mask]
            sel_cols = best_col[mask]

            cx, cy, bw, bh = sel_preds[:, 0], sel_preds[:, 1], sel_preds[:, 2], sel_preds[:, 3]
            x1 = (cx - bw * 0.5 - pad_x) / scale
            y1 = (cy - bh * 0.5 - pad_y) / scale
            x2 = (cx + bw * 0.5 - pad_x) / scale
            y2 = (cy + bh * 0.5 - pad_y) / scale

            boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
            indices = cv2.dnn.NMSBoxes(boxes_xywh, sel_scores.tolist(), thr, iou_threshold)
            if len(indices) == 0:
                return []

            items: list[YoloCupBox] = []
            for idx in np.asarray(indices).flatten():
                nx1 = float(np.clip(x1[idx] / max(w_orig, 1), 0.0, 1.0))
                ny1 = float(np.clip(y1[idx] / max(h_orig, 1), 0.0, 1.0))
                nx2 = float(np.clip(x2[idx] / max(w_orig, 1), 0.0, 1.0))
                ny2 = float(np.clip(y2[idx] / max(h_orig, 1), 0.0, 1.0))
                if (nx2 - nx1) < 0.028 or (ny2 - ny1) < 0.038:
                    continue
                cid = class_ids[int(sel_cols[idx])]
                if override_kind is not None:
                    lbl = COCO_CLASS_NAMES[cid] if 0 <= cid < len(COCO_CLASS_NAMES) else override_kind
                    kind = override_kind
                else:
                    lbl, kind = TARGET_CLASS_MAP[cid]
                items.append(
                    YoloCupBox(
                        x1=nx1,
                        y1=ny1,
                        x2=nx2,
                        y2=ny2,
                        score=float(sel_scores[idx]),
                        label=lbl,
                        kind=kind,
                    )
                )
            items.sort(key=lambda b: b.score, reverse=True)
            return items[:3]

        cups = _extract_group([COCO_CUP, COCO_WINE_GLASS], score_threshold)
        phones = _extract_group([COCO_CELL_PHONE], phone_threshold)
        extras: dict[str, list[YoloCupBox]] = {}
        for raw_name in extra_objects:
            norm_name = normalize_yolo_object_name(raw_name)
            if norm_name in ("cup", "phone") or norm_name in extras:
                continue
            cids = YOLO_OBJECT_GROUPS.get(norm_name)
            if not cids:
                continue
            extras[norm_name] = _extract_group(list(cids), score_threshold, override_kind=norm_name)
        return cups, phones, extras

    def detect_objects(self, bgr: np.ndarray) -> tuple[list[YoloCupBox], list[YoloCupBox]]:
        """Detect cups/wine glasses AND cell phones in a single YOLO11n ONNX pass."""
        cups, phones, _ = self.detect_all_objects(bgr, extra_objects=())
        return cups, phones

    def detect(self, bgr: np.ndarray) -> list[YoloCupBox]:
        cups, _ = self.detect_objects(bgr)
        return cups

    def close(self):
        if self._owns_backend:
            self.backend.close()


YoloObjectDetector = YoloCupDetector

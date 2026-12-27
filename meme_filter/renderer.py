"""Direction B — Indie Zine / Instant Photo Booth Renderer (Multi-Pack Desktop GUI & Snapshots)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence

from meme_filter.i18n import tr
from meme_filter.detector import (
    DetectionResult,
    describe_hand_gesture,
    summarize_debug_gesture_ascii,
    summarize_debug_gestures,
)
from meme_filter.pack_engine import DEFAULT_PACK_ID, PackSpec, load_pack
from meme_filter.zine_draw import (
    COL_COBALT,
    COL_DOT,
    COL_INK,
    COL_LEMON,
    COL_MUTED,
    COL_OK,
    COL_PAPER,
    COL_REC,
    COL_SHEET,
    draw_dashed_rect as _draw_dashed_rect,
    draw_zine_box as _draw_zine_box,
    draw_zine_stamp,
    fit_contain_rgb as _fit_contain_rgb,
    fit_cover_rgb as _fit_cover_rgb,
    make_halftone_paper,
    wrap_text as _wrap_text,
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
]

FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
]
FONT_REG_CANDIDATES = [
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
]
FONT_MONO_CANDIDATES = [
    "/usr/share/fonts/TTF/JetBrainsMonoNerdFontMono-Medium.ttf",
    "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Medium.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
]

MODE_LABELS = {
    "split": "Split",
    "overlay": "Picture-in-picture",
    "takeover": "Full screen",
}

ENGINE_LABELS = {
    "hybrid": "Hybrid",
    "personal": "Personal",
    "auto": "Automatic",
}


def _fit_cam_rgb(cam_img: np.ndarray, tw: int, th: int, *, blur_sides: bool = False) -> np.ndarray:
    """Fill landscape cameras edge-to-edge; pillarbox portrait cameras so faces/hands are not cropped."""
    ih, iw = cam_img.shape[:2]
    if iw >= ih or iw * th >= ih * tw:
        return _fit_cover_rgb(cam_img, tw, th)
    background = None
    if blur_sides:
        # Only the dimmed background may be cropped.
        scale = min(iw / tw, ih / th)
        cw, ch = max(1, round(tw * scale)), max(1, round(th * scale))
        x, y = (iw - cw) // 2, (ih - ch) // 2
        small_scale = min(1, 160 / max(tw, th))
        small = (max(1, round(tw * small_scale)), max(1, round(th * small_scale)))
        thumb = cv2.resize(cam_img[y:y + ch, x:x + cw], small, interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(thumb, (31, 31), 7)
        background = cv2.resize(cv2.convertScaleAbs(soft, alpha=0.72), (tw, th))
    return _fit_contain_rgb(cam_img, tw, th, canvas=background)


class FontManager:
    def __init__(self):
        self._bold_path = next((p for p in FONT_BOLD_CANDIDATES if Path(p).exists()), None)
        self._reg_path = next((p for p in FONT_REG_CANDIDATES if Path(p).exists()), None)
        self._mono_path = next((p for p in FONT_MONO_CANDIDATES if Path(p).exists()), None)
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    def get(self, size: int = 15, bold: bool = False, mono: bool = False):
        kind = "mono" if mono else ("bold" if bold else "reg")
        key = (kind, size)
        if key not in self._cache:
            path = self._mono_path if mono else (self._bold_path if bold else self._reg_path)
            if path is None:
                path = self._reg_path
            self._cache[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default()
        return self._cache[key]


def draw_debug_on_cam(frame_bgr: np.ndarray, result: DetectionResult, show_phone: bool = False) -> np.ndarray:
    """Draw crisp zine-ink debug overlays (hands, pose, held cup & optional held phone) on BGR webcam frame."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    sig = result.signals

    all_poses = ([sig.pose] if sig.pose is not None else []) + list(getattr(sig, "extra_poses", []))
    for pose_obj in all_poses:
        lms = pose_obj.landmarks
        for a, b in POSE_CONNECTIONS:
            if a < len(lms) and b < len(lms) and lms[a][2] > 0.45 and lms[b][2] > 0.45:
                p1 = (int(lms[a][0] * w), int(lms[a][1] * h))
                p2 = (int(lms[b][0] * w), int(lms[b][1] * h))
                cv2.line(out, p1, p2, (20, 20, 20), 4, cv2.LINE_AA)
                cv2.line(out, p1, p2, (21, 204, 250), 2, cv2.LINE_AA)

    extra_faces = list(getattr(sig, "extra_faces", []))
    all_faces = ([sig.face] if sig.face is not None else []) + extra_faces
    for f_idx, f in enumerate(all_faces):
        for pt in (f.mouth_center, f.chin, f.left_temple, f.right_temple, f.nose):
            cx, cy = int(pt[0] * w), int(pt[1] * h)
            cv2.circle(out, (cx, cy), 5, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), 3, (247, 253, 255), -1, cv2.LINE_AA)
        if len(all_faces) >= 2:
            tag = f"P{f_idx + 1}"
            tx = max(10, min(w - 50, int(f.forehead[0] * w) - 18))
            ty = max(28, int(f.forehead[1] * h) - 12)
            bg = (21, 204, 250) if f_idx == 0 else (216, 78, 29)
            fg = (20, 20, 20) if f_idx == 0 else (255, 255, 255)
            cv2.rectangle(out, (tx - 5, ty - 18), (tx + 34, ty + 4), (20, 20, 20), -1)
            cv2.rectangle(out, (tx - 7, ty - 20), (tx + 32, ty + 2), bg, -1)
            cv2.rectangle(out, (tx - 7, ty - 20), (tx + 32, ty + 2), (20, 20, 20), 2)
            cv2.putText(out, tag, (tx, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.54, fg, 2, cv2.LINE_AA)

    all_hands = list(sig.hands) + list(getattr(sig, "extra_hands", []))
    hand_cols = [(216, 78, 29), (72, 29, 225)]
    for idx, hand in enumerate(all_hands):
        col = hand_cols[idx % 2]
        pts = [(int(p[0] * w), int(p[1] * h)) for p in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(out, pts[a], pts[b], (20, 20, 20), 4, cv2.LINE_AA)
            cv2.line(out, pts[a], pts[b], col, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(out, p, 3, (247, 253, 255), -1, cv2.LINE_AA)
        cv2.circle(out, pts[8], 6, (21, 204, 250), 2, cv2.LINE_AA)
        if getattr(hand, "is_middle_only", False):
            cv2.circle(out, pts[12], 7, (72, 29, 225), 2, cv2.LINE_AA)
        hand_lbl = describe_hand_gesture(hand)
        lbl_pos = (max(8, min(w - 210, pts[0][0] - 24)), max(28, min(h - 14, pts[0][1] + 24)))
        cv2.putText(out, hand_lbl, lbl_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.54, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.putText(out, hand_lbl, lbl_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.54, (21, 204, 250), 2, cv2.LINE_AA)

    for cup in sig.cups:
        x1 = max(0, min(w - 1, int(cup.x1 * w)))
        y1 = max(0, min(h - 1, int(cup.y1 * h)))
        x2 = max(0, min(w - 1, int(cup.x2 * w)))
        y2 = max(0, min(h - 1, int(cup.y2 * h)))
        held = bool(getattr(cup, "is_held", False) or (len(sig.cups) == 1 and sig.cup_is_held))
        col = (61, 128, 21) if held else (160, 160, 160)
        cv2.rectangle(out, (x1, y1), (x2, y2), (20, 20, 20), 4 if held else 2)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2 if held else 1)
        lbl = f"HELD CUP {cup.score:.0%}" if held else f"desk cup {cup.score:.0%}"
        cv2.putText(out, lbl, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

    if show_phone:
        for phone in getattr(sig, "phones", []):
            x1 = max(0, min(w - 1, int(phone.x1 * w)))
            y1 = max(0, min(h - 1, int(phone.y1 * h)))
            x2 = max(0, min(w - 1, int(phone.x2 * w)))
            y2 = max(0, min(h - 1, int(phone.y2 * h)))
            held = bool(getattr(phone, "is_held", False) or (len(sig.phones) == 1 and sig.phone_is_held))
            col = (216, 78, 29) if held else (160, 160, 160)
            cv2.rectangle(out, (x1, y1), (x2, y2), (20, 20, 20), 4 if held else 2)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2 if held else 1)
            lbl = f"HELD PHONE {phone.score:.0%}" if held else f"desk phone {phone.score:.0%}"
            cv2.putText(out, lbl, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

    extra_held = getattr(sig, "objects_held", {}) or {}
    for kind, boxes in (getattr(sig, "objects", {}) or {}).items():
        for obj in boxes:
            x1 = max(0, min(w - 1, int(obj.x1 * w)))
            y1 = max(0, min(h - 1, int(obj.y1 * h)))
            x2 = max(0, min(w - 1, int(obj.x2 * w)))
            y2 = max(0, min(h - 1, int(obj.y2 * h)))
            held = bool(getattr(obj, "is_held", False) or (len(boxes) == 1 and extra_held.get(kind, False)))
            col = (61, 128, 21) if held else (160, 160, 160)
            cv2.rectangle(out, (x1, y1), (x2, y2), (20, 20, 20), 4 if held else 2)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2 if held else 1)
            lbl = f"HELD {kind.upper()} {obj.score:.0%}" if held else f"desk {kind} {obj.score:.0%}"
            cv2.putText(out, lbl, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

    g_banner = summarize_debug_gesture_ascii(result)
    if g_banner:
        txt = f"GESTURE: {g_banner}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        bx2, by2 = w - 18, h - 16
        bx1, by1 = max(14, bx2 - tw - 18), max(14, by2 - th - 14)
        cv2.rectangle(out, (bx1 + 3, by1 + 3), (bx2 + 3, by2 + 3), (20, 20, 20), -1)
        cv2.rectangle(out, (bx1, by1), (bx2, by2), (21, 204, 250), -1)
        cv2.rectangle(out, (bx1, by1), (bx2, by2), (20, 20, 20), 2)
        cv2.putText(out, txt, (bx1 + 9, by2 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 2, cv2.LINE_AA)

    return out


ANIMATED_VIDEO_EXTS = frozenset({".mp4", ".webm", ".mov", ".m4v"})
ANIMATED_IMAGE_EXTS = frozenset({".gif", ".webp"})


class AnimatedMedia:
    """Unified static/animated media holder for .jpg/.png/.gif/.webp/.mp4/.webm meme assets."""

    def __init__(self, frames_rgb: list[np.ndarray], durations_sec: list[float]):
        self.frames = frames_rgb
        self.is_animated = len(frames_rgb) > 1
        self._cum_times: list[float] = []
        acc = 0.0
        for d in durations_sec:
            acc += max(0.02, float(d))
            self._cum_times.append(acc)
        self.total_duration = max(acc, 0.04)

    @property
    def first_frame(self) -> np.ndarray:
        return self.frames[0]

    def frame_at(self, now: float | None = None) -> np.ndarray:
        if not self.is_animated:
            return self.frames[0]
        t = (time.monotonic() if now is None else now) % self.total_duration
        for idx, end_t in enumerate(self._cum_times):
            if t < end_t:
                return self.frames[idx]
        return self.frames[-1]

    @classmethod
    def load(cls, path: Path, max_frames: int = 90, max_side: int = 540) -> AnimatedMedia | None:
        if not path.exists():
            return None
        ext = path.suffix.lower()

        if ext in ANIMATED_VIDEO_EXTS:
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                return None
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
                if not (4.0 <= fps <= 120.0):
                    fps = 24.0
                frame_dur = 1.0 / fps
                frames: list[np.ndarray] = []
                durs: list[float] = []
                while len(frames) < max_frames:
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    h, w = bgr.shape[:2]
                    if max(h, w) > max_side:
                        sc = max_side / float(max(h, w))
                        bgr = cv2.resize(bgr, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    durs.append(frame_dur)
                if frames:
                    return cls(frames, durs)
            finally:
                cap.release()
            return None

        if ext in ANIMATED_IMAGE_EXTS:
            try:
                with Image.open(path) as im:
                    n_frames = int(getattr(im, "n_frames", 1) or 1)
                    if n_frames > 1:
                        frames = []
                        durs = []
                        for idx, fr in enumerate(ImageSequence.Iterator(im)):
                            if idx >= max_frames:
                                break
                            dur_ms = float(fr.info.get("duration", im.info.get("duration", 80)) or 80)
                            rgb_pil = fr.convert("RGB")
                            w, h = rgb_pil.size
                            if max(w, h) > max_side:
                                sc = max_side / float(max(w, h))
                                rgb_pil = rgb_pil.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.Resampling.LANCZOS)
                            frames.append(np.asarray(rgb_pil, dtype=np.uint8))
                            durs.append(max(0.025, dur_ms / 1000.0))
                        if frames:
                            return cls(frames, durs)
            except Exception:
                pass

        im_bgr = cv2.imread(str(path))
        if im_bgr is not None:
            return cls([cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)], [1.0])
        try:
            with Image.open(path) as pil_im:
                return cls([np.asarray(pil_im.convert("RGB"), dtype=np.uint8)], [1.0])
        except Exception:
            return None


@dataclass(slots=True)
class _RenderFrame:
    """Resolved camera, meme and status shared by the desktop layouts."""

    cam_rgb: np.ndarray
    result: DetectionResult
    shown_id: str | None
    meme_rgb: np.ndarray | None
    meme_info: dict | None
    idle_rgb: np.ndarray | None
    pop_scale: float
    pop_t: float
    fps_label: str
    status: str
    manual: bool
    calibrated: bool
    det_mode: str
    debug: bool


class MemeRenderer:
    """Renders Direction B Indie Zine / Instant Photo Booth UI (Multi-Pack Desktop GUI & Snapshots)."""

    def __init__(self, base_dir: Path | str | None = None, pack_id: str = DEFAULT_PACK_ID):
        self.base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
        self.fonts = FontManager()
        self._paper_cache: dict[tuple[int, int], Image.Image] = {}
        self._guide_cache: dict[tuple[int, int], Image.Image] = {}
        self._vcam_lock = threading.Lock()
        self._vcam_card_cache: dict[tuple[str, str, int, int], np.ndarray] = {}
        self._vcam_takeover_cache: dict[tuple[str, str, int, int], np.ndarray] = {}
        self._vcam_paper_bgr_cache: dict[tuple[int, int], np.ndarray] = {}
        self._vcam_size: tuple[int, int] | None = None
        self._vcam_last_id: str | None = None
        self._vcam_change_ts: float = 0.0
        self._last_meme_id: str | None = None
        self._meme_change_time: float = 0.0
        self._split_w, self._split_h = 1520, 780
        self._full_w, self._full_h = 1280, 720
        self.pack: PackSpec
        self.pack_id: str
        self.catalog: list[dict] = []
        self.by_id: dict[str, dict] = {}
        self.images: dict[str, np.ndarray] = {}
        self.media: dict[str, AnimatedMedia] = {}
        self.idle_image: np.ndarray | None = None
        self.idle_media: AnimatedMedia | None = None
        self.idle_meta: dict | None = None
        self.set_pack(pack_id)

    def set_pack(self, pack_id: str) -> PackSpec:
        """Hot-switch active pack images, idle card, and cached visual guide."""
        with self._vcam_lock:
            self._set_metadata(pack_id)
            self.images = {}
            self.media = {}
            self.idle_image = None
            self.idle_media = None
            self._last_meme_id = None
            self._vcam_last_id = None
            self._load_images()
            return self.pack

    def refresh_language(self):
        """Refresh labels and the guide without decoding images again."""
        with self._vcam_lock:
            self._set_metadata(self.pack_id)

    def _set_metadata(self, pack_id: str):
        self.pack = load_pack(pack_id, base_dir=self.base_dir)
        self.pack_id = self.pack.id
        self.catalog = list(self.pack.memes)
        self.by_id = {m["id"]: m for m in self.catalog}
        self.idle_meta = self.pack.idle
        self._guide_cache.clear()
        self._vcam_card_cache.clear()
        self._vcam_takeover_cache.clear()

    def _load_images(self):
        for m in self.catalog:
            p = self.base_dir / m["file"]
            med = AnimatedMedia.load(p)
            if med is not None:
                self.media[m["id"]] = med
                self.images[m["id"]] = med.first_frame
        if self.idle_meta and self.idle_meta.get("file"):
            idle_p = self.base_dir / self.idle_meta["file"]
            med = AnimatedMedia.load(idle_p)
            if med is not None:
                self.idle_media = med
                self.idle_image = med.first_frame

    def is_animated(self, meme_id: str | None) -> bool:
        if meme_id is None:
            return bool(self.idle_media and self.idle_media.is_animated)
        med = self.media.get(meme_id)
        return bool(med and med.is_animated)

    def get_meme_rgb(self, meme_id: str | None, now: float | None = None) -> np.ndarray | None:
        if not meme_id:
            return None
        med = self.media.get(meme_id)
        if med is not None:
            return med.frame_at(now)
        return self.images.get(meme_id)

    def get_idle_rgb(self, now: float | None = None) -> np.ndarray | None:
        if self.idle_media is not None:
            return self.idle_media.frame_at(now)
        return self.idle_image

    def _get_halftone_paper(self, w: int, h: int) -> Image.Image:
        key = (w, h)
        if key not in self._paper_cache:
            self._paper_cache[key] = make_halftone_paper(w, h)
        return self._paper_cache[key].copy()

    def _draw_stamp(
        self,
        d: ImageDraw.ImageDraw,
        x: int,
        y: int,
        text: str,
        fg_rgb=COL_INK,
        bg_rgb=COL_SHEET,
        shadow_offset: int = 0,
        size: int = 12,
        bold: bool = True,
        mono: bool = False,
        pad_x: int = 9,
        pad_y: int = 4,
    ) -> int:
        return draw_zine_stamp(
            d,
            self.fonts,
            x,
            y,
            text,
            fg_rgb=fg_rgb,
            bg_rgb=bg_rgb,
            shadow_offset=shadow_offset,
            size=size,
            bold=bold,
            mono=mono,
            pad_x=pad_x,
            pad_y=pad_y,
        )

    def _draw_hotkey_stamp(self, d: ImageDraw.ImageDraw, x: int, y: int, key_txt: str, label_txt: str) -> int:
        kf = self.fonts.get(12, bold=True, mono=True)
        lf = self.fonts.get(12, bold=False)
        kw = max(22, int(d.textlength(key_txt, font=kf)) + 10)
        _draw_zine_box(d, (x, y, x + kw, y + 25), fill_rgb=COL_LEMON, shadow_offset=2, radius=2)
        ktx = x + (kw - int(d.textlength(key_txt, font=kf))) // 2
        d.text((ktx, y + 5), key_txt, font=kf, fill=(*COL_INK, 255))
        d.text((x + kw + 6, y + 5), label_txt, font=lf, fill=(*COL_INK, 255))
        return x + kw + 6 + int(d.textlength(label_txt, font=lf)) + 14

    def _draw_debug_strip(
        self,
        d: ImageDraw.ImageDraw,
        result: DetectionResult,
        x: int,
        y: int,
        calibrated: bool,
        det_mode: str,
    ):
        sig = result.signals
        gest_txt, gest_active = summarize_debug_gestures(result, pack_id=self.pack_id)
        fx = getattr(sig, "face_expr", None)
        emo_txt = f"{fx.top_emotion}:{fx.top_emotion_score:.0%}" if (fx and fx.has_emotion) else "—"
        au_list = fx.active_au_tags()[:4] if (fx and fx.has_au) else []
        au_txt = ",".join(au_list) if au_list else "—"
        row1 = [
            tr("Hands: {}", len(sig.hands)),
            tr("Gesture: {}", gest_txt),
            tr("Cups: {}", len(sig.cups)) + (tr(" (held)") if sig.cup_is_held else ""),
        ]
        if self.pack.uses_phone:
            n_phones = len(getattr(sig, "phones", []))
            row1.append(tr("Phones: {}", n_phones) + (tr(" (held)") if getattr(sig, "phone_is_held", False) else ""))
        extra_objs = getattr(sig, "objects", {}) or {}
        extra_held = getattr(sig, "objects_held", {}) or {}
        for obj_name in getattr(self.pack, "yolo_objects", ()):
            if obj_name in ("cup", "phone"):
                continue
            boxes = extra_objs.get(obj_name, [])
            if boxes:
                row1.append(f"{obj_name}: {len(boxes)}" + (tr(" (held)") if extra_held.get(obj_name, False) else ""))
        row1.append(tr("Raw: {} ({:.0%})", result.raw_meme_id or '—', result.confidence))
        row2 = [
            tr("Emotion: {}", emo_txt) + (tr(" [speaking]") if getattr(sig, "is_talking", False) else ""),
            f"AU: {au_txt}",
            f"{tr(ENGINE_LABELS.get(det_mode, det_mode))} | {tr('Calibrated') if calibrated else tr('Uncalibrated')}",
        ]
        cx = x
        for index, txt in enumerate(row1):
            bg_c = COL_LEMON if index == 1 and gest_active else COL_SHEET
            cx = self._draw_stamp(
                d, cx, y, txt, fg_rgb=COL_INK, bg_rgb=bg_c, shadow_offset=2, size=11, bold=True, mono=True, pad_x=7, pad_y=3
            ) + 8
        cx = x
        for txt in row2:
            cx = self._draw_stamp(
                d, cx, y + 28, txt, fg_rgb=COL_INK, bg_rgb=COL_LEMON if txt.startswith("AU:") and au_list else COL_SHEET, shadow_offset=2, size=11, bold=True, mono=True, pad_x=7, pad_y=3
            ) + 8

    def _get_visual_guide(self, w: int, h: int) -> Image.Image:
        key = (w, h)
        if key in self._guide_cache:
            return self._guide_cache[key]

        ov = self._get_halftone_paper(w, h)
        d = ImageDraw.Draw(ov)

        total = len(self.catalog)
        nx_g = self._draw_stamp(
            d, 24, 18, self.pack.name, fg_rgb=COL_INK, bg_rgb=COL_LEMON, shadow_offset=3, size=17, bold=True, pad_x=13, pad_y=5
        )
        d.text(
            (nx_g + 16, 26),
            tr("{} — G close · K switch packs · L language", self.pack.description),
            font=self.fonts.get(14, True),
            fill=(*COL_MUTED, 255),
        )
        d.line([(24, 60), (w - 24, 60)], fill=(*COL_INK, 255), width=2)

        cols = 7 if total > 18 else (6 if total > 15 else 5)
        rows = (total + cols - 1) // cols
        pad_x, pad_y = 24, 72
        gap_x, gap_y = 12, 12
        cw = (w - 2 * pad_x - (cols - 1) * gap_x) // cols
        ch = (h - pad_y - 24 - (rows - 1) * gap_y) // rows

        for idx, m in enumerate(self.catalog[: cols * rows]):
            r, c = divmod(idx, cols)
            x1 = pad_x + c * (cw + gap_x)
            y1 = pad_y + r * (ch + gap_y)
            x2, y2 = x1 + cw, y1 + ch

            is_face = m["id"] in self.pack.face_meme_ids
            _draw_zine_box(
                d,
                (x1, y1, x2, y2),
                fill_rgb=COL_SHEET,
                shadow_rgb=COL_COBALT if is_face else COL_INK,
                shadow_offset=3,
                radius=3,
            )

            thumb_h = max(72, ch - 76)
            tw, th = cw - 16, thumb_h
            rgb = self.images.get(m["id"])
            if rgb is not None:
                fit = _fit_contain_rgb(rgb, tw, th, bg_rgb=COL_INK)
                ov.paste(Image.fromarray(fit, mode="RGB").convert("RGBA"), (x1 + 8, y1 + 8))
                d.rectangle((x1 + 8, y1 + 8, x1 + 8 + tw, y1 + 8 + th), outline=(*COL_INK, 255), width=2)

            self._draw_stamp(
                d, x1 + 13, y1 + 13, f"#{idx + 1:02d}",
                fg_rgb=COL_INK if is_face else (255, 255, 255),
                bg_rgb=COL_LEMON if is_face else COL_COBALT,
                size=10, bold=True, mono=True, pad_x=5, pad_y=2,
            )

            ty = y1 + 13 + thumb_h
            tf = self.fonts.get(13, True)
            title_fit = _wrap_text(d, m["name"], tf, cw - 18, max_lines=1)
            d.text((x1 + 9, ty), title_fit[0] if title_fit else m["name"], font=tf, fill=(*COL_INK, 255))
            pf = self.fonts.get(11, False)
            for li, line in enumerate(_wrap_text(d, m["pose"], pf, cw - 18, max_lines=2)):
                d.text((x1 + 9, ty + 18 + li * 15), line, font=pf, fill=(*COL_MUTED, 255))

        self._guide_cache[key] = ov
        return ov

    def render(
        self,
        cam_bgr: np.ndarray,
        result: DetectionResult,
        mode: str = "split",
        debug: bool = False,
        show_guide: bool = False,
        manual_meme_id: str | None = None,
        status_toast: str = "",
        calibrated: bool = False,
        det_mode: str = "hybrid",
        face_expressions: bool = True,
        trained_counts: dict[str, int] | None = None,
        train_overlay: dict | None = None,
        banner_overlay: dict | None = None,
        auto_capture: bool = False,
        countdown: int | None = None,
        strip_overlay: dict | None = None,
        two_people: bool = False,
        now: float | None = None,
        camera_fps: float | None = None,
        auto_capture_delay: int = 3,
    ) -> np.ndarray:
        trained_counts = trained_counts or {}
        fps_label = f"AI {result.fps:.0f} fps [I]"
        if debug and camera_fps is not None:
            fps_label = f"CAM {camera_fps:.0f} · {fps_label}"
        cam_work = draw_debug_on_cam(cam_bgr, result, show_phone=self.pack.uses_phone) if debug else cam_bgr
        cam_rgb = cv2.cvtColor(cam_work, cv2.COLOR_BGR2RGB)

        shown_id = manual_meme_id or result.active_meme_id
        if train_overlay is not None:
            shown_id = train_overlay.get("target_id") if train_overlay.get("target_id") in self.images else None

        now = time.monotonic() if now is None else now
        if shown_id != self._last_meme_id:
            self._last_meme_id = shown_id
            self._meme_change_time = now
        pop_t = min(1.0, (now - self._meme_change_time) / 0.16)
        pop_scale = 0.94 + 0.06 * (1.0 - (1.0 - pop_t) ** 3)

        meme_rgb = self.get_meme_rgb(shown_id, now=now) if shown_id else None
        meme_info = self.by_id.get(shown_id) if shown_id else None
        idle_rgb = self.get_idle_rgb(now=now)
        frame = _RenderFrame(
            cam_rgb=cam_rgb, result=result, shown_id=shown_id, meme_rgb=meme_rgb, meme_info=meme_info,
            idle_rgb=idle_rgb, pop_scale=pop_scale, pop_t=pop_t, fps_label=fps_label,
            status=status_toast or result.reason, manual=bool(manual_meme_id),
            calibrated=calibrated, det_mode=det_mode, debug=debug,
        )
        if mode == "split":
            canvas = self._render_split(
                frame, face_expressions, train_overlay, trained_counts, banner_overlay,
                two_people, auto_capture_delay, now,
            )
        else:
            canvas = self._render_full(frame, mode)

        self._draw_capture_status(canvas, strip_overlay, auto_capture, countdown, auto_capture_delay)
        if banner_overlay is not None:
            self._draw_training_banner(canvas, banner_overlay)
        if show_guide:
            guide = self._get_visual_guide(*canvas.size)
            canvas = Image.alpha_composite(canvas, guide)

        return cv2.cvtColor(np.asarray(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)

    def _render_split(
        self, frame: _RenderFrame, face_expressions, train_overlay, trained_counts,
        banner_overlay, two_people, auto_capture_delay, now,
    ) -> Image.Image:
        canvas = self._get_halftone_paper(self._split_w, self._split_h)
        d = ImageDraw.Draw(canvas)
        self._draw_split_header(d, frame, banner_overlay, face_expressions)
        vx1, vy1, vx2, vy2 = self._draw_split_camera(canvas, d, frame, banner_overlay)
        self._draw_split_card(canvas, d, frame, train_overlay, trained_counts)
        if two_people and not (frame.manual or train_overlay):
            sec_id = getattr(frame.result, "secondary_meme_id", None)
            sec_rgb = self.get_meme_rgb(sec_id, now=now) if sec_id else None
            sec_info = self.by_id.get(sec_id) if sec_id else None
            if sec_rgb is not None and sec_info is not None:
                p2_w, p2_h = 186, 178
                px2 = vx2 - 12
                px1 = px2 - p2_w
                py2 = vy2 - 12
                py1 = py2 - p2_h
                _draw_zine_box(d, (px1, py1, px2, py2), fill_rgb=COL_SHEET, shadow_rgb=COL_LEMON, shadow_offset=4, radius=3)
                p2_fit = _fit_contain_rgb(sec_rgb, p2_w - 16, p2_h - 42, bg_rgb=COL_INK)
                canvas.paste(Image.fromarray(p2_fit, mode="RGB").convert("RGBA"), (px1 + 8, py1 + 8))
                d.rectangle((px1 + 8, py1 + 8, px2 - 8, py2 - 34), outline=(*COL_INK, 255), width=2)
                d.text((px1 + 10, py2 - 26), f"P2: {sec_info['name'][:18]}", font=self.fonts.get(11, True), fill=(*COL_INK, 255))

        self._draw_hotkeys(canvas, d, auto_capture_delay)
        if frame.debug:
            self._draw_debug_strip(d, frame.result, vx1 + 12, vy1 + 12, frame.calibrated, frame.det_mode)
        return canvas

    def _draw_split_header(self, d, frame: _RenderFrame, banner_overlay, face_expressions):
        cam_h, cam_w = frame.cam_rgb.shape[:2]
        # --- Top Zine Stamp Bar ---
        brand_w = max(172, int(d.textlength(self.pack.brand_name, font=self.fonts.get(18, True))) + 46)
        bx1, by1, bx2, by2 = 24, 14, 24 + brand_w, 50
        _draw_zine_box(d, (bx1, by1, bx2, by2), fill_rgb=COL_LEMON, shadow_offset=3, radius=3)
        dot_col = COL_REC if (frame.shown_id or banner_overlay) else COL_SHEET
        d.ellipse((bx1 + 12, by1 + 12, bx1 + 24, by1 + 24), fill=(*dot_col, 255), outline=(*COL_INK, 255), width=2)
        d.text((bx1 + 32, by1 + 6), self.pack.brand_name, font=self.fonts.get(18, True), fill=(*COL_INK, 255))

        nx = self._draw_stamp(
            d, bx2 + 12, 18, f"{self.pack.short_name} [K]", fg_rgb=(255, 255, 255), bg_rgb=COL_COBALT, shadow_offset=2, size=12, bold=True
        )
        nx = self._draw_stamp(d, nx + 10, 18, f"{cam_w}×{cam_h} [R]", fg_rgb=COL_INK, bg_rgb=COL_SHEET, shadow_offset=2, size=12, mono=True)
        nx = self._draw_stamp(d, nx + 10, 18, frame.fps_label, fg_rgb=COL_INK, bg_rgb=COL_SHEET, shadow_offset=2, size=12, mono=True)
        nx = self._draw_stamp(
            d, nx + 10, 18, tr(ENGINE_LABELS.get(frame.det_mode, frame.det_mode)), fg_rgb=COL_INK, bg_rgb=COL_LEMON, shadow_offset=2, size=12, bold=True
        )
        self._draw_stamp(
            d, nx + 10, 18, tr("Expressions: ON [F]") if face_expressions else tr("Expressions: OFF [F]"),
            fg_rgb=(255, 255, 255) if face_expressions else COL_MUTED,
            bg_rgb=COL_COBALT if face_expressions else COL_SHEET,
            shadow_offset=2, size=12, bold=True,
        )

        cal_txt = tr("Calibrated") if frame.calibrated else tr("Calibrate [B]")
        cal_bg = COL_OK if frame.calibrated else COL_LEMON
        cal_fg = (255, 255, 255) if frame.calibrated else COL_INK
        cw_cal = int(d.textlength(cal_txt, font=self.fonts.get(12, True))) + 20
        self._draw_stamp(d, self._split_w - 24 - cw_cal, 18, cal_txt, fg_rgb=cal_fg, bg_rgb=cal_bg, shadow_offset=2, size=12, bold=True)

        d.line([(24, 62), (self._split_w - 24, 62)], fill=(*COL_INK, 255), width=2)

    def _draw_split_camera(self, canvas, d, frame: _RenderFrame, banner_overlay):
        cam_h, cam_w = frame.cam_rgb.shape[:2]
        lx1, ly1, lx2, ly2 = 24, 76, 924, 704
        _draw_zine_box(
            d,
            (lx1, ly1, lx2, ly2),
            fill_rgb=COL_SHEET,
            shadow_rgb=COL_COBALT if frame.shown_id else COL_INK,
            shadow_offset=5,
            radius=3,
        )

        nx_l = self._draw_stamp(d, lx1 + 14, ly1 + 11, tr("Live"), fg_rgb=(255, 255, 255), bg_rgb=COL_COBALT, size=12, bold=True, pad_x=9, pad_y=3)
        d.text((nx_l + 10, ly1 + 14), f"{cam_w}×{cam_h}", font=self.fonts.get(12, True, mono=True), fill=(*COL_MUTED, 255))

        idle_tally = tr("Default · {}", self.idle_meta['name']) if self.idle_meta else tr("Waiting for a pose")
        tally_str = tr("Previewing") if frame.manual else (tr("Pose locked") if frame.shown_id else idle_tally)
        tw_tag = int(d.textlength(tally_str, font=self.fonts.get(11, True, mono=True))) + 18
        self._draw_stamp(
            d,
            lx2 - 14 - tw_tag,
            ly1 + 11,
            tally_str,
            fg_rgb=(255, 255, 255) if frame.shown_id else COL_INK,
            bg_rgb=COL_REC if frame.shown_id else COL_PAPER,
            size=11,
            bold=True,
            mono=True,
            pad_x=9,
            pad_y=3,
        )

        # Camera cavity
        vx1, vy1, vx2, vy2 = lx1 + 14, ly1 + 46, lx2 - 14, ly2 - 62
        vw, vh = vx2 - vx1, vy2 - vy1
        cam_fit = _fit_contain_rgb(frame.cam_rgb, vw, vh, bg_rgb=COL_INK)
        canvas.paste(Image.fromarray(cam_fit, mode="RGB").convert("RGBA"), (vx1, vy1))
        d.rectangle((vx1, vy1, vx2, vy2), outline=(*COL_INK, 255), width=2)

        # First-Run Calibration Prompt stamp at bottom of webcam frame (Desktop GUI)
        if (not frame.calibrated) and (banner_overlay is None):
            self._draw_stamp(
                d,
                vx1 + 12,
                vy2 - 38,
                tr("First time? Sit naturally and press [B] to calibrate for 2s"),
                fg_rgb=COL_INK,
                bg_rgb=COL_LEMON,
                shadow_offset=3,
                size=12,
                bold=True,
                pad_x=10,
                pad_y=4,
            )

        # Bottom status + sharp rectangular hold meter
        s_col = COL_REC if frame.shown_id else COL_PAPER
        d.ellipse((lx1 + 16, ly2 - 47, lx1 + 26, ly2 - 37), fill=(*s_col, 255), outline=(*COL_INK, 255), width=2)
        status_line = frame.status
        d.text((lx1 + 36, ly2 - 51), status_line[:72], font=self.fonts.get(14, True), fill=(*COL_INK, 255))

        d.rectangle((lx1 + 14, ly2 - 22, lx2 - 14, ly2 - 12), fill=(*COL_PAPER, 255), outline=(*COL_INK, 255), width=2)
        if frame.result.hold_progress > 0.0 and (frame.shown_id or frame.result.raw_meme_id):
            pw = int((lx2 - lx1 - 32) * min(1.0, frame.result.hold_progress))
            if pw > 2:
                d.rectangle((lx1 + 16, ly2 - 20, lx1 + 16 + pw, ly2 - 14), fill=(*COL_REC, 255))
        return vx1, vy1, vx2, vy2

    def _draw_split_card(self, canvas, d, frame: _RenderFrame, train_overlay, trained_counts):
        meme_rgb, meme_info, idle_rgb = frame.meme_rgb, frame.meme_info, frame.idle_rgb
        rx1, ry1, rx2, ry2 = 948, 76, 1492, 704
        rw = rx2 - rx1
        _draw_zine_box(
            d,
            (rx1, ry1, rx2, ry2),
            fill_rgb=COL_SHEET,
            shadow_rgb=COL_COBALT if (frame.shown_id or train_overlay) else COL_INK,
            shadow_offset=6 if (frame.shown_id or train_overlay) else 5,
            radius=3,
        )

        if meme_rgb is not None and meme_info is not None:
            if train_overlay is not None:
                src_txt, src_bg = tr("Teach a pose"), COL_OK
            elif frame.manual:
                src_txt, src_bg = tr("Preview"), COL_REC
            elif frame.result.source == "personal":
                src_txt, src_bg = tr("Personal model"), COL_OK
            else:
                src_txt, src_bg = tr("Auto detection"), COL_COBALT

            nx_r = self._draw_stamp(d, rx1 + 16, ry1 + 14, src_txt, fg_rgb=(255, 255, 255), bg_rgb=src_bg, size=12, bold=True)
            if not frame.manual and train_overlay is None:
                self._draw_stamp(d, nx_r + 8, ry1 + 14, f"{frame.result.confidence:.0%}", fg_rgb=COL_INK, bg_rgb=COL_SHEET, size=12, mono=True)

            fx1, fy1, fx2, fy2 = rx1 + 16, ry1 + 52, rx2 - 16, ry2 - 102
            fw, fh = fx2 - fx1, fy2 - fy1
            d.rectangle((fx1, fy1, fx2, fy2), fill=(*COL_INK, 255), outline=(*COL_INK, 255), width=2)
            mw, mh = max(60, int((fw - 16) * frame.pop_scale)), max(60, int((fh - 16) * frame.pop_scale))
            m_fit = _fit_contain_rgb(meme_rgb, mw, mh, bg_rgb=COL_INK)
            mx = fx1 + (fw - mw) // 2
            my = fy1 + (fh - mh) // 2
            canvas.paste(Image.fromarray(m_fit, mode="RGB").convert("RGBA"), (mx, my))

            d.line([(rx1 + 16, ry2 - 88), (rx2 - 16, ry2 - 88)], fill=(*COL_INK, 255), width=2)
            d.text((rx1 + 16, ry2 - 78), meme_info["name"], font=self.fonts.get(18, True), fill=(*COL_INK, 255))
            cat_w = int(d.textlength(meme_info["category"], font=self.fonts.get(11, True))) + 14
            self._draw_stamp(d, rx2 - 16 - cat_w, ry2 - 79, meme_info["category"], fg_rgb=COL_COBALT, bg_rgb=COL_PAPER, size=11, bold=True, pad_x=7, pad_y=3)
            if train_overlay is not None:
                cnt = trained_counts.get(meme_info["id"], 0)
                d.text((rx1 + 16, ry2 - 48), tr("Samples: {}  |  SPACE record 2s · [ / ] select · X clear · T done", cnt), font=self.fonts.get(13, True), fill=(*COL_OK, 255))
            else:
                pf = self.fonts.get(13, False)
                for li, line in enumerate(_wrap_text(d, meme_info["pose"], pf, rw - 32, max_lines=2)):
                    d.text((rx1 + 16, ry2 - 48 + li * 18), line, font=pf, fill=(*COL_MUTED, 255))
        elif train_overlay is not None and train_overlay.get("target_id") == "neutral":
            n_cnt = trained_counts.get("neutral", 0)
            self._draw_stamp(d, rx1 + 16, ry1 + 14, tr("Teach neutral posture"), fg_rgb=(255, 255, 255), bg_rgb=COL_OK, size=12, bold=True)
            d.text((rx1 + 20, ry1 + 88), tr("Neutral posture ({} samples)", n_cnt), font=self.fonts.get(19, True), fill=(*COL_INK, 255))
            d.text((rx1 + 20, ry1 + 126), tr("Sit normally, talk or look at the screen"), font=self.fonts.get(14, False), fill=(*COL_MUTED, 255))
            d.text((rx1 + 20, ry1 + 150), tr("so the model learns when to stay idle."), font=self.fonts.get(14, False), fill=(*COL_MUTED, 255))
            d.text((rx1 + 20, ry2 - 46), tr("SPACE record 2s  |  [ / ] select  |  X clear  |  T exit"), font=self.fonts.get(13, True), fill=(*COL_INK, 255))
        elif idle_rgb is not None and self.idle_meta is not None:
            self._draw_stamp(d, rx1 + 16, ry1 + 14, tr("Default · Ready"), fg_rgb=COL_INK, bg_rgb=COL_PAPER, size=12, bold=True)
            fx1, fy1, fx2, fy2 = rx1 + 16, ry1 + 52, rx2 - 16, ry2 - 102
            fw, fh = fx2 - fx1, fy2 - fy1
            d.rectangle((fx1, fy1, fx2, fy2), fill=(*COL_INK, 255), outline=(*COL_INK, 255), width=2)
            i_fit = _fit_contain_rgb(idle_rgb, fw - 12, fh - 12, bg_rgb=COL_INK)
            canvas.paste(Image.fromarray(i_fit, mode="RGB").convert("RGBA"), (fx1 + 6, fy1 + 6))

            d.line([(rx1 + 16, ry2 - 88), (rx2 - 16, ry2 - 88)], fill=(*COL_INK, 255), width=2)
            d.text((rx1 + 16, ry2 - 78), self.idle_meta["name"], font=self.fonts.get(18, True), fill=(*COL_INK, 255))
            cat_lbl = self.idle_meta.get("category", tr("Default"))
            cat_w = int(d.textlength(cat_lbl, font=self.fonts.get(11, True))) + 14
            self._draw_stamp(d, rx2 - 16 - cat_w, ry2 - 79, cat_lbl, fg_rgb=COL_MUTED, bg_rgb=COL_PAPER, size=11, bold=True, pad_x=7, pad_y=3)
            pf = self.fonts.get(13, False)
            for li, line in enumerate(_wrap_text(d, self.idle_meta.get("pose", ""), pf, rw - 32, max_lines=2)):
                d.text((rx1 + 16, ry2 - 48 + li * 18), line, font=pf, fill=(*COL_MUTED, 255))
        else:
            self._draw_stamp(d, rx1 + 16, ry1 + 14, tr("Ready"), fg_rgb=COL_INK, bg_rgb=COL_PAPER, size=12, bold=True)
            fx1, fy1, fx2, fy2 = rx1 + 16, ry1 + 52, rx2 - 16, ry2 - 96
            d.rectangle((fx1, fy1, fx2, fy2), fill=(*COL_PAPER, 255))
            _draw_dashed_rect(d, (fx1, fy1, fx2, fy2))

            self._draw_stamp(d, fx1 + 24, fy1 + 26, tr("Instant print"), fg_rgb=COL_INK, bg_rgb=COL_LEMON, size=12, bold=True)
            d.text((fx1 + 24, fy1 + 66), tr("No meme yet"), font=self.fonts.get(20, True), fill=(*COL_INK, 255))
            d.text((fx1 + 24, fy1 + 98), tr("Raise a hand, strike a pose or hold up a cup."), font=self.fonts.get(14, False), fill=(*COL_MUTED, 255))
            d.text((fx1 + 24, fy1 + 119), tr("Hold still for about 0.3 seconds to print a meme."), font=self.fonts.get(14, False), fill=(*COL_MUTED, 255))

            cues = [
                ("Absolute Cinema", tr("Raise both hands to shoulder height")),
                ("Thinking Monkey", tr("Touch the corner of your mouth")),
                ("Thumbs Up Cat", tr("Point your thumb up")),
                ("Peace Out", tr("Make a V sign")),
                ("Hide the Pain Harold", tr("Hold up a cup")),
            ]
            cy_c = fy1 + 168
            d.line([(fx1 + 24, cy_c - 12), (fx2 - 24, cy_c - 12)], fill=(*COL_INK, 255), width=2)
            for title_c, desc_c in cues:
                d.text((fx1 + 24, cy_c), title_c, font=self.fonts.get(13, True), fill=(*COL_INK, 255))
                dw = int(d.textlength(desc_c, font=self.fonts.get(13, False)))
                d.text((fx2 - 24 - dw, cy_c), desc_c, font=self.fonts.get(13, False), fill=(*COL_MUTED, 255))
                cy_c += 34

            d.text((rx1 + 16, ry2 - 74), tr("G view {} memes · K switch packs", len(self.catalog)), font=self.fonts.get(14, True), fill=(*COL_INK, 255))
            d.text((rx1 + 16, ry2 - 48), tr("F toggle expressions · Web: python3 run.py"), font=self.fonts.get(13, False), fill=(*COL_MUTED, 255))

    def _draw_hotkeys(self, canvas, d, auto_capture_delay):
        d.line([(24, 722), (self._split_w - 24, 722)], fill=(*COL_INK, 255), width=2)
        kx = 24
        for k_str, desc in [
            ("K", tr("Pack")),
            ("M", tr("Layout")),
            ("F", tr("Face")),
            ("C", "Cam"),
            ("R", tr("Res")),
            ("G", f"{len(self.catalog)}"),
            ("T", tr("Teach")),
            ("B", tr("Calib")),
            ("P", tr("Engine")),
            ("L", "EN/VI"),
            ("D", "Debug"),
            ("V", tr("VCam")),
            ("4", tr("4-cut")),
            ("2", "2P"),
            ("A", tr("Auto")),
            ("Y", f"{auto_capture_delay}s"),
            ("S", tr("Snap")),
            ("Q", tr("Quit")),
        ]:
            if kx > self._split_w - 72:
                break
            kx = self._draw_hotkey_stamp(d, kx, 736, k_str, desc)

    def _render_full(self, frame: _RenderFrame, mode: str) -> Image.Image:
        overlay = mode == "overlay"
        if not overlay and frame.meme_rgb is not None and frame.meme_info is not None:
            canvas = self._render_takeover(frame)
        else:
            canvas = self._render_camera_background(frame, mode)
            if overlay:
                self._draw_overlay_card(canvas, frame)

        d = ImageDraw.Draw(canvas)
        x, y, shadow = (20, 46, 3) if overlay else (26, 42, 2)
        self._draw_stamp(
            d, x, self._full_h - y,
            tr("{}  |  K Pack · L Language · M Layout · C Camera · F Face · R Resolution · G {} memes · D Debug · Q Quit", frame.status, len(self.catalog)),
            fg_rgb=COL_INK, bg_rgb=COL_SHEET, shadow_offset=shadow, size=12, bold=True,
        )
        if frame.debug:
            self._draw_debug_strip(d, frame.result, x, 62 if overlay else 66, frame.calibrated, frame.det_mode)
        return canvas

    def _render_camera_background(self, frame: _RenderFrame, mode: str) -> Image.Image:
        cam_h, cam_w = frame.cam_rgb.shape[:2]
        canvas = Image.fromarray(_fit_cam_rgb(frame.cam_rgb, self._full_w, self._full_h), mode="RGB").convert("RGBA")
        d = ImageDraw.Draw(canvas)

        nx_o = self._draw_stamp(d, 20, 18, self.pack.brand_name, fg_rgb=COL_INK, bg_rgb=COL_LEMON, shadow_offset=3, size=14, bold=True)
        self._draw_stamp(
            d, nx_o + 10, 18, f"{self.pack.short_name} | {tr(MODE_LABELS[mode])} | {cam_w}×{cam_h} | {frame.fps_label}",
            fg_rgb=COL_INK, bg_rgb=COL_SHEET, shadow_offset=3, size=13, mono=True,
        )
        return canvas

    def _draw_overlay_card(self, canvas, frame: _RenderFrame):
        d = ImageDraw.Draw(canvas)
        meme_rgb, meme_info, idle_rgb = frame.meme_rgb, frame.meme_info, frame.idle_rgb
        card_rgb = meme_rgb if meme_rgb is not None else idle_rgb
        card_title = meme_info["name"] if meme_info is not None else (self.idle_meta["name"] if self.idle_meta else "")
        if card_rgb is not None:
            sc_c = frame.pop_scale if meme_rgb is not None else 1.0
            cw_card, ch_card = int(360 * sc_c), int(340 * sc_c)
            cx2, cy1 = self._full_w - 24, 22
            cx1, cy2 = cx2 - cw_card, cy1 + ch_card
            _draw_zine_box(d, (cx1, cy1, cx2, cy2), fill_rgb=COL_SHEET, shadow_rgb=COL_COBALT if meme_rgb is not None else COL_INK, shadow_offset=6, radius=3)
            mw, mh = cw_card - 24, ch_card - 66
            m_fit = _fit_contain_rgb(card_rgb, mw, mh, bg_rgb=COL_INK)
            canvas.paste(Image.fromarray(m_fit, mode="RGB").convert("RGBA"), (cx1 + 12, cy1 + 12))
            d.rectangle((cx1 + 12, cy1 + 12, cx1 + 12 + mw, cy1 + 12 + mh), outline=(*COL_INK, 255), width=2)
            d.text((cx1 + 14, cy2 - 42), card_title, font=self.fonts.get(16, True), fill=(*COL_INK, 255))

    def _render_takeover(self, frame: _RenderFrame) -> Image.Image:
        meme_rgb, meme_info = frame.meme_rgb, frame.meme_info
        canvas = self._get_halftone_paper(self._full_w, self._full_h)
        d = ImageDraw.Draw(canvas)
        self._draw_stamp(d, 26, 16, meme_info["name"], fg_rgb=COL_INK, bg_rgb=COL_LEMON, shadow_offset=3, size=16, bold=True)
        fx1, fy1, fx2, fy2 = 26, 58, self._full_w - 26, self._full_h - 54
        _draw_zine_box(d, (fx1, fy1, fx2, fy2), fill_rgb=COL_INK, shadow_rgb=COL_COBALT, shadow_offset=6, radius=3)
        m_fit = _fit_contain_rgb(meme_rgb, fx2 - fx1 - 4, fy2 - fy1 - 4, bg_rgb=COL_INK)
        canvas.paste(Image.fromarray(m_fit, mode="RGB").convert("RGBA"), (fx1 + 2, fy1 + 2))

        pw, ph = 284, 160
        px1, py1 = 44, fy2 - ph - 18
        _draw_zine_box(d, (px1 - 6, py1 - 6, px1 + pw + 6, py1 + ph + 6), fill_rgb=COL_SHEET, shadow_offset=4, radius=3)
        pip = _fit_cam_rgb(frame.cam_rgb, pw, ph)
        canvas.paste(Image.fromarray(pip, mode="RGB").convert("RGBA"), (px1, py1))
        d.rectangle((px1, py1, px1 + pw, py1 + ph), outline=(*COL_INK, 255), width=2)
        return canvas

    def _draw_capture_status(self, canvas, strip_overlay, auto_capture, countdown, auto_capture_delay):
        if strip_overlay and strip_overlay.get("active"):
            d = ImageDraw.Draw(canvas)
            s_idx = strip_overlay.get("shot_index", 1)
            s_tot = strip_overlay.get("total_shots", 4)
            s_cd = strip_overlay.get("countdown", 0)
            s_flash = bool(strip_overlay.get("flash", False))
            if s_flash:
                cw_f, ch_f = canvas.size
                d.rectangle((6, 6, cw_f - 7, ch_f - 7), outline=(*COL_LEMON, 255), width=12)
                s_lbl = tr("4-CUT · Shot {}/{} · SNAP!", s_idx, s_tot)
            else:
                s_lbl = tr("4-CUT · Shot {}/{} · {}s", s_idx, s_tot, max(1, int(s_cd)))
            self._draw_stamp(
                d, 42, 260, s_lbl, fg_rgb=COL_INK, bg_rgb=COL_LEMON,
                shadow_offset=4, size=22, bold=True, pad_x=14, pad_y=8,
            )
        elif auto_capture:
            d = ImageDraw.Draw(canvas)
            # Keep the timer away from the face, telemetry and training prompts.
            label = tr("Photo in {}s", countdown) if countdown else tr("Auto capture {}s", auto_capture_delay)
            self._draw_stamp(
                d, 42, 310, label, fg_rgb=COL_INK, bg_rgb=COL_LEMON,
                shadow_offset=3, size=22 if countdown else 13, bold=True,
            )

    def _draw_training_banner(self, canvas, banner_overlay):
        cw_c, _ = canvas.size
        bx1, by1, bx2, by2 = 64, 128, min(880, cw_c - 64), 232
        is_rec = banner_overlay.get("phase") == "recording"
        accent = COL_REC if is_rec else COL_LEMON
        d = ImageDraw.Draw(canvas)
        _draw_zine_box(d, (bx1, by1, bx2, by2), fill_rgb=COL_SHEET, shadow_rgb=accent, shadow_offset=6, radius=3)
        d.ellipse((bx1 + 18, by1 + 21, bx1 + 28, by1 + 31), fill=(*accent, 255), outline=(*COL_INK, 255), width=2)
        d.text((bx1 + 38, by1 + 15), banner_overlay.get("title", ""), font=self.fonts.get(17, True), fill=(*COL_INK, 255))
        d.text((bx1 + 18, by1 + 48), banner_overlay.get("subtitle", ""), font=self.fonts.get(14, False), fill=(*COL_MUTED, 255))
        prog = float(np.clip(banner_overlay.get("progress", 0.0), 0.0, 1.0))
        d.rectangle((bx1 + 18, by2 - 22, bx2 - 18, by2 - 12), fill=(*COL_PAPER, 255), outline=(*COL_INK, 255), width=2)
        pw = int((bx2 - bx1 - 40) * prog)
        if pw > 2:
            d.rectangle((bx1 + 20, by2 - 20, bx1 + 20 + pw, by2 - 14), fill=(*accent, 255))

    def _get_vcam_paper_bgr(self, w: int, h: int) -> np.ndarray:
        key = (w, h)
        if key not in self._vcam_paper_bgr_cache:
            # BGR for COL_PAPER (244, 239, 226) and COL_DOT (199, 194, 181)
            arr = np.full((h, w, 3), (COL_PAPER[2], COL_PAPER[1], COL_PAPER[0]), dtype=np.uint8)
            arr[8::16, 8::16] = (COL_DOT[2], COL_DOT[1], COL_DOT[0])
            self._vcam_paper_bgr_cache[key] = arr
        return self._vcam_paper_bgr_cache[key].copy()

    def _get_vcam_card_bgr(
        self,
        meme_id: str | None,
        card_w: int,
        card_h: int,
        now: float | None = None,
        badge_prefix: str = "",
    ) -> np.ndarray | None:
        """Build & cache a crisp Zine Polaroid BGR card (full UTF-8 typography, < 0.1 ms on cache hit)."""
        animated = self.is_animated(meme_id)
        cache_id = f"{badge_prefix}{meme_id or '__idle__'}"
        key = (self.pack_id, cache_id, card_w, card_h)
        if not animated:
            cached = self._vcam_card_cache.get(key)
            if cached is not None:
                return cached

        if meme_id is not None:
            img_rgb = self.get_meme_rgb(meme_id, now=now)
            meta = self.by_id.get(meme_id)
            if img_rgb is None or meta is None:
                return None
            title = f"{badge_prefix}{meta.get('name', meme_id)}"
            cat = meta.get("category", "")
        elif self.idle_image is not None and self.idle_meta is not None:
            img_rgb = self.get_idle_rgb(now=now)
            title = self.idle_meta.get("name", tr("Default"))
            cat = self.idle_meta.get("category", tr("Default"))
        else:
            img_rgb = None
            title = tr("Strike a pose")
            cat = tr("Ready")

        card = Image.new("RGBA", (card_w, card_h), (*COL_SHEET, 255))
        d = ImageDraw.Draw(card)
        # Scale with the shorter output edge, leaving room on narrow overlay cards.
        scale = max(0.65, min(min(self._vcam_size or (1280, 720)) / 720, card_w / 280, card_h / 260))

        def px(value: int) -> int:
            return max(1, round(value * scale))

        wide = card_w >= px(460)
        pad = px(12)
        foot_h = px(56 if wide else 48)
        mw, mh = card_w - pad * 2, card_h - pad - foot_h - px(6)

        if img_rgb is not None:
            m_fit = _fit_contain_rgb(img_rgb, mw, mh, bg_rgb=COL_INK)
            card.paste(Image.fromarray(m_fit, mode="RGB").convert("RGBA"), (pad, pad))
            d.rectangle((pad, pad, pad + mw - 1, pad + mh - 1), outline=(*COL_INK, 255), width=2)
        else:
            d.rectangle((pad, pad, pad + mw - 1, pad + mh - 1), fill=(*COL_PAPER, 255))
            _draw_dashed_rect(d, (pad, pad, pad + mw - 1, pad + mh - 1))
            x = pad + px(20)
            self._draw_stamp(d, x, pad + px(24), tr("Instant print"), fg_rgb=COL_INK, bg_rgb=COL_LEMON,
                             size=px(13), pad_x=px(9), pad_y=px(4))
            d.text((x, pad + px(64)), tr("No meme yet"), font=self.fonts.get(px(24), True), fill=(*COL_INK, 255))
            hint_font = self.fonts.get(px(16))
            hint = tr("Raise a hand, strike a pose or hold up a cup.")
            for row, line in enumerate(_wrap_text(d, hint, hint_font, mw - px(40), max_lines=3)):
                d.text((x, pad + px(102 + row * 22)), line, font=hint_font, fill=(*COL_MUTED, 255))

        footer_y = card_h - foot_h + px(6)
        title_width = mw - px(4)
        if cat and wide:
            category_w = round(d.textlength(cat, font=self.fonts.get(px(13), True))) + 2 * px(7)
            if category_w < mw // 2:
                self._draw_stamp(d, card_w - pad - category_w, footer_y, cat, fg_rgb=COL_COBALT,
                                 bg_rgb=COL_PAPER, size=px(13), pad_x=px(7), pad_y=px(3))
                title_width -= category_w + px(10)
        title_font = self.fonts.get(px(18 if wide else 16), True)
        title_line = _wrap_text(d, title, title_font, title_width, max_lines=1)
        if title_line:
            d.text((pad + px(2), footer_y), title_line[0], font=title_font, fill=(*COL_INK, 255))
        d.rectangle((0, 0, card_w - 1, card_h - 1), outline=(*COL_INK, 255), width=2)

        bgr = cv2.cvtColor(np.asarray(card.convert("RGB")), cv2.COLOR_RGB2BGR)
        if not animated:
            self._vcam_card_cache[key] = bgr
        return bgr

    def _get_vcam_takeover_bgr(self, meme_id: str, w: int, h: int, now: float | None = None) -> np.ndarray | None:
        """Cache static takeover frames at the current output resolution."""
        animated = self.is_animated(meme_id)
        key = (self.pack_id, meme_id, w, h)
        if not animated:
            cached = self._vcam_takeover_cache.get(key)
            if cached is not None:
                return cached

        img_rgb = self.get_meme_rgb(meme_id, now=now)
        meta = self.by_id.get(meme_id)
        if img_rgb is None or meta is None:
            return None

        canvas = self._get_halftone_paper(w, h)
        d = ImageDraw.Draw(canvas)
        scale = max(0.65, min(w, h) / 720)
        pad = round(22 * scale)
        top_y = round(54 * scale)
        self._draw_stamp(d, pad, round(14 * scale), meta.get("name", meme_id), fg_rgb=COL_INK,
                         bg_rgb=COL_LEMON, shadow_offset=3, size=round(17 * scale),
                         pad_x=round(9 * scale), pad_y=round(4 * scale))
        fx1, fy1, fx2, fy2 = pad, top_y, w - pad, h - pad
        _draw_zine_box(d, (fx1, fy1, fx2, fy2), fill_rgb=COL_INK, shadow_rgb=COL_COBALT, shadow_offset=6, radius=3)
        m_fit = _fit_contain_rgb(img_rgb, fx2 - fx1 - 4, fy2 - fy1 - 4, bg_rgb=COL_INK)
        canvas.paste(Image.fromarray(m_fit, mode="RGB").convert("RGBA"), (fx1 + 2, fy1 + 2))
        bgr = cv2.cvtColor(np.asarray(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)
        if not animated:
            self._vcam_takeover_cache[key] = bgr
        return bgr

    def render_virtual_cam(
        self,
        cam_bgr: np.ndarray,
        result: DetectionResult,
        mode: str = "overlay",
        debug: bool = False,
        manual_meme_id: str | None = None,
        out_w: int = 1280,
        out_h: int = 720,
        unmirror_cam: bool = False,
        flip_output: bool = False,
        now: float | None = None,
        blur_sides: bool = True,
    ) -> np.ndarray:
        """Clean virtual camera output without app controls.

        Modes:
          - 'overlay'  : Full-frame clean webcam + Zine Polaroid meme card popping in top-right when triggered
                         (or dual P1 top-left + P2 top-right cards when 2 people both trigger memes!)
          - 'takeover' : Clean webcam when idle -> full-screen meme takeover + bottom-left webcam PiP when triggered
          - 'split'    : Clean 50/50 Zine studio split (webcam left, Instant Print Polaroid right)
        """
        with self._vcam_lock:
            if self._vcam_size != (out_w, out_h):
                self._vcam_size = (out_w, out_h)
                self._vcam_card_cache.clear()
                self._vcam_takeover_cache.clear()
                self._vcam_paper_bgr_cache.clear()
            shown_id = manual_meme_id or result.active_meme_id
            sec_id = None if manual_meme_id else getattr(result, "secondary_meme_id", None)
            now = time.monotonic() if now is None else now
            if shown_id != self._vcam_last_id:
                self._vcam_last_id = shown_id
                self._vcam_change_ts = now
            pop_t = min(1.0, (now - self._vcam_change_ts) / 0.14) if shown_id else 1.0
            pop_scale = 0.88 + 0.12 * (1.0 - (1.0 - pop_t) ** 3)

            def fullscreen_camera():
                # Both debug drawing and unmirroring already allocate a private image.
                if cam_src is not cam_bgr and cam_src.shape[:2] == (out_h, out_w):
                    return cam_src
                return _fit_cam_rgb(cam_src, out_w, out_h, blur_sides=blur_sides)

            if debug:
                cam_src = draw_debug_on_cam(cam_bgr, result, show_phone=self.pack.uses_phone)
            elif unmirror_cam:
                # Restore physical-webcam orientation so Meet/Zoom/Discord self-preview mirrors naturally
                # and other participants see true left/right orientation alongside readable meme text.
                cam_src = cv2.flip(cam_bgr, 1)
            else:
                cam_src = cam_bgr
            ink_bgr = (COL_INK[2], COL_INK[1], COL_INK[0])
            cobalt_bgr = (COL_COBALT[2], COL_COBALT[1], COL_COBALT[0])
            sheet_bgr = (COL_SHEET[2], COL_SHEET[1], COL_SHEET[0])

            if mode == "takeover":
                if shown_id and shown_id in self.images:
                    base_bg = self._get_vcam_takeover_bgr(shown_id, out_w, out_h, now=now)
                    if base_bg is not None:
                        out = base_bg.copy()
                        pw, ph = int(out_w * 0.21), int(out_h * 0.21)
                        px1, py1 = 38, out_h - 38 - ph
                        # Hard Zine offset shadow + ivory matte around corner webcam PiP
                        cv2.rectangle(out, (px1 - 4 + 4, py1 - 4 + 4), (px1 + pw + 4 + 4, py1 + ph + 4 + 4), ink_bgr, -1)
                        cv2.rectangle(out, (px1 - 5, py1 - 5), (px1 + pw + 5, py1 + ph + 5), sheet_bgr, -1)
                        cv2.rectangle(out, (px1 - 5, py1 - 5), (px1 + pw + 5, py1 + ph + 5), ink_bgr, 2)
                        pip_bgr = _fit_cam_rgb(cam_src, pw, ph, blur_sides=blur_sides)
                        out[py1 : py1 + ph, px1 : px1 + pw] = pip_bgr
                        cv2.rectangle(out, (px1, py1), (px1 + pw - 1, py1 + ph - 1), ink_bgr, 2)
                        return cv2.flip(out, 1) if flip_output else out
                out = fullscreen_camera()
                return cv2.flip(out, 1) if flip_output else out

            if mode == "split":
                out = self._get_vcam_paper_bgr(out_w, out_h)
                margin = 24
                gap = 20
                left_w = int((out_w - margin * 2 - gap) * 0.56)
                right_w = out_w - margin * 2 - gap - left_w
                panel_h = out_h - margin * 2
                lx1, ly1 = margin, margin
                rx1, ry1 = margin + left_w + gap, margin

                # Left framed webcam panel
                cv2.rectangle(out, (lx1 + 6, ly1 + 6), (lx1 + left_w + 6, ly1 + panel_h + 6), ink_bgr, -1)
                cv2.rectangle(out, (lx1, ly1), (lx1 + left_w, ly1 + panel_h), sheet_bgr, -1)
                cv2.rectangle(out, (lx1, ly1), (lx1 + left_w, ly1 + panel_h), ink_bgr, 2)
                inner_p = 10
                vw, vh = left_w - inner_p * 2, panel_h - inner_p * 2
                out[ly1 + inner_p : ly1 + inner_p + vh, lx1 + inner_p : lx1 + inner_p + vw] = _fit_cam_rgb(cam_src, vw, vh, blur_sides=blur_sides)
                cv2.rectangle(
                    out,
                    (lx1 + inner_p, ly1 + inner_p),
                    (lx1 + inner_p + vw - 1, ly1 + inner_p + vh - 1),
                    ink_bgr,
                    2,
                )

                # Right cached Polaroid card (active meme or idle/ready card)
                card = self._get_vcam_card_bgr(shown_id if (shown_id and shown_id in self.images) else None, right_w, panel_h, now=now)
                if card is not None:
                    sh_col = cobalt_bgr if (shown_id and shown_id in self.images) else ink_bgr
                    cv2.rectangle(out, (rx1 + 6, ry1 + 6), (rx1 + right_w + 6, ry1 + panel_h + 6), sh_col, -1)
                    out[ry1 : ry1 + panel_h, rx1 : rx1 + right_w] = card
                return cv2.flip(out, 1) if flip_output else out

            # Default: 'overlay' (Picture-in-Picture — 100% clean webcam when idle, crisp Polaroid pop-in on trigger)
            out = fullscreen_camera()
            has_p1 = bool(shown_id and shown_id in self.images)
            has_p2 = bool(sec_id and sec_id in self.images)
            if has_p1 and has_p2:
                # Dual Polaroid layout: P1 top-left, P2 top-right
                base_cw, base_ch = int(out_w * 0.24), int(out_h * 0.42)
                card1 = self._get_vcam_card_bgr(shown_id, base_cw, base_ch, now=now, badge_prefix="P1 · ")
                card2 = self._get_vcam_card_bgr(sec_id, base_cw, base_ch, now=now, badge_prefix="P2 · ")
                if card1 is not None:
                    lx1, ly1 = 22, 22
                    cv2.rectangle(out, (lx1 + 6, ly1 + 6), (lx1 + base_cw + 6, ly1 + base_ch + 6), cobalt_bgr, -1)
                    out[ly1 : ly1 + base_ch, lx1 : lx1 + base_cw] = card1
                if card2 is not None:
                    rx2, ry1 = out_w - 22, 22
                    rx1 = rx2 - base_cw
                    cv2.rectangle(out, (rx1 + 6, ry1 + 6), (rx2 + 6, ry1 + base_ch + 6), cobalt_bgr, -1)
                    out[ry1 : ry1 + base_ch, rx1:rx2] = card2
            elif has_p1 or has_p2:
                active_single = shown_id if has_p1 else sec_id
                base_cw, base_ch = int(out_w * 0.28), int(out_h * 0.47)
                card = self._get_vcam_card_bgr(active_single, base_cw, base_ch, now=now)
                if card is not None:
                    cw = max(80, int(base_cw * pop_scale))
                    ch = max(80, int(base_ch * pop_scale))
                    card_draw = cv2.resize(card, (cw, ch), interpolation=cv2.INTER_LINEAR) if (cw != base_cw or ch != base_ch) else card
                    cx2, cy1 = out_w - 22, 22
                    cx1, cy2 = cx2 - cw, cy1 + ch
                    if cx1 >= 6 and cy2 + 6 <= out_h:
                        cv2.rectangle(out, (cx1 + 6, cy1 + 6), (cx2 + 6, cy2 + 6), cobalt_bgr, -1)
                        out[cy1:cy2, cx1:cx2] = card_draw
            return cv2.flip(out, 1) if flip_output else out

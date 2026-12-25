"""Direction B Indie Zine 4-Cut Photobooth Strip session & vertical compositor."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, ImageDraw

from meme_filter.i18n import tr

if TYPE_CHECKING:
    from meme_filter.renderer import FontManager

# Direction B — Indie Zine Palette (RGB)
COL_PAPER = (244, 239, 226)
COL_DOT = (212, 206, 193)
COL_SHEET = (255, 253, 247)
COL_INK = (20, 20, 20)
COL_MUTED = (75, 74, 69)
COL_COBALT = (29, 78, 216)
COL_LEMON = (250, 204, 21)
COL_REC = (225, 29, 72)


@dataclass
class StripShot:
    """One captured frame in a 4-cut photo strip."""

    cam_bgr: np.ndarray
    meme_id: str | None = None
    meme_name: str = ""
    meme_rgb: np.ndarray | None = None
    secondary_meme_name: str = ""
    secondary_meme_rgb: np.ndarray | None = None


class PhotoStripSession:
    """Non-blocking 4-shot countdown state machine (5 -> 4 -> 3 -> 2 -> 1 x 4 shots + shutter flash)."""

    def __init__(
        self,
        total_shots: int = 4,
        countdown_sec: float = 5.0,
        flash_sec: float = 0.22,
    ):
        self.total_shots = max(1, int(total_shots))
        self.countdown_sec = max(0.5, float(countdown_sec))
        self.flash_sec = max(0.05, float(flash_sec))
        self.active: bool = False
        self.shots: list[StripShot] = []
        self._shot_start: float = 0.0
        self._flash_until: float = 0.0
        self._awaiting_capture: bool = False

    def start(self, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        self.active = True
        self.shots = []
        self._shot_start = ts
        self._flash_until = 0.0
        self._awaiting_capture = False

    def cancel(self) -> None:
        self.active = False
        self.shots = []
        self._awaiting_capture = False
        self._flash_until = 0.0

    def update(self, now: float | None = None) -> dict | None:
        """Advance timer and return current UI/capture status, or None when inactive."""
        if not self.active:
            return None
        ts = time.monotonic() if now is None else now
        shot_num = len(self.shots) + 1
        in_flash = ts < self._flash_until

        if in_flash:
            return {
                "active": True,
                "shot_index": min(shot_num, self.total_shots),
                "captured_count": len(self.shots),
                "total_shots": self.total_shots,
                "countdown": 0,
                "progress": 1.0,
                "flash": True,
                "capture_now": False,
            }

        elapsed = max(0.0, ts - self._shot_start)
        rem = self.countdown_sec - elapsed
        capture_now = rem <= 0.0 and not self._awaiting_capture
        if capture_now:
            self._awaiting_capture = True

        countdown = 0 if rem <= 0.0 else max(1, int(math.ceil(rem)))
        progress = min(1.0, elapsed / self.countdown_sec)
        return {
            "active": True,
            "shot_index": min(shot_num, self.total_shots),
            "captured_count": len(self.shots),
            "total_shots": self.total_shots,
            "countdown": countdown,
            "progress": round(progress, 3),
            "flash": False,
            "capture_now": capture_now,
        }

    def record_shot(self, shot: StripShot, now: float | None = None) -> bool:
        """Store captured shot; returns True when all shots are complete."""
        if not self.active:
            return False
        ts = time.monotonic() if now is None else now
        self.shots.append(shot)
        self._awaiting_capture = False
        if len(self.shots) >= self.total_shots:
            self.active = False
            self._flash_until = 0.0
            return True
        self._flash_until = ts + self.flash_sec
        self._shot_start = self._flash_until
        return False


def _fit_cover(rgb: np.ndarray, tw: int, th: int) -> np.ndarray:
    ih, iw = rgb.shape[:2]
    scale = max(tw / max(iw, 1), th / max(ih, 1))
    nw, nh = max(tw, int(iw * scale)), max(th, int(ih * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x0, y0 = (nw - tw) // 2, (nh - th) // 2
    return resized[y0 : y0 + th, x0 : x0 + tw].copy()


def _fit_contain(rgb: np.ndarray, tw: int, th: int, bg_rgb=COL_INK) -> np.ndarray:
    canvas = np.full((th, tw, 3), bg_rgb, dtype=np.uint8)
    ih, iw = rgb.shape[:2]
    scale = min(tw / max(iw, 1), th / max(ih, 1))
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _zine_box(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill_rgb=COL_SHEET,
    shadow_rgb=COL_INK,
    shadow_offset: int = 5,
    radius: int = 3,
    width: int = 2,
) -> None:
    x1, y1, x2, y2 = box
    if shadow_offset > 0:
        d.rounded_rectangle(
            (x1 + shadow_offset, y1 + shadow_offset, x2 + shadow_offset, y2 + shadow_offset),
            radius=radius,
            fill=(*shadow_rgb, 255),
        )
    d.rounded_rectangle(
        (x1, y1, x2, y2),
        radius=radius,
        fill=(*fill_rgb, 255),
        outline=(*COL_INK, 255),
        width=width,
    )


def _draw_stamp(
    d: ImageDraw.ImageDraw,
    font_mgr: FontManager,
    x: int,
    y: int,
    text: str,
    fg_rgb=COL_INK,
    bg_rgb=COL_SHEET,
    shadow_offset: int = 2,
    size: int = 12,
    bold: bool = True,
    mono: bool = False,
    pad_x: int = 8,
    pad_y: int = 4,
) -> int:
    font = font_mgr.get(size, bold=bold, mono=mono)
    tw = int(d.textlength(text, font=font))
    th = size + pad_y * 2 + 2
    w = tw + pad_x * 2
    _zine_box(d, (x, y, x + w, y + th), fill_rgb=bg_rgb, shadow_offset=shadow_offset, radius=2)
    d.text((x + pad_x, y + pad_y - 1), text, font=font, fill=(*fg_rgb, 255))
    return x + w


def _truncate(d: ImageDraw.ImageDraw, text: str, font, max_w: int) -> str:
    if d.textlength(text, font=font) <= max_w:
        return text
    cur = text
    while len(cur) > 3 and d.textlength(cur + "...", font=font) > max_w:
        cur = cur[:-1].rstrip()
    return cur + "..."


def compose_four_cut_strip(
    shots: list[StripShot],
    pack_name: str,
    brand_name: str,
    font_mgr: FontManager,
    width: int = 640,
    height: int = 1920,
    timestamp: datetime | None = None,
) -> np.ndarray:
    """Composite up to 4 StripShots into a crisp Direction B Indie Zine 640x1920 vertical BGR strip."""
    arr = np.full((height, width, 4), (*COL_PAPER, 255), dtype=np.uint8)
    arr[8::16, 8::16, :3] = COL_DOT
    canvas = Image.fromarray(arr, mode="RGBA")
    d = ImageDraw.Draw(canvas)

    # Outer risograph print border
    d.rectangle((8, 8, width - 9, height - 9), outline=(*COL_INK, 255), width=3)

    # Header band
    pad = 24
    ts_obj = timestamp or datetime.now()
    header_h = 114
    brand_title = f"{brand_name} · 4-CUT"
    nx = _draw_stamp(
        d,
        font_mgr,
        pad,
        24,
        brand_title,
        fg_rgb=COL_INK,
        bg_rgb=COL_LEMON,
        shadow_offset=4,
        size=20,
        bold=True,
        pad_x=14,
        pad_y=7,
    )
    pack_tag = _truncate(d, pack_name, font_mgr.get(12, True), max(90, width - nx - pad - 24))
    pw = int(d.textlength(pack_tag, font=font_mgr.get(12, True))) + 18
    _draw_stamp(
        d,
        font_mgr,
        width - pad - pw,
        28,
        pack_tag,
        fg_rgb=(255, 255, 255),
        bg_rgb=COL_COBALT,
        shadow_offset=3,
        size=12,
        bold=True,
        pad_x=9,
        pad_y=5,
    )

    date_txt = ts_obj.strftime("%Y-%m-%d  %H:%M")
    d.text((pad + 2, 76), tr("INSTANT PHOTO STRIP"), font=font_mgr.get(12, True, mono=True), fill=(*COL_MUTED, 255))
    dw = int(d.textlength(date_txt, font=font_mgr.get(12, True, mono=True)))
    d.text((width - pad - dw, 76), date_txt, font=font_mgr.get(12, True, mono=True), fill=(*COL_MUTED, 255))
    d.line([(pad, header_h - 8), (width - pad, header_h - 8)], fill=(*COL_INK, 255), width=2)

    # 4 vertical instant-print panels
    footer_h = 92
    n_slots = max(1, min(4, len(shots) if shots else 4))
    gap = 18
    avail_h = height - header_h - footer_h - gap * (n_slots - 1)
    card_h = avail_h // n_slots
    card_w = width - pad * 2

    for idx in range(n_slots):
        y1 = header_h + idx * (card_h + gap)
        y2 = y1 + card_h
        x1, x2 = pad, pad + card_w
        shot = shots[idx] if idx < len(shots) else None
        has_meme = shot is not None and shot.meme_rgb is not None

        _zine_box(
            d,
            (x1, y1, x2, y2),
            fill_rgb=COL_SHEET,
            shadow_rgb=COL_COBALT if has_meme else COL_INK,
            shadow_offset=5,
            radius=3,
        )

        inner = 12
        cap_h = 44
        media_y1 = y1 + inner
        media_y2 = y2 - cap_h
        media_h = max(60, media_y2 - media_y1)
        inner_w = card_w - inner * 2

        if shot is not None and shot.cam_bgr is not None:
            cam_rgb = cv2.cvtColor(shot.cam_bgr, cv2.COLOR_BGR2RGB)
        else:
            cam_rgb = np.full((240, 320, 3), COL_INK, dtype=np.uint8)

        if has_meme and shot is not None and shot.meme_rgb is not None:
            split_gap = 10
            cam_w = int((inner_w - split_gap) * 0.60)
            meme_w = inner_w - split_gap - cam_w
            cam_x1 = x1 + inner
            meme_x1 = cam_x1 + cam_w + split_gap

            cam_fit = _fit_cover(cam_rgb, cam_w, media_h)
            canvas.paste(Image.fromarray(cam_fit, mode="RGB").convert("RGBA"), (cam_x1, media_y1))
            d.rectangle((cam_x1, media_y1, cam_x1 + cam_w, media_y2), outline=(*COL_INK, 255), width=2)

            # Dual-meme stacked mini prints if 2 people both triggered memes!
            if shot.secondary_meme_rgb is not None:
                half_gap = 6
                h1 = (media_h - half_gap) // 2
                h2 = media_h - half_gap - h1
                m1 = _fit_contain(shot.meme_rgb, meme_w, h1, bg_rgb=COL_INK)
                m2 = _fit_contain(shot.secondary_meme_rgb, meme_w, h2, bg_rgb=COL_INK)
                canvas.paste(Image.fromarray(m1, mode="RGB").convert("RGBA"), (meme_x1, media_y1))
                d.rectangle((meme_x1, media_y1, meme_x1 + meme_w, media_y1 + h1), outline=(*COL_INK, 255), width=2)
                canvas.paste(Image.fromarray(m2, mode="RGB").convert("RGBA"), (meme_x1, media_y1 + h1 + half_gap))
                d.rectangle(
                    (meme_x1, media_y1 + h1 + half_gap, meme_x1 + meme_w, media_y2),
                    outline=(*COL_INK, 255),
                    width=2,
                )
            else:
                m_fit = _fit_contain(shot.meme_rgb, meme_w, media_h, bg_rgb=COL_INK)
                canvas.paste(Image.fromarray(m_fit, mode="RGB").convert("RGBA"), (meme_x1, media_y1))
                d.rectangle((meme_x1, media_y1, meme_x1 + meme_w, media_y2), outline=(*COL_INK, 255), width=2)
        else:
            cam_x1 = x1 + inner
            cam_fit = _fit_cover(cam_rgb, inner_w, media_h)
            canvas.paste(Image.fromarray(cam_fit, mode="RGB").convert("RGBA"), (cam_x1, media_y1))
            d.rectangle((cam_x1, media_y1, cam_x1 + inner_w, media_y2), outline=(*COL_INK, 255), width=2)

        # Shot number badge (#01..#04)
        _draw_stamp(
            d,
            font_mgr,
            x1 + inner + 8,
            media_y1 + 8,
            f"#{idx + 1:02d}",
            fg_rgb=COL_INK,
            bg_rgb=COL_LEMON,
            shadow_offset=2,
            size=12,
            bold=True,
            mono=True,
            pad_x=7,
            pad_y=3,
        )

        # Bottom caption inside the Polaroid card
        cap_font = font_mgr.get(15, bold=True)
        if shot is not None and shot.meme_name:
            cap_text = (
                f"{shot.meme_name}  +  {shot.secondary_meme_name}"
                if shot.secondary_meme_name
                else shot.meme_name
            )
        else:
            cap_text = tr("Shot #{:02d}", idx + 1)
        cap_fit = _truncate(d, cap_text, cap_font, card_w - inner * 2 - 70)
        d.text((x1 + inner + 2, media_y2 + 10), cap_fit, font=cap_font, fill=(*COL_INK, 255))

        shot_tag = f"{idx + 1}/{n_slots}"
        stw = int(d.textlength(shot_tag, font=font_mgr.get(12, True, mono=True)))
        d.text(
            (x2 - inner - stw, media_y2 + 12),
            shot_tag,
            font=font_mgr.get(12, True, mono=True),
            fill=(*COL_MUTED, 255),
        )

    # Footer colophon
    foot_y = height - footer_h + 18
    d.line([(pad, foot_y - 6), (width - pad, foot_y - 6)], fill=(*COL_INK, 255), width=2)
    colophon = f"{brand_name.upper()}  ·  CV MEME BOOTH  ·  {ts_obj.strftime('%Y')}"
    cf = font_mgr.get(13, True, mono=True)
    cw_c = int(d.textlength(colophon, font=cf))
    d.text(((width - cw_c) // 2, foot_y + 10), colophon, font=cf, fill=(*COL_INK, 255))

    sub = tr("4-Cut Photo Strip · Indie Zine Edition")
    sf = font_mgr.get(12, False)
    sw_c = int(d.textlength(sub, font=sf))
    d.text(((width - sw_c) // 2, foot_y + 34), sub, font=sf, fill=(*COL_MUTED, 255))

    return cv2.cvtColor(np.asarray(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)

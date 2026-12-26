"""Shared Direction B Indie Zine palette, image-fitting, and Pillow drawing primitives."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from meme_filter.renderer import FontManager

# Direction B — Indie Zine / Instant Photo Booth Palette (RGB)
COL_PAPER = (244, 239, 226)
COL_DOT = (212, 206, 193)
COL_SHEET = (255, 253, 247)
COL_INK = (20, 20, 20)
COL_MUTED = (75, 74, 69)
COL_COBALT = (29, 78, 216)
COL_LEMON = (250, 204, 21)
COL_REC = (225, 29, 72)
COL_OK = (21, 128, 61)


def make_halftone_paper(w: int, h: int) -> Image.Image:
    """Create an RGBA risograph paper surface with subtle 16px halftone ink dots."""
    arr = np.full((h, w, 4), (*COL_PAPER, 255), dtype=np.uint8)
    arr[8::16, 8::16, :3] = COL_DOT
    return Image.fromarray(arr, mode="RGBA")


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: int, max_lines: int = 2) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip()
        if draw.textlength(test, font=font) <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    used = sum(len(line.split()) for line in lines)
    if used < len(words) and lines:
        last = lines[-1]
        while draw.textlength(last + "...", font=font) > max_w and len(last) > 4:
            last = last[:-1].rstrip()
        lines[-1] = last + "..."
    return lines


def fit_contain_rgb(
    rgb: np.ndarray, tw: int, th: int, bg_rgb: tuple[int, int, int] = COL_INK,
    *, canvas: np.ndarray | None = None,
) -> np.ndarray:
    """Center the full image over a solid color or a caller-provided canvas modified in place."""
    if canvas is None:
        canvas = np.full((th, tw, 3), bg_rgb, dtype=np.uint8)
    ih, iw = rgb.shape[:2]
    scale = min(tw / max(iw, 1), th / max(ih, 1))
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def fit_cover_rgb(rgb: np.ndarray, tw: int, th: int) -> np.ndarray:
    ih, iw = rgb.shape[:2]
    if (iw, ih) == (tw, th):
        return rgb.copy()
    scale = max(tw / max(iw, 1), th / max(ih, 1))
    nw, nh = max(tw, int(iw * scale)), max(th, int(ih * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if (nw, nh) == (tw, th):
        return resized
    x0, y0 = (nw - tw) // 2, (nh - th) // 2
    return resized[y0 : y0 + th, x0 : x0 + tw].copy()


def draw_zine_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill_rgb: tuple[int, int, int] = COL_SHEET,
    shadow_rgb: tuple[int, int, int] = COL_INK,
    shadow_offset: int = 5,
    radius: int = 3,
    outline_rgb: tuple[int, int, int] = COL_INK,
    width: int = 2,
) -> None:
    x1, y1, x2, y2 = box
    if shadow_offset > 0:
        draw.rounded_rectangle(
            (x1 + shadow_offset, y1 + shadow_offset, x2 + shadow_offset, y2 + shadow_offset),
            radius=radius,
            fill=(*shadow_rgb, 255),
        )
    draw.rounded_rectangle(
        (x1, y1, x2, y2),
        radius=radius,
        fill=(*fill_rgb, 255),
        outline=(*outline_rgb, 255),
        width=width,
    )


def draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    color_rgb: tuple[int, int, int] = COL_INK,
    dash: int = 10,
    gap: int = 6,
) -> None:
    x1, y1, x2, y2 = box
    col = (*color_rgb, 255)
    for x in range(x1, x2, dash + gap):
        draw.line([(x, y1), (min(x + dash, x2), y1)], fill=col, width=2)
        draw.line([(x, y2), (min(x + dash, x2), y2)], fill=col, width=2)
    for y in range(y1, y2, dash + gap):
        draw.line([(x1, y), (x1, min(y + dash, y2))], fill=col, width=2)
        draw.line([(x2, y), (x2, min(y + dash, y2))], fill=col, width=2)


def draw_zine_stamp(
    draw: ImageDraw.ImageDraw,
    font_mgr: "FontManager",
    x: int,
    y: int,
    text: str,
    fg_rgb: tuple[int, int, int] = COL_INK,
    bg_rgb: tuple[int, int, int] = COL_SHEET,
    shadow_offset: int = 0,
    size: int = 12,
    bold: bool = True,
    mono: bool = False,
    pad_x: int = 9,
    pad_y: int = 4,
) -> int:
    font = font_mgr.get(size, bold=bold, mono=mono)
    tw = int(draw.textlength(text, font=font))
    th = size + pad_y * 2 + 2
    w = tw + pad_x * 2
    draw_zine_box(draw, (x, y, x + w, y + th), fill_rgb=bg_rgb, shadow_offset=shadow_offset, radius=2)
    draw.text((x + pad_x, y + pad_y - 1), text, font=font, fill=(*fg_rgb, 255))
    return x + w

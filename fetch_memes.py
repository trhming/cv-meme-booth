#!/usr/bin/env python3
"""Verify bundled Multi-Pack assets (packs/*/manifest.json) and build UTF-8 preview contact sheets."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from meme_filter.packs import PACK_ORDER, load_pack

BASE_DIR = Path(__file__).resolve().parent


def build_contact_sheet(
    entries: list[dict],
    out_path: Path,
    cols: int = 6,
    cell_w: int = 280,
    cell_h: int = 260,
):
    if not entries:
        return

    font_bold_path = next(
        (
            p
            for p in (
                "/usr/share/fonts/noto/NotoSans-Bold.ttf",
                "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
                "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            )
            if Path(p).exists()
        ),
        None,
    )
    font_reg_path = next(
        (
            p
            for p in (
                "/usr/share/fonts/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/TTF/DejaVuSans.ttf",
            )
            if Path(p).exists()
        ),
        None,
    )
    f_title = ImageFont.truetype(font_bold_path, 13) if font_bold_path else ImageFont.load_default()
    f_sub = ImageFont.truetype(font_reg_path, 11) if font_reg_path else ImageFont.load_default()

    rows = (len(entries) + cols - 1) // cols
    label_h = 46
    canvas_bgr = np.full((rows * (cell_h + label_h), cols * cell_w, 3), 20, dtype=np.uint8)

    for idx, entry in enumerate(entries):
        r, c = divmod(idx, cols)
        img = cv2.imread(str(BASE_DIR / entry["file"]))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        scale = min((cell_w - 16) / iw, (cell_h - 16) / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

        x0 = c * cell_w + (cell_w - nw) // 2
        y0 = r * (cell_h + label_h) + (cell_h - nh) // 2
        canvas_bgr[y0 : y0 + nh, x0 : x0 + nw] = resized

        ly = r * (cell_h + label_h) + cell_h
        cv2.rectangle(canvas_bgr, (c * cell_w + 4, ly), ((c + 1) * cell_w - 4, ly + label_h - 4), (34, 38, 52), -1)

    pil_img = Image.fromarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    for idx, entry in enumerate(entries):
        r, c = divmod(idx, cols)
        ly = r * (cell_h + label_h) + cell_h
        prefix = "IDLE" if entry.get("_is_idle") else f"#{entry.get('_num', idx + 1)}"
        title = f"{prefix} {entry['name']}"
        sub = f"{entry['category']} | {entry['width']}x{entry['height']}"
        while draw.textlength(title, font=f_title) > cell_w - 18 and len(title) > 6:
            title = title[:-2].rstrip() + "…"
        draw.text((c * cell_w + 10, ly + 5), title, font=f_title, fill=(245, 248, 255))
        draw.text((c * cell_w + 10, ly + 24), sub, font=f_sub, fill=(110, 200, 255))

    out_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    missing: list[str] = []
    for pid in PACK_ORDER:
        spec = load_pack(pid, BASE_DIR)
        entries: list[dict] = []
        if spec.idle:
            p_idle = BASE_DIR / spec.idle["file"]
            im = cv2.imread(str(p_idle)) if p_idle.exists() else None
            if im is None:
                missing.append(spec.idle["file"])
            else:
                entries.append({**spec.idle, "width": im.shape[1], "height": im.shape[0], "_is_idle": True})
        for idx, m in enumerate(spec.memes, start=1):
            p = BASE_DIR / m["file"]
            im = cv2.imread(str(p)) if p.exists() else None
            if im is None:
                missing.append(m["file"])
                print(f"MISSING  [{pid}/{m['id']}] -> {m['file']}")
            else:
                entries.append({**m, "width": im.shape[1], "height": im.shape[0], "_num": idx})

        sheet_path = BASE_DIR / f"preview_sheet_{pid}.jpg"
        cols = 7 if len(entries) >= 20 else 6
        build_contact_sheet(entries, sheet_path, cols=cols)
        print(f"READY    [{pid}] {len(spec.memes)} memes" + (" (+1 idle)" if spec.idle else "") + f" -> {sheet_path.name}")

    # Write default classic catalog for backward compatibility
    classic_spec = load_pack("classic", BASE_DIR)
    (BASE_DIR / "memes_catalog.json").write_text(
        json.dumps(classic_spec.memes, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if missing:
        raise SystemExit(f"Missing {len(missing)} pack assets: {missing}")


if __name__ == "__main__":
    main()

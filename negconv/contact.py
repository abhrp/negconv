"""Contact sheet of a converted roll: the whole roll at a glance, ready to print or send.

A PDF for A5 photo paper (upright page, 600 dpi: the frames are only 2 cm wide). Like strips of film on a light
table: frames in the order of the roll, six to a row, all the same size and all
landscape. Portrait shots lie on their side. Long rolls continue on further pages.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SHEET_FILE = "contact_sheet.pdf"
DPI = 600
PAGE_W, PAGE_H = 3496, 4961      # A5
MARGIN = 180                     # 7.6 mm, more than printers leave unprinted
HEADER_H = 330                   # title, details, rule and the space below it
FOOTER_H = 80                    # page number, only when there are several pages
GUTTER = 48                      # between columns
CAPTION_H = 64
ROW_GAP = 36
COLUMNS = 6
COLUMN_W = (PAGE_W - 2 * MARGIN - (COLUMNS - 1) * GUTTER) // COLUMNS
MAX_TRIM = 1.1                   # trim a picture to the common frame if its shape is within 10 % of it

THUMB_SIDE = 2 * COLUMN_W        # kept per picture until the sheet is drawn

PAPER, INK, GREY, LINE = (255, 255, 255), (24, 24, 24), (128, 128, 128), (205, 205, 205)


@dataclass
class Shot:
    name: str             # name of the scan, shown under the picture
    picture: np.ndarray   # uint8, (H, W, 3) RGB or (H, W)
    number: int | None = None   # in the roll, as in the finished file's name (default: place on the sheet)


def thumbnail(img: np.ndarray) -> np.ndarray:
    """Averaged-down uint8 copy of a finished picture ([0, 1] floats), always landscape.

    Upright portrait pictures are laid on their side, all the same way: top to the left.
    """
    h, w = img.shape[:2]
    s = min(1.0, THUMB_SIDE / max(h, w))
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    if h > w:
        small = np.rot90(small)
    return np.ascontiguousarray(np.round(np.clip(small, 0, 1) * 255).astype(np.uint8))


def _font(size: int, weight: int = 400) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(str(Path(__file__).with_name("fonts") / "Inter.ttf"), size)
    font.set_variation_by_axes([min(32, max(14, size * 72 / DPI)), weight])  # optical size, weight
    return font


def _fit(text: str, font: ImageFont.FreeTypeFont, width: float) -> str:
    if font.getlength(text) <= width:
        return text
    while text and font.getlength(text + "…") > width:
        text = text[:-1]
    return text.rstrip() + "…" if text else ""


def _uniform(picture: np.ndarray, w: int, h: int) -> np.ndarray:
    """The picture at exactly w x h: crops differ by a few pixels within a roll, so the excess is trimmed.

    A picture of a clearly different shape (a panorama) is shown whole instead, inside w x h.
    """
    ph, pw = picture.shape[:2]
    shape = (pw / ph) / (w / h)
    if abs(np.log(shape)) > np.log(MAX_TRIM):
        s = min(w / pw, h / ph)
        w, h = max(1, round(pw * s)), max(1, round(ph * s))
    elif shape > 1:
        cut = round(pw * (1 - 1 / shape) / 2)
        picture = picture[:, cut: pw - cut]
    else:
        cut = round(ph * (1 - shape) / 2)
        picture = picture[cut: ph - cut]
    return cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA)


def layout(sizes: list[tuple[int, int]]) -> tuple[int, list[list[tuple[int, int, int]]]]:
    """Frame height, and per page the (index, left, top) of every frame, for pictures of (height, width).

    All frames are COLUMN_W wide and as high as the roll's typical picture.
    """
    frame_h = round(COLUMN_W * float(np.median([h / w for h, w in sizes])))
    pitch = frame_h + CAPTION_H + ROW_GAP

    def rows(bottom: int) -> int:
        return (bottom - MARGIN - HEADER_H + ROW_GAP) // pitch

    per_page = COLUMNS * rows(PAGE_H - MARGIN)
    if len(sizes) > per_page:                                # several pages: leave room for page numbers
        per_page = COLUMNS * rows(PAGE_H - MARGIN - FOOTER_H)
    return frame_h, [
        [(i, MARGIN + (i - first) % COLUMNS * (COLUMN_W + GUTTER), MARGIN + HEADER_H + (i - first) // COLUMNS * pitch)
         for i in range(first, min(first + per_page, len(sizes)))]
        for first in range(0, len(sizes), per_page)]


def _draw_page(shots: list[Shot], placed: list[tuple[int, int, int]], frame_h: int, title: str, details: str, credit: str,
               page: int, pages: int) -> Image.Image:
    sheet = Image.new("RGB", (PAGE_W, PAGE_H), PAPER)
    draw = ImageDraw.Draw(sheet)
    right = PAGE_W - MARGIN

    big, small = _font(104, 600), _font(50)
    credit = _fit(credit, small, (right - MARGIN) * 0.4)
    room = right - MARGIN - (small.getlength(credit) + 80 if credit else 0)
    draw.text((MARGIN, MARGIN + 95), _fit(title, big, room), INK, big, anchor="ls")
    draw.text((right, MARGIN + 95), credit, INK, small, anchor="rs")
    draw.text((MARGIN, MARGIN + 180), _fit(details, small, right - MARGIN), GREY, small, anchor="ls")
    draw.rectangle((MARGIN, MARGIN + 235, right, MARGIN + 238), INK)

    number, name = _font(42, 600), _font(42)  # 5 pt, about the smallest that reads well
    for i, x, y in placed:
        picture = _uniform(shots[i].picture, COLUMN_W, frame_h)
        h, w = picture.shape[:2]
        left, top = x + (COLUMN_W - w) // 2, y + (frame_h - h) // 2
        sheet.paste(Image.fromarray(picture).convert("RGB"), (left, top))
        draw.rectangle((left - 2, top - 2, left + w + 1, top + h + 1), outline=LINE, width=2)  # keeps white skies off the white paper
        n, base = str(shots[i].number or i + 1), y + frame_h + 50
        name_x = x + number.getlength(n) + 18
        draw.text((x, base), n, INK, number, anchor="ls")
        draw.text((name_x, base), _fit(shots[i].name, name, x + COLUMN_W - name_x), GREY, name, anchor="ls")

    if pages > 1:
        draw.text((right, PAGE_H - MARGIN), f"{page} / {pages}", GREY, small, anchor="rs")
    return sheet


def write_contact_sheet(shots: list[Shot], path: str | Path, title: str, details: str = "",
                        credit: str = "") -> None:
    """Write the contact sheet as one PDF."""
    frame_h, pages = layout([s.picture.shape[:2] for s in shots])
    sheets = [_draw_page(shots, placed, frame_h, title, details, credit, i + 1, len(pages))
              for i, placed in enumerate(pages)]
    sheets[0].save(path, "PDF", save_all=True, append_images=sheets[1:], resolution=DPI, quality=95,
                   subsampling=0, title=title)

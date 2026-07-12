#!/usr/bin/env python3
"""Render the Quark product demo as a deterministic 1080p motion film."""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
WORK = ROOT / ".render"

W, H = 1920, 1080
FPS = 30
DURATION = 40.0

BG = (5, 8, 13)
INK = (242, 246, 246)
MUTED = (151, 163, 172)
GREEN = (84, 240, 179)
GREEN_DARK = (17, 91, 69)
CYAN = (100, 211, 255)
AMBER = (255, 190, 82)
RED = (255, 77, 87)
PANEL = (16, 21, 28)
PANEL_2 = (23, 29, 37)
BORDER = (55, 65, 76)

FONT_DIR = Path("/usr/share/fonts/julietaula-montserrat-fonts")
MONO_PATH = Path("/usr/share/fonts/jetbrains-mono-fonts/JetBrainsMono-Regular.otf")


def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    names = {
        "regular": "Montserrat-Regular.otf",
        "medium": "Montserrat-Medium.otf",
        "semibold": "Montserrat-SemiBold.otf",
        "bold": "Montserrat-Bold.otf",
        "black": "Montserrat-Black.otf",
    }
    return ImageFont.truetype(str(FONT_DIR / names[weight]), size)


def mono(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(MONO_PATH), size)


F12 = font(12, "semibold")
F16 = font(16, "medium")
F18 = font(18, "medium")
F20 = font(20, "semibold")
F22 = font(22, "medium")
F24 = font(24, "semibold")
F28 = font(28, "semibold")
F32 = font(32, "semibold")
F38 = font(38, "semibold")
F46 = font(46, "bold")
F56 = font(56, "bold")
F68 = font(68, "bold")
F84 = font(84, "bold")
F112 = font(112, "black")
F168 = font(168, "black")
M14 = mono(14)
M16 = mono(16)
M18 = mono(18)


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def smooth(v: float) -> float:
    v = clamp(v)
    return v * v * (3.0 - 2.0 * v)


def ease_out(v: float) -> float:
    v = clamp(v)
    return 1.0 - (1.0 - v) ** 3


def pulse(t: float, center: float, width: float) -> float:
    d = abs(t - center) / width
    return clamp(1.0 - d)


def fade_window(t: float, start: float, end: float, edge: float = 0.5) -> float:
    return smooth((t - start) / edge) * smooth((end - t) / edge)


def alpha(color: tuple[int, int, int], a: int) -> tuple[int, int, int, int]:
    return (*color, int(clamp(a / 255.0) * 255))


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def centered_text(
    draw: ImageDraw.ImageDraw,
    y: float,
    text: str,
    fnt: ImageFont.FreeTypeFont,
    fill: tuple[int, ...],
    x: float = W / 2,
) -> None:
    tw, _ = text_size(draw, text, fnt)
    draw.text((int(x - tw / 2), int(y)), text, font=fnt, fill=fill)


def tracking_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    fnt: ImageFont.FreeTypeFont,
    fill: tuple[int, ...],
    tracking: int,
) -> None:
    x, y = xy
    for ch in text:
        draw.text((int(x), int(y)), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + tracking


def round_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    radius: int,
    fill: tuple[int, ...],
    outline: tuple[int, ...] | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(tuple(int(v) for v in box), radius=radius, fill=fill, outline=outline, width=width)


def pill(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    label: str,
    color: tuple[int, int, int],
    fnt: ImageFont.FreeTypeFont = F16,
    dot: bool = True,
) -> int:
    tw, th = text_size(draw, label, fnt)
    left = 38 if dot else 20
    width = tw + left + 18
    round_rect(draw, (x, y, x + width, y + 36), 18, (10, 20, 22, 255), (*color, 220), 1)
    if dot:
        draw.ellipse((x + 14, y + 13, x + 24, y + 23), fill=(*color, 255))
    draw.text((x + left, y + 8), label, font=fnt, fill=(*INK, 255))
    return width


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    fnt: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=fnt) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def atom_mark(draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float, opacity: int = 255) -> None:
    layer_size = max(64, int(size * 2.5))
    for angle in (0, 60, 120):
        layer = Image.new("RGBA", (layer_size, layer_size), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        pad = int(layer_size * 0.18)
        ld.ellipse(
            (pad, layer_size // 2 - int(size * 0.20), layer_size - pad, layer_size // 2 + int(size * 0.20)),
            outline=alpha(GREEN, opacity),
            width=max(2, int(size * 0.035)),
        )
        rotated = layer.rotate(angle, resample=Image.Resampling.BICUBIC)
        draw._image.alpha_composite(rotated, (int(cx - layer_size / 2), int(cy - layer_size / 2)))
    r = max(3, int(size * 0.07))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=alpha(INK, opacity))


def make_base() -> Image.Image:
    yy, xx = np.mgrid[0:H, 0:W]
    x = xx / W
    y = yy / H
    radial = np.exp(-(((x - 0.30) / 0.44) ** 2 + ((y - 0.12) / 0.55) ** 2))
    radial2 = np.exp(-(((x - 0.91) / 0.34) ** 2 + ((y - 0.78) / 0.46) ** 2))
    arr = np.zeros((H, W, 3), dtype=np.float32)
    arr[:] = BG
    arr += radial[..., None] * np.array([3, 16, 15])
    arr += radial2[..., None] * np.array([3, 7, 15])
    vignette = 1.0 - 0.34 * np.clip(((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.5, 0, 1)
    arr *= vignette[..., None]
    return Image.fromarray(np.uint8(np.clip(arr, 0, 255)), "RGB").convert("RGBA")


BASE = make_base()


def backdrop(t: float) -> Image.Image:
    im = BASE.copy()
    glow = Image.new("RGBA", (W // 4, H // 4), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gx = int((0.28 + 0.05 * math.sin(t * 0.18)) * glow.width)
    gy = int((0.18 + 0.06 * math.cos(t * 0.14)) * glow.height)
    gd.ellipse((gx - 220, gy - 130, gx + 220, gy + 130), fill=(29, 188, 138, 30))
    gx2 = int((0.80 + 0.04 * math.cos(t * 0.17)) * glow.width)
    gy2 = int((0.70 + 0.08 * math.sin(t * 0.15)) * glow.height)
    gd.ellipse((gx2 - 200, gy2 - 160, gx2 + 200, gy2 + 160), fill=(34, 92, 189, 22))
    glow = glow.filter(ImageFilter.GaussianBlur(55)).resize((W, H), Image.Resampling.BICUBIC)
    im.alpha_composite(glow)

    d = ImageDraw.Draw(im)
    for i in range(24):
        phase = (i * 0.618 + t * (0.003 + (i % 4) * 0.0007)) % 1.0
        x = int((i * 271 + 63) % W + math.sin(t * 0.12 + i) * 24)
        y = int((i * 97 + 113) % H)
        r = 1 if i % 5 else 2
        a = int(35 + 35 * math.sin(phase * math.tau) ** 2)
        d.ellipse((x - r, y - r, x + r, y + r), fill=(160, 236, 214, a))
    return im


def draw_intro(t: float) -> Image.Image:
    im = backdrop(t)
    d = ImageDraw.Draw(im)
    enter = ease_out((t - 0.15) / 1.0)
    leave = smooth((5.7 - t) / 0.55)
    a = int(255 * enter * leave)

    atom_mark(d, W / 2, 315 - (1 - enter) * 28, 125, a)
    qy = 435 - (1 - enter) * 26
    tw, _ = text_size(d, "QUARK", F168)
    d.text((W / 2 - tw / 2, qy), "QUARK", font=F168, fill=alpha(INK, a))
    centered_text(d, 625, "THE LOCAL ASSISTANT THAT KNOWS WHEN TO STOP TALKING.", F24, alpha(MUTED, a))
    line_w = int(420 * smooth((t - 1.7) / 0.9))
    d.line((W / 2 - line_w / 2, 688, W / 2 + line_w / 2, 688), fill=alpha(GREEN, int(a * 0.65)), width=2)

    badges = ["RASPBERRY PI", "QNX 8", "100% ON-DEVICE"]
    widths = [text_size(d, b, F16)[0] + 42 for b in badges]
    x = W / 2 - (sum(widths) + 24 * 2) / 2
    for idx, (label, width) in enumerate(zip(badges, widths)):
        delay = 2.1 + idx * 0.14
        pa = int(a * smooth((t - delay) / 0.55))
        round_rect(d, (x, 746, x + width, 790), 22, (14, 27, 26, pa // 2), alpha(GREEN, pa // 2), 1)
        centered_text(d, 758, label, F16, alpha(GREEN, pa), x + width / 2)
        x += width + 24
    return im


def draw_face_view(
    im: Image.Image,
    box: tuple[int, int, int, int],
    t: float,
    state: str,
    turn: float,
) -> None:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    layer = Image.new("RGBA", (w, h), (8, 15, 19, 255))
    ld = ImageDraw.Draw(layer)

    for y in range(h):
        p = y / max(1, h - 1)
        c = (int(9 + 7 * p), int(20 + 14 * p), int(23 + 14 * p), 255)
        ld.line((0, y, w, y), fill=c)

    # Abstract cockpit horizon and road keep the camera view cinematic without
    # pretending that generated footage came from the target camera.
    horizon = int(h * 0.53)
    ld.line((0, horizon, w, horizon), fill=(69, 116, 112, 55), width=2)
    for i in range(7):
        yy = horizon + int((i / 6) ** 1.7 * h * 0.47)
        ld.line((0, yy, w, yy), fill=(70, 125, 119, max(8, 38 - i * 4)), width=1)
    van_x = int(w * 0.67)
    for p in (-0.35, -0.16, 0.16, 0.35):
        ld.line((van_x, horizon, int(van_x + p * w), h), fill=(79, 153, 139, 35), width=2)

    # Driver silhouette and lightweight landmark visualization.
    shift = int(turn * w * 0.045)
    cx = int(w * 0.42) + shift
    cy = int(h * 0.44)
    head_w = int(w * (0.13 - 0.025 * turn))
    head_h = int(h * 0.27)
    ld.ellipse((cx - head_w, cy - head_h, cx + head_w, cy + head_h), fill=(27, 39, 42, 255), outline=(82, 118, 115, 180), width=2)
    ld.rounded_rectangle((cx - int(w * 0.035), cy + head_h - 5, cx + int(w * 0.035), cy + head_h + int(h * 0.16)), radius=12, fill=(25, 37, 40, 255))
    shoulder_y = cy + head_h + int(h * 0.12)
    ld.ellipse((cx - int(w * 0.25), shoulder_y - 12, cx + int(w * 0.25), shoulder_y + int(h * 0.34)), fill=(19, 30, 34, 255), outline=(53, 86, 83, 140), width=2)

    eye_y = cy - int(h * 0.045)
    left_eye = (cx - int(head_w * (0.38 - 0.18 * turn)), eye_y)
    right_eye = (cx + int(head_w * (0.38 + 0.10 * turn)), eye_y + int(4 * turn))
    nose = (cx + int(head_w * 0.12 + head_w * 0.42 * turn), cy + int(h * 0.015))
    mouth_l = (cx - int(head_w * 0.27), cy + int(h * 0.085))
    mouth_r = (cx + int(head_w * 0.27), cy + int(h * 0.085) + int(4 * turn))
    chin = (cx + int(head_w * 0.08 * turn), cy + int(head_h * 0.70))
    points = [left_eye, right_eye, nose, mouth_l, mouth_r, chin]
    link_color = (84, 240, 179, 150) if state == "FOCUSED" else (255, 77, 87, 185)
    ld.line([left_eye, nose, right_eye], fill=link_color, width=2)
    ld.line([left_eye, mouth_l, chin, mouth_r, right_eye], fill=link_color, width=2)
    for px, py in points:
        ld.ellipse((px - 4, py - 4, px + 4, py + 4), fill=link_color)
    scan_y = int((t * 75) % max(1, h))
    ld.line((0, scan_y, w, scan_y), fill=(84, 240, 179, 26), width=2)

    color = GREEN if state == "FOCUSED" else RED
    bx0, by0 = cx - head_w - 22, cy - head_h - 20
    bx1, by1 = cx + head_w + 22, cy + head_h + 25
    seg = 34
    for sx, sy, ex, ey in [
        (bx0, by0, bx0 + seg, by0), (bx0, by0, bx0, by0 + seg),
        (bx1, by0, bx1 - seg, by0), (bx1, by0, bx1, by0 + seg),
        (bx0, by1, bx0 + seg, by1), (bx0, by1, bx0, by1 - seg),
        (bx1, by1, bx1 - seg, by1), (bx1, by1, bx1, by1 - seg),
    ]:
        ld.line((sx, sy, ex, ey), fill=alpha(color, 220), width=3)

    round_rect(ld, (24, 22, 205, 58), 18, (3, 12, 13, 175), alpha(color, 95), 1)
    ld.ellipse((40, 34, 50, 44), fill=alpha(color, 255))
    ld.text((62, 31), "LIVE DRIVER VIEW", font=F12, fill=alpha(INK, 235))
    ld.text((24, h - 44), "468 LANDMARK MODEL  /  LATEST FRAME", font=M14, fill=(126, 160, 158, 190))
    im.alpha_composite(layer, (x0, y0))


def draw_app(t: float) -> Image.Image:
    im = backdrop(t)
    d = ImageDraw.Draw(im)
    app_enter = ease_out((t - 5.15) / 0.85)
    app_exit = smooth((31.2 - t) / 0.55)
    a = app_enter * app_exit
    if a <= 0:
        return im

    scale = 0.94 + 0.06 * app_enter
    dw, dh = int(1680 * scale), int(850 * scale)
    x0, y0 = (W - dw) // 2, int(124 + (1 - app_enter) * 50)
    x1, y1 = x0 + dw, y0 + dh

    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle((x0 - 12, y0 + 20, x1 + 12, y1 + 35), radius=28, fill=(0, 0, 0, int(150 * a)))
    shadow = shadow.filter(ImageFilter.GaussianBlur(28))
    im.alpha_composite(shadow)
    d = ImageDraw.Draw(im)
    round_rect(d, (x0, y0, x1, y1), 22, alpha(PANEL, int(255 * a)), alpha(BORDER, int(220 * a)), 2)

    top_h = int(62 * scale)
    d.rounded_rectangle((x0, y0, x1, y0 + top_h), radius=22, fill=alpha(PANEL_2, int(255 * a)))
    d.rectangle((x0, y0 + top_h - 22, x1, y0 + top_h), fill=alpha(PANEL_2, int(255 * a)))
    atom_mark(d, x0 + 42 * scale, y0 + top_h / 2, 23 * scale, int(255 * a))
    d.text((x0 + 79 * scale, y0 + 17 * scale), "QUARK", font=F22, fill=alpha(INK, int(255 * a)))
    d.text((x0 + 178 * scale, y0 + 20 * scale), "LOCAL COCKPIT ASSISTANT", font=M14, fill=alpha(MUTED, int(210 * a)))
    pill(d, x1 - int(177 * scale), y0 + int(13 * scale), "ON-DEVICE", GREEN, F12)

    content_y = y0 + top_h
    gap = int(10 * scale)
    left_w = int((dw - gap) * 0.70)
    cam_box = (x0 + gap, content_y + gap, x0 + left_w, y1 - gap)
    right_box = (x0 + left_w + gap, content_y + gap, x1 - gap, y1 - gap)

    warning_start = 20.45
    warning_end = 24.05
    recovering = t >= warning_end
    resume_done = t >= 27.55
    if t < 18.6:
        turn = 0.0
    elif t < warning_start:
        turn = smooth((t - 18.6) / 1.65)
    elif t < 24.25:
        turn = 1.0
    else:
        turn = 1.0 - smooth((t - 24.25) / 1.25)
    state = "NOT_FOCUSED" if warning_start <= t < 26.0 else "FOCUSED"

    draw_face_view(im, cam_box, t, state, turn)
    d = ImageDraw.Draw(im)

    rb = right_box
    round_rect(d, rb, 10, alpha((12, 16, 22), int(245 * a)), alpha(BORDER, int(170 * a)), 1)
    rx = rb[0] + int(28 * scale)
    ry = rb[1] + int(24 * scale)
    status_color = RED if state == "NOT_FOCUSED" else GREEN
    d.text((rx, ry), "DRIVER ATTENTION", font=M14, fill=alpha(MUTED, int(240 * a)))
    pill(d, rx, ry + 28, state, status_color, F12)
    d.text((rx, ry + 86), "MICROPHONE", font=M14, fill=alpha(MUTED, int(220 * a)))
    d.text((rx + 137, ry + 84), "UNAVAILABLE  ·  KEYBOARD READY", font=M14, fill=alpha(AMBER, int(235 * a)))
    d.line((rx, ry + 120, rb[2] - 28, ry + 120), fill=alpha(BORDER, int(150 * a)), width=1)

    conv_y = ry + 146
    d.text((rx, conv_y), "CONVERSATION", font=M14, fill=alpha(MUTED, int(220 * a)))
    typed = "Explain mutexes simply."
    typed_count = int(clamp((t - 7.0) / 1.85) * len(typed))
    question_visible = t >= 7.0
    answer_visible = t >= 11.05
    if question_visible:
        d.text((rx, conv_y + 34), "YOU", font=M14, fill=alpha(CYAN, int(245 * a)))
        lines = wrap_text(d, typed, F20, rb[2] - rx - 40)
        for idx, line in enumerate(lines):
            d.text((rx, conv_y + 57 + idx * 27), line, font=F20, fill=alpha(INK, int(245 * a)))
    if answer_visible:
        ay = conv_y + 132
        d.text((rx, ay), "QUARK", font=M14, fill=alpha(GREEN, int(245 * a)))
        answer = "A mutex is a lock that lets one task use shared data at a time."
        lines = wrap_text(d, answer, F18, rb[2] - rx - 34)
        reveal = int(clamp((t - 11.05) / 1.45) * len(answer))
        remaining = reveal
        for idx, line in enumerate(lines):
            shown = line[: max(0, min(len(line), remaining))]
            remaining -= len(line) + 1
            d.text((rx, ay + 24 + idx * 25), shown, font=F18, fill=alpha((215, 222, 225), int(245 * a)))

    input_y = rb[3] - int(154 * scale)
    round_rect(d, (rx, input_y, rb[2] - 28, input_y + 48), 7, alpha((7, 11, 16), int(255 * a)), alpha(BORDER, int(210 * a)), 1)
    input_label = typed[:typed_count] if t < 9.5 else ""
    if input_label:
        d.text((rx + 14, input_y + 13), input_label, font=F16, fill=alpha(INK, int(250 * a)))
        if int(t * 3) % 2:
            cursor_x = rx + 14 + d.textlength(input_label, font=F16) + 3
            d.line((cursor_x, input_y + 12, cursor_x, input_y + 35), fill=alpha(GREEN, int(255 * a)), width=2)
    else:
        placeholder = "Ask Quark..." if not (recovering and not resume_done) else "Resume required"
        d.text((rx + 14, input_y + 13), placeholder, font=F16, fill=alpha(MUTED, int(175 * a)))

    buttons_y = input_y + 59
    button_color = GREEN if t < warning_start or resume_done else BORDER
    round_rect(d, (rx, buttons_y, rx + 104, buttons_y + 42), 7, alpha(button_color, int(50 * a)), alpha(button_color, int(150 * a)), 1)
    centered_text(d, buttons_y + 10, "ASK", F16, alpha(BG if button_color == GREEN else MUTED, int(255 * a)), rx + 52)
    round_rect(d, (rx + 116, buttons_y, rx + 226, buttons_y + 42), 7, alpha(BORDER, int(55 * a)), alpha(BORDER, int(180 * a)), 1)
    centered_text(d, buttons_y + 10, "MUTE", F16, alpha(MUTED, int(245 * a)), rx + 171)
    round_rect(d, (rx + 238, buttons_y, rb[2] - 28, buttons_y + 42), 7, alpha(BORDER, int(55 * a)), alpha(BORDER, int(180 * a)), 1)
    centered_text(d, buttons_y + 10, "CANCEL", F16, alpha(MUTED, int(245 * a)), (rx + 238 + rb[2] - 28) / 2)

    second_y = buttons_y + 51
    recal_x1 = rx + 160
    round_rect(d, (rx, second_y, recal_x1, second_y + 42), 7, alpha(BORDER, int(55 * a)), alpha(BORDER, int(180 * a)), 1)
    centered_text(d, second_y + 10, "RECALIBRATE", F12, alpha(MUTED, int(245 * a)), (rx + recal_x1) / 2)
    resume_x = recal_x1 + 12
    resume_color = GREEN if recovering and not resume_done else BORDER
    glow = pulse(t, 27.05, 0.85) if recovering and not resume_done else 0
    if glow:
        gd = ImageDraw.Draw(im)
        gd.rounded_rectangle((resume_x - 5, second_y - 5, rb[2] - 23, second_y + 47), radius=10, outline=alpha(GREEN, int(180 * glow)), width=4)
    round_rect(d, (resume_x, second_y, rb[2] - 28, second_y + 42), 7, alpha(resume_color, int(48 * a)), alpha(resume_color, int(175 * a)), 1)
    centered_text(d, second_y + 10, "RESUME", F16, alpha(BG if resume_color == GREEN else MUTED, int(255 * a)), (resume_x + rb[2] - 28) / 2)

    # Product proof callout while the local answer is generated.
    proof_a = fade_window(t, 10.6, 15.0, 0.45) * a
    if proof_a:
        px, py = x0 + 36, y0 - 77
        round_rect(d, (px, py, px + 555, py + 54), 27, alpha((10, 26, 24), int(230 * proof_a)), alpha(GREEN, int(100 * proof_a)), 1)
        d.text((px + 24, py + 15), "QWEN 0.5B  ·  LOOPBACK ONLY  ·  NO CLOUD", font=M16, fill=alpha(GREEN, int(255 * proof_a)))

    # Narrative bridge: the product's central idea.
    bridge_a = fade_window(t, 15.0, 17.7, 0.45)
    if bridge_a:
        veil = Image.new("RGBA", (W, H), (3, 6, 9, int(210 * bridge_a)))
        im.alpha_composite(veil)
        d = ImageDraw.Draw(im)
        centered_text(d, 432, "BUT ATTENTION", F84, alpha(INK, int(255 * bridge_a)))
        centered_text(d, 528, "COMES FIRST.", F84, alpha(GREEN, int(255 * bridge_a)))
        centered_text(d, 655, "Safety logic stays deterministic—and outside the language model.", F22, alpha(MUTED, int(255 * bridge_a)))

    # The actual app uses a plain, full-width high-contrast warning overlay.
    warn_a = fade_window(t, warning_start, warning_end, 0.15)
    if warn_a:
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.rectangle((x0, y0, x1, y1), fill=(105, 7, 13, int(247 * warn_a)))
        band_y = y0 + int(dh * 0.36)
        od.rectangle((x0, band_y, x1, band_y + int(dh * 0.28)), fill=(192, 22, 32, int(255 * warn_a)))
        centered_text(od, band_y + 61, "PLEASE FOCUS ON THE ROAD.", F56, alpha((255, 255, 255), int(255 * warn_a)))
        centered_text(od, band_y + 135, "CONVERSATION PREEMPTED", M18, alpha((255, 219, 221), int(235 * warn_a)))
        im.alpha_composite(overlay)
        d = ImageDraw.Draw(im)
        metric_a = smooth((t - 21.15) / 0.45) * smooth((23.65 - t) / 0.4)
        if metric_a:
            round_rect(d, (W / 2 - 255, y1 + 28, W / 2 + 255, y1 + 90), 31, alpha((35, 9, 13), int(230 * metric_a)), alpha(RED, int(120 * metric_a)), 1)
            centered_text(d, y1 + 46, "3.45 ms  TO FIRST WARNING WRITE*", M16, alpha(RED, int(255 * metric_a)))

    recover_a = fade_window(t, 24.55, 29.8, 0.5)
    if recover_a and not resume_done:
        round_rect(d, (x0 + 30, y1 + 24, x0 + 675, y1 + 83), 29, alpha((21, 28, 29), int(235 * recover_a)), alpha(AMBER, int(120 * recover_a)), 1)
        d.ellipse((x0 + 53, y1 + 45, x0 + 65, y1 + 57), fill=alpha(AMBER, int(255 * recover_a)))
        d.text((x0 + 82, y1 + 40), "FOCUSED AGAIN  ·  EXPLICIT RESUME REQUIRED", font=M16, fill=alpha(AMBER, int(255 * recover_a)))
    if resume_done:
        ok_a = fade_window(t, 27.55, 30.7, 0.35)
        round_rect(d, (x0 + 30, y1 + 24, x0 + 573, y1 + 83), 29, alpha((12, 33, 28), int(235 * ok_a)), alpha(GREEN, int(120 * ok_a)), 1)
        d.ellipse((x0 + 53, y1 + 45, x0 + 65, y1 + 57), fill=alpha(GREEN, int(255 * ok_a)))
        d.text((x0 + 82, y1 + 40), "CONVERSATION READY  ·  DRIVER IN CONTROL", font=M16, fill=alpha(GREEN, int(255 * ok_a)))

    foot_a = fade_window(t, 21.1, 23.9, 0.3)
    if foot_a:
        d.text((W - 565, H - 48), "* representative observed target run", font=F12, fill=alpha(MUTED, int(170 * foot_a)))
    return im


def draw_pillars(t: float) -> Image.Image:
    im = backdrop(t)
    d = ImageDraw.Draw(im)
    enter = ease_out((t - 30.15) / 0.85)
    leave = smooth((36.7 - t) / 0.55)
    a = enter * leave
    if a <= 0:
        return im
    tracking_text(d, (132, 118), "WHY QUARK", F16, alpha(GREEN, int(255 * a)), 4)
    d.text((126, 160), "ASSISTANCE THAT", font=F68, fill=alpha(INK, int(255 * a)))
    d.text((126, 235), "YIELDS TO SAFETY.", font=F68, fill=alpha(GREEN, int(255 * a)))

    cards = [
        ("01", "LOCAL", "Qwen, Whisper, TFLite, and speech output stay on the Raspberry Pi.", GREEN),
        ("02", "DETERMINISTIC", "Fixed safety states and warnings never depend on an LLM response.", RED),
        ("03", "SUPERVISED", "QNX priorities and independent processes keep safety in command.", CYAN),
    ]
    card_w, card_h, gap = 522, 410, 34
    start_x, y = 126, 430
    for idx, (num, title, body, color) in enumerate(cards):
        ca = a * smooth((t - (30.55 + idx * 0.22)) / 0.55)
        x = start_x + idx * (card_w + gap)
        yy = y + int((1 - ease_out((t - (30.55 + idx * 0.22)) / 0.75)) * 30)
        round_rect(d, (x, yy, x + card_w, yy + card_h), 22, alpha(PANEL, int(240 * ca)), alpha(BORDER, int(190 * ca)), 1)
        d.text((x + 34, yy + 30), num, font=M16, fill=alpha(color, int(255 * ca)))
        d.line((x + 34, yy + 69, x + card_w - 34, yy + 69), fill=alpha(color, int(110 * ca)), width=2)
        d.text((x + 34, yy + 112), title, font=F38, fill=alpha(INK, int(255 * ca)))
        lines = wrap_text(d, body, F20, card_w - 68)
        for li, line in enumerate(lines):
            d.text((x + 34, yy + 191 + li * 32), line, font=F20, fill=alpha(MUTED, int(240 * ca)))
        atom_mark(d, x + card_w - 74, yy + card_h - 71, 34, int(125 * ca))
    return im


def draw_outro(t: float) -> Image.Image:
    im = backdrop(t)
    d = ImageDraw.Draw(im)
    enter = ease_out((t - 35.85) / 0.95)
    a = enter
    atom_mark(d, W / 2, 330 - (1 - enter) * 32, 100, int(255 * a))
    centered_text(d, 455, "QUARK", F112, alpha(INK, int(255 * a)))
    centered_text(d, 588, "FULLY LOCAL. DETERMINISTIC SAFETY. BUILT ON QNX.", F22, alpha(MUTED, int(255 * a)))
    line = int(500 * smooth((t - 36.7) / 0.8))
    d.line((W / 2 - line / 2, 655, W / 2 + line / 2, 655), fill=alpha(GREEN, int(150 * a)), width=2)
    centered_text(d, 716, "THE LOCAL ASSISTANT THAT KNOWS WHEN TO STOP TALKING.", F18, alpha(GREEN, int(255 * a)))
    return im


def render_frame(t: float) -> Image.Image:
    if t < 5.15:
        return draw_intro(t)
    if t < 30.25:
        return draw_app(t)
    if t < 35.85:
        return draw_pillars(t)
    # Crossfade the pillars into the final lockup.
    if t < 36.65:
        p = smooth((t - 35.85) / 0.8)
        return Image.blend(draw_pillars(t), draw_outro(t), p)
    return draw_outro(t)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        rate = handle.getframerate()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit PCM warning, got {width * 8}-bit")
    data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def add_tone(track: np.ndarray, rate: int, start: float, duration: float, freq: float, amp: float, decay: float = 2.8) -> None:
    a = int(start * rate)
    n = min(int(duration * rate), len(track) - a)
    if n <= 0:
        return
    tt = np.arange(n, dtype=np.float64) / rate
    env = np.sin(np.pi * np.minimum(tt / 0.08, 1.0) / 2) ** 2 * np.exp(-decay * tt / max(duration, 0.01))
    tone = np.sin(2 * np.pi * freq * tt) + 0.28 * np.sin(2 * np.pi * freq * 2 * tt)
    track[a : a + n] += (amp * env * tone).astype(np.float32)


def add_whoosh(track: np.ndarray, rate: int, start: float, duration: float, amp: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    a = int(start * rate)
    n = min(int(duration * rate), len(track) - a)
    if n <= 0:
        return
    noise = rng.normal(0, 1, n).astype(np.float32)
    # A simple low-passed noise sweep with a cinematic bell envelope.
    smooth_noise = np.convolve(noise, np.ones(45, dtype=np.float32) / 45, mode="same")
    x = np.linspace(0, 1, n, endpoint=False)
    env = np.sin(np.pi * x) ** 1.7
    track[a : a + n] += smooth_noise * env * amp


def build_audio(path: Path) -> None:
    rate = 48_000
    n = int(DURATION * rate)
    t = np.arange(n, dtype=np.float64) / rate
    music = np.zeros(n, dtype=np.float32)

    # Slow evolving pad: four suspended chords, intentionally understated so
    # the production warning remains the unmistakable sonic focal point.
    chords = [
        (55.00, 82.41, 110.00, 146.83),
        (49.00, 73.42, 98.00, 130.81),
        (61.74, 92.50, 123.47, 164.81),
        (46.25, 69.30, 92.50, 123.47),
    ]
    section = 8.0
    for idx, chord in enumerate(chords * 2):
        start = idx * section
        if start >= DURATION:
            break
        a = int(start * rate)
        b = min(n, int((start + section + 1.5) * rate))
        tt = np.arange(b - a, dtype=np.float64) / rate
        env = np.minimum(tt / 1.3, 1.0) * np.minimum((b - a) / rate - tt, 1.3) / 1.3
        env = np.clip(env, 0, 1) ** 1.4
        chord_wave = np.zeros_like(tt)
        for j, freq in enumerate(chord):
            drift = 0.20 * np.sin(2 * np.pi * (0.035 + j * 0.005) * tt + j)
            chord_wave += np.sin(2 * np.pi * freq * tt + drift) / (2.8 + j * 0.7)
            chord_wave += 0.18 * np.sin(2 * np.pi * freq * 2.0 * tt + 0.4 * j) / (2.8 + j * 0.7)
        music[a:b] += (0.085 * env * chord_wave).astype(np.float32)

    # Pulse/arpeggio gives the edit forward motion without sounding like stock music.
    arp = np.zeros_like(music)
    arp_notes = [220.0, 293.66, 329.63, 440.0, 246.94, 329.63, 369.99, 493.88]
    for k, start in enumerate(np.arange(2.0, DURATION - 2.0, 0.5)):
        if 20.3 < start < 23.8:
            continue
        add_tone(arp, rate, float(start), 0.42, arp_notes[k % len(arp_notes)], 0.028, 5.6)
    music += arp

    # Edit accents and interface feedback.
    add_whoosh(music, rate, 4.85, 1.2, 0.34, 11)
    add_whoosh(music, rate, 14.75, 1.4, 0.30, 19)
    add_whoosh(music, rate, 29.95, 1.2, 0.30, 23)
    add_whoosh(music, rate, 35.45, 1.4, 0.28, 29)
    add_tone(music, rate, 10.95, 1.4, 659.25, 0.07, 4.6)
    add_tone(music, rate, 10.97, 1.4, 880.00, 0.045, 4.7)
    add_tone(music, rate, 27.55, 1.3, 523.25, 0.065, 4.3)
    add_tone(music, rate, 27.67, 1.3, 783.99, 0.045, 4.3)
    add_tone(music, rate, 20.43, 1.8, 46.25, 0.24, 2.2)

    rng = np.random.default_rng(7)
    for idx in range(len("Explain mutexes simply.")):
        start = 7.0 + idx * (1.85 / len("Explain mutexes simply."))
        a = int(start * rate)
        count = int(0.022 * rate)
        click = rng.normal(0, 1, count).astype(np.float32)
        click *= np.exp(-np.linspace(0, 8, count)).astype(np.float32) * 0.015
        music[a : a + count] += click

    # Duck the score around the safety message.
    duck = np.ones(n, dtype=np.float32)
    duck_start, duck_end = int(20.45 * rate), int(23.15 * rate)
    edge = int(0.22 * rate)
    duck[duck_start:duck_end] = 0.20
    duck[duck_start - edge : duck_start] = np.linspace(1.0, 0.20, edge, dtype=np.float32)
    duck[duck_end : duck_end + edge] = np.linspace(0.20, 1.0, edge, dtype=np.float32)
    music *= duck

    warning, warning_rate = read_wav(REPO / "cockpit-assistant/assets/warnings/not-focused.wav")
    warning_t = np.arange(int(len(warning) * rate / warning_rate), dtype=np.float64) / rate
    warning_resampled = np.interp(warning_t, np.arange(len(warning)) / warning_rate, warning).astype(np.float32)
    warning_start = int(20.72 * rate)
    warning_end = min(n, warning_start + len(warning_resampled))
    music[warning_start:warning_end] += warning_resampled[: warning_end - warning_start] * 0.90

    # Gentle master shaping and stereo width.
    music = np.tanh(music * 1.18) * 0.86
    delay = int(0.012 * rate)
    left = music.copy()
    right = music.copy()
    right[delay:] = 0.92 * music[delay:] + 0.08 * music[:-delay]
    stereo = np.stack([left, right], axis=1)
    pcm = np.int16(np.clip(stereo, -1, 1) * 32767)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())


def render_video(video_path: Path, poster_path: Path, audio_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required")

    silent = WORK / "quark-product-demo.silent.mp4"
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(silent),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    frames = int(DURATION * FPS)
    for frame_idx in range(frames):
        t = frame_idx / FPS
        frame = render_frame(t).convert("RGB")
        if frame_idx == int(37.45 * FPS):
            poster_path.parent.mkdir(parents=True, exist_ok=True)
            frame.save(poster_path, optimize=True)
        try:
            proc.stdin.write(frame.tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError("ffmpeg stopped while receiving video frames") from exc
        if frame_idx % (FPS * 4) == 0:
            print(f"rendering {t:4.0f}s / {DURATION:.0f}s", file=sys.stderr)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg video encode failed")

    mux = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-i",
            str(silent),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(video_path),
        ],
        check=False,
    )
    if mux.returncode != 0:
        raise RuntimeError("ffmpeg audio mux failed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "quark-product-demo.mp4")
    parser.add_argument("--poster", type=Path, default=ROOT / "quark-product-demo-poster.png")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    audio = WORK / "quark-product-demo.wav"
    print("building soundtrack", file=sys.stderr)
    build_audio(audio)
    print("rendering motion film", file=sys.stderr)
    render_video(args.output.resolve(), args.poster.resolve(), audio)
    print(f"wrote {args.output.resolve()}", file=sys.stderr)
    print(f"wrote {args.poster.resolve()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

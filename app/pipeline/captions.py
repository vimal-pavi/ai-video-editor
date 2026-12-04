"""Captions and on-screen headlines, drawn with Pillow instead of ffmpeg's libass.

Why: many ffmpeg builds (including Homebrew's default formula) ship without libass, so the `subtitles` filter
does not exist. Here every visible state of the text layer is drawn as a transparent full-frame PNG, the PNGs are
listed with their durations in an ffconcat file, and the renderer lays that single stream over the video with the
`overlay` filter, which every ffmpeg build has. Fonts are bundled (Inter, OFL licence) so text looks the same on
every machine.

Motion graphics: every caption group gets an animation (pop_bounce, slide_up, drop_in, zoom_slam, wiggle,
fade_rise, word_reveal, highlight_box, shake ...) chosen from the video's vibe, rotating so captions never feel
samey; emphasis words get an impact treatment (big, centred, highlight colour, shake). Each animation also emits a
matching sound-effect cue (pop, boing, whoosh, impact, chime ...) that the renderer mixes in. Animations are
sampled as short sequences of states.
"""
from __future__ import annotations

import math

import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..models import CaptionStyle

log = logging.getLogger("ave.captions")

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
ANIM_STEP = 0.04  # seconds between sampled animation states (25 per second)

PRESETS = {
    "bold_pop": dict(bold=True, outline=6, shadow=0, upper=True, pop=True, box=False, karaoke=True),
    "karaoke_highlight": dict(bold=True, outline=5, shadow=0, upper=True, pop=False, box=False, karaoke=True),
    "clean_minimal": dict(bold=False, outline=2, shadow=1, upper=False, pop=False, box=False, karaoke=False),
    "beauty_soft": dict(bold=False, outline=0, shadow=2, upper=False, pop=False, box=False, karaoke=False),
    "edu_boxed": dict(bold=True, outline=0, shadow=0, upper=False, pop=False, box=True, karaoke=True),
    # premium UGC look: sentence case, words appear as they are spoken, the current word sits in a white pill
    "pill_clean": dict(bold=False, outline=0, shadow=2, upper=False, pop=False, box=False, karaoke=False),
}

# Fallbacks for scripts Inter does not cover (e.g. Hindi). First existing file wins.
_DEVANAGARI_FONTS = [
    "/System/Library/Fonts/Kohinoor.ttc",
    "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
    "/System/Library/Fonts/Supplemental/ITFDevanagari.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    "C:/Windows/Fonts/Nirmala.ttf",
]
_WIDE_FONTS = [
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialuni.ttf",
    "C:/Windows/Fonts/seguisym.ttf",
]
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_NON_LATIN = re.compile(r"[^\u0000-\u024F\u2000-\u206F\u20A0-\u20CF]")

_font_cache: dict[tuple, ImageFont.FreeTypeFont] = {}


def _first_existing(paths: list[str]) -> str | None:
    return next((p for p in paths if os.path.exists(p)), None)


def _font(size: int, bold: bool, text: str = "") -> ImageFont.FreeTypeFont:
    custom = os.getenv("AVE_CAPTION_FONT_FILE")
    path: str | None = None
    if _DEVANAGARI.search(text):
        path = _first_existing(_DEVANAGARI_FONTS)
    elif _NON_LATIN.search(text):
        path = _first_existing(_WIDE_FONTS)
    if path is None:
        path = custom if custom and os.path.exists(custom) else str(FONT_DIR / ("Inter-ExtraBold.otf" if bold else "Inter-Regular.otf"))
    key = (path, size)
    if key not in _font_cache:
        try:
            _font_cache[key] = ImageFont.truetype(path, size)
        except OSError:
            log.warning("font %s unusable, falling back to bundled Inter", path)
            _font_cache[key] = ImageFont.truetype(str(FONT_DIR / "Inter-ExtraBold.otf"), size)
    return _font_cache[key]


def _rgb(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    h = (hex_color or "#FFFFFF").lstrip("#")
    if len(h) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        h = "FFFFFF"
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha


# ----------------------------------------------------------------------------------- text blocks
@dataclass(frozen=True)
class Block:
    """One piece of text on screen: a caption group, a headline or a CTA button."""
    tokens: tuple[tuple[str, str, bool, str], ...]  # (word, hex colour, visible, box colour or "")
    size: int                            # font px
    bold: bool
    outline: int
    outline_color: str
    shadow: int
    box: bool                            # translucent dark box behind each line
    position: str                        # top / middle / lower_third / bottom
    margin: int                          # px from the anchored edge
    max_width: int
    button: str = ""                     # solid rounded button behind the whole block (CTA)


def _tok(text: str, color: str, visible: bool = True, box: str = "") -> tuple[str, str, bool, str]:
    return (text, color, visible, box)


def _draw_block(b: Block) -> Image.Image:
    """Render a block at scale 1 on a tight transparent canvas."""
    space = _font(b.size, b.bold).getlength(" ")
    words = [(t, c, v, bx, _font(b.size, b.bold, t)) for t, c, v, bx in b.tokens]
    lines: list[list[tuple]] = [[]]
    width = 0.0
    for t, c, v, bx, f in words:
        wl = f.getlength(t)
        if lines[-1] and width + space + wl > b.max_width:
            lines.append([])
            width = 0.0
        width += (space if lines[-1] else 0) + wl
        lines[-1].append((t, c, v, bx, f, wl))
    asc, desc = _font(b.size, b.bold).getmetrics()
    line_h = int((asc + desc) * 1.08)
    pad = b.outline + b.shadow * 3 + (int(b.size * 0.28) if (b.box or b.button) else 0) + int(b.size * 0.12) + 4
    line_ws = [sum(x[-1] for x in ln) + space * (len(ln) - 1) for ln in lines]
    W = int(max(line_ws) + 2 * pad + (b.size * 0.6 if b.button else 0))
    H = int(line_h * len(lines) + 2 * pad)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if b.button:
        d.rounded_rectangle([2, 2, W - 3, H - 3], radius=int(H * 0.45 if len(lines) == 1 else b.size * 0.4),
                            fill=_rgb(b.button), outline=(255, 255, 255, 230), width=max(2, b.size // 18))
    if b.box:
        bp = int(b.size * 0.22)
        for i, lw in enumerate(line_ws):
            x0 = (W - lw) / 2 - bp
            y0 = pad + i * line_h - bp * 0.4
            d.rounded_rectangle([x0, y0, x0 + lw + 2 * bp, y0 + line_h + bp * 0.5], radius=int(b.size * 0.18),
                                fill=(0, 0, 0, 160))
    # per-word highlight boxes (karaoke box)
    for i, ln in enumerate(lines):
        x = (W - line_ws[i]) / 2
        y = pad + i * line_h
        for t, c, v, bx, f, wl in ln:
            if v and bx:
                px = b.size * 0.14
                d.rounded_rectangle([x - px, y + line_h * 0.02, x + wl + px, y + line_h * 0.98],
                                    radius=int(b.size * 0.2), fill=_rgb(bx))
            x += wl + space

    def put(layer: Image.Image, color_of, stroke: int, offset: tuple[int, int] = (0, 0), skip_boxed=False) -> None:
        dd = ImageDraw.Draw(layer)
        for i, ln in enumerate(lines):
            x = (W - line_ws[i]) / 2 + offset[0]
            y = pad + i * line_h + offset[1]
            for t, c, v, bx, f, wl in ln:
                if v and not (skip_boxed and bx):
                    st = 0 if (bx or b.button) else stroke
                    dd.text((x, y), t, font=f, fill=color_of(c), stroke_width=st,
                            stroke_fill=_rgb(b.outline_color) if st else None)
                x += wl + space

    if b.shadow:
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        put(sh, lambda c: (0, 0, 0, 170), b.outline, (b.shadow * 2, b.shadow * 2), skip_boxed=True)
        img = Image.alpha_composite(img, sh.filter(ImageFilter.GaussianBlur(b.shadow * 1.5)))
    put(img, lambda c: _rgb(c), b.outline)
    return img


# ----------------------------------------------------------------------------------- animation curves
def _ease_out_cubic(k: float) -> float:
    return 1 - (1 - min(max(k, 0), 1)) ** 3


def _ease_out_back(k: float) -> float:
    k = min(max(k, 0), 1)
    c1 = 1.70158
    return 1 + (c1 + 1) * (k - 1) ** 3 + c1 * (k - 1) ** 2


def _ease_out_bounce(k: float) -> float:
    k = min(max(k, 0), 1)
    n, d = 7.5625, 2.75
    if k < 1 / d:
        return n * k * k
    if k < 2 / d:
        k -= 1.5 / d
        return n * k * k + 0.75
    if k < 2.5 / d:
        k -= 2.25 / d
        return n * k * k + 0.9375
    k -= 2.625 / d
    return n * k * k + 0.984375


ANIM_LEN = {"pop_bounce": 0.4, "pop": 0.21, "slide_up": 0.3, "drop_in": 0.5, "zoom_slam": 0.45, "wiggle": 0.55,
            "fade_rise": 0.32, "fade": 0.12, "shake": 0.4, "cap_pop": 0.09, "cap_fade": 0.06, "highlight_box": 0.25,
            "word_reveal": 0.2, "pill_reveal": 0.18, "callout": 0.55}


@dataclass
class Event:
    a: float
    b: float
    block: Block
    anim: str = "none"
    layer: int = 0            # higher draws on top
    t0: float | None = None   # animation origin (shared by the per-word events of one caption group)

    def origin(self) -> float:
        return self.a if self.t0 is None else self.t0

    def anim_len(self) -> float:
        if self.anim == "pulse":
            return self.b - self.origin()
        return ANIM_LEN.get(self.anim, 0.0)

    def state(self, t: float) -> tuple[float, float, float, float, float]:
        """(scale, alpha, dx, dy, rotation_deg) at absolute time t; dx/dy as a fraction of the block size."""
        dt = t - self.origin()
        a = self.anim
        if a == "pop_bounce" and dt < 0.4:
            return 1 - 0.45 * math.exp(-dt * 13) * math.cos(dt * 26), min(1.0, dt / 0.05 + 0.2), 0, 0, 0
        if a == "pop":
            if dt < 0.12:
                return 0.55 + (1.12 - 0.55) * dt / 0.12, 1.0, 0, 0, 0
            if dt < 0.21:
                return 1.12 - 0.12 * (dt - 0.12) / 0.09, 1.0, 0, 0, 0
        if a in ("slide_up", "highlight_box") and dt < ANIM_LEN[a]:
            k = dt / ANIM_LEN[a]
            return 1, min(1.0, k * 2.5), 0, 0.7 * (1 - _ease_out_back(k)), 0
        if a == "drop_in" and dt < 0.5:
            return 1, min(1.0, dt / 0.08 + 0.1), 0, -1.1 * (1 - _ease_out_bounce(dt / 0.5)), 0
        if a == "zoom_slam" and dt < 0.45:
            if dt < 0.1:
                return 2.2 - 1.2 * (dt / 0.1) ** 2, min(1.0, dt / 0.04 + 0.3), 0, 0, 0
            u = dt - 0.1
            return 1, 1, 0.035 * math.exp(-u * 11) * math.sin(u * 95), 0.02 * math.exp(-u * 11) * math.sin(u * 71), 0
        if a == "wiggle" and dt < 0.55:
            return 1 + 0.18 * math.exp(-dt * 12), min(1.0, dt / 0.05 + 0.2), 0, 0, 10 * math.exp(-dt * 6) * math.sin(dt * 32)
        if a == "fade_rise" and dt < 0.32:
            k = _ease_out_cubic(dt / 0.32)
            return 1, max(k, 0.05), 0, 0.35 * (1 - k), 0
        if a == "fade" and dt < 0.12:
            return 1, max(dt / 0.12, 0.05), 0, 0, 0
        if a == "shake" and dt < 0.4:
            e = math.exp(-dt * 9)
            return 1 + 0.08 * e, 1, 0.045 * e * math.sin(dt * 75), 0.025 * e * math.sin(dt * 57), 3 * e * math.sin(dt * 40)
        if a == "word_reveal" and dt < 0.2:
            return 1, max(dt / 0.08, 0.1), 0, 0.1 * (1 - _ease_out_cubic(dt / 0.2)), 0
        if a == "pill_reveal" and dt < 0.18:
            k = _ease_out_cubic(dt / 0.18)
            return 0.96 + 0.04 * k, max(k, 0.05), 0, 0.12 * (1 - k), 0
        if a == "callout":
            return min(1.0, max(dt, 0.0) / 0.55), 1, 0, 0, 0
        if a == "cap_pop" and dt < 0.09:
            return 1.12 - 0.12 * dt / 0.09, 1.0, 0, 0, 0
        if a == "cap_fade" and dt < 0.06:
            return 1, max(dt / 0.06, 0.05), 0, 0, 0
        if a == "pulse":
            if dt < 0.4:
                return 1 - 0.45 * math.exp(-dt * 13) * math.cos(dt * 26), min(1.0, dt / 0.05 + 0.2), 0, 0, 0
            return 1 + 0.055 * math.sin(2 * math.pi * 1.4 * (dt - 0.4)), 1, 0, 0, 0
        return 1, 1, 0, 0, 0


def _place(frame: Image.Image, img: Image.Image, b: Block, scale: float, alpha: float, dx: float, dy: float,
           rot: float) -> None:
    W, H = frame.size
    bw, bh = img.size
    if abs(scale - 1) > 1e-3:
        img = img.resize((max(1, int(bw * scale)), max(1, int(bh * scale))), Image.LANCZOS)
    if abs(rot) > 0.05:
        img = img.rotate(rot, resample=Image.BICUBIC, expand=True)
    if alpha < 0.999:
        img.putalpha(img.getchannel("A").point(lambda v: int(v * alpha)))
    # anchor on the unscaled block so scaling/rotation happens around its centre
    cx = W // 2 + int(dx * bw)
    if b.position == "top":
        cy = b.margin + bh // 2
    elif b.position == "middle":
        cy = H // 2 + b.margin  # margin = offset from centre (used to dodge a centred headline)
    else:  # lower_third / bottom anchor to the bottom edge
        cy = H - b.margin - bh // 2
    cy += int(dy * bh)
    x, y = cx - img.width // 2, cy - img.height // 2
    # crop whatever falls outside the frame (big slams/drops)
    sx, sy = max(0, -x), max(0, -y)
    ex, ey = min(img.width, W - x), min(img.height, H - y)
    if ex > sx and ey > sy:
        frame.alpha_composite(img.crop((sx, sy, ex, ey)), (x + sx, y + sy))


# ----------------------------------------------------------------------------------- pointer callouts
@dataclass(frozen=True)
class Callout:
    """A benefit label pinned to the subject: translucent pill, thin line, ring dot on the subject."""
    text: str
    ax: int     # anchor (subject) in output pixels
    ay: int
    size: int   # label font px


def _draw_callout(frame: Image.Image, c: Callout, k: float) -> None:
    """k = animation progress 0..1: label fades/scales in, then the line draws down, then the dot pops."""
    W, H = frame.size
    font = _font(c.size, True, c.text)
    tw = font.getlength(c.text)
    asc, desc = font.getmetrics()
    padx, pady = int(c.size * 0.6), int(c.size * 0.38)
    bw, bh = int(tw + 2 * padx), int(asc + desc + 2 * pady)
    m = int(W * 0.04)
    cx = int(min(max(c.ax, bw / 2 + m), W - bw / 2 - m))
    gap = int(H * 0.11)
    above = c.ay - gap - bh >= int(H * 0.06)
    top = c.ay - gap - bh if above else c.ay + gap
    top = int(min(max(top, int(H * 0.04)), H - bh - int(H * 0.04)))
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    a_label = _ease_out_cubic(k / 0.45)
    # label (drawn on its own canvas so it can scale in)
    lab = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    ld = ImageDraw.Draw(lab)
    ld.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=int(bh * 0.32), fill=(28, 28, 30, 150),
                         outline=(255, 255, 255, 60), width=max(1, c.size // 22))
    ld.text((padx, pady), c.text, font=font, fill=(255, 255, 255, 255))
    sc = 0.86 + 0.14 * a_label
    if sc < 0.999:
        lab = lab.resize((max(1, int(bw * sc)), max(1, int(bh * sc))), Image.LANCZOS)
    if a_label < 0.999:
        lab.putalpha(lab.getchannel("A").point(lambda v: int(v * a_label)))
    # line from the label edge to the dot
    lw = max(2, c.size // 13)
    r = max(5, int(c.size * 0.34))
    y0 = top + bh if above else top
    y1 = c.ay - r if above else c.ay + r
    kl = min(1.0, max(0.0, (k - 0.3) / 0.4))
    if kl > 0:
        ye = y0 + (y1 - y0) * _ease_out_cubic(kl)
        d.line([(c.ax if abs(c.ax - cx) < bw / 2 else cx, y0), (c.ax, ye)], fill=(255, 255, 255, 235), width=lw)
    kd = min(1.0, max(0.0, (k - 0.62) / 0.38))
    if kd > 0:
        rr = r * (0.6 + 0.4 * _ease_out_back(kd))
        d.ellipse([c.ax - rr - 2, c.ay - rr - 2, c.ax + rr + 2, c.ay + rr + 2], outline=(0, 0, 0, 70), width=lw)
        d.ellipse([c.ax - rr, c.ay - rr, c.ax + rr, c.ay + rr], outline=(255, 255, 255, 240), width=lw)
        ri = rr * 0.42
        d.ellipse([c.ax - ri, c.ay - ri, c.ax + ri, c.ay + ri], fill=(255, 255, 255, 250))
    layer.alpha_composite(lab, (int(cx - lab.width / 2), int(top + (bh - lab.height) / 2)))
    frame.alpha_composite(layer)


# ----------------------------------------------------------------------------------- styling by vibe
VIBE_ANIMS = {
    "fun": ["pop_bounce", "slide_up", "wiggle", "drop_in", "highlight_box"],
    "hype": ["zoom_slam", "pop_bounce", "shake", "slide_up"],
    "clean": ["fade_rise", "slide_up"],
    "luxury": ["fade_rise", "word_reveal"],
    "educational": ["slide_up", "highlight_box", "fade_rise"],
    "emotional": ["fade_rise", "word_reveal"],
    "ugc": ["pill_reveal"],
}
VIBE_PALETTE = {
    "fun": ["#FFD400", "#FF4FA3", "#3DF2FF", "#7CFF6B"],
    "hype": ["#FFE600", "#FF3B30", "#00E5FF"],
    "clean": [],
    "luxury": ["#E8C77E"],
    "educational": ["#FFD400", "#4FC3FF"],
    "emotional": ["#FFE3B3"],
    "ugc": ["#FFFFFF"],
}
# animation -> sound effect, per vibe. None = silent. "headline"/"cta"/"emphasis" are special keys.
SFX_MAP = {
    "fun": {"pop_bounce": "pop", "slide_up": "bubble", "wiggle": "boing", "drop_in": "boing", "highlight_box": "click",
            "zoom_slam": "impact", "shake": "boing", "headline": "swoosh_up", "cta": "chime", "emphasis": "impact"},
    "hype": {"zoom_slam": "impact", "pop_bounce": "click", "shake": "impact", "slide_up": "whoosh",
             "headline": "impact", "cta": "sparkle", "emphasis": "impact"},
    "clean": {"slide_up": "whoosh", "headline": "whoosh", "cta": "ding", "emphasis": "ding"},
    "luxury": {"headline": "sparkle", "cta": "chime", "emphasis": "sparkle"},
    "educational": {"highlight_box": "click", "slide_up": "bubble", "headline": "swoosh_up", "cta": "ding",
                    "emphasis": "ding"},
    "emotional": {"headline": "swoosh_up", "cta": "chime", "emphasis": "chime"},
    "ugc": {"cta": "ding"},  # testimonial/UGC: no cartoon sounds
}
SOFT_VIBES = {"clean", "luxury", "emotional", "ugc"}
LEGACY_ANIM = {"pop": "pop_bounce", "fade": "fade_rise", "none": "none"}


def _norm(word: str) -> str:
    return re.sub(r"[^\w']", "", word.lower())


def build_events(cap: CaptionStyle, words: list[tuple[str, float, float]], overlays: list[dict],
                 w: int, h: int, burn_captions: bool, cta: dict | None = None, callouts: list[dict] | None = None,
                 breaks: list[float] | None = None) -> tuple[list[Event], list[tuple[float, str, float]]]:
    """Returns (events to draw, sound-effect cues as (time, kind, gain_db))."""
    p = PRESETS.get(cap.preset, PRESETS["bold_pop"])
    vibe = getattr(cap, "vibe", "fun") or "fun"
    sfx_on = getattr(cap, "sfx", True)
    base_db = max(-20.0, min(-3.0, getattr(cap, "sfx_volume_db", -9.0))) - (4 if vibe in SOFT_VIBES else 0)
    smap = SFX_MAP.get(vibe, {})
    ev: list[Event] = []
    cues: list[tuple[float, str, float]] = []

    def cue(t: float, kind: str | None, boost: float = 0.0) -> None:
        if sfx_on and kind:
            cues.append((round(t, 3), kind, base_db + boost))

    for o in overlays:
        if not o.get("text", "").strip() or o["b"] <= o["a"]:
            continue
        pos = o.get("position", "middle")
        margin = {"top": int(h * 0.14), "middle": 0, "lower_third": int(h * 0.26), "bottom": int(h * 0.12)}[pos]
        hl = {_norm(x) for x in o.get("highlight", [])}
        toks = tuple(_tok(t, cap.highlight_color if _norm(t) in hl else cap.primary_color) for t in o["text"].split())
        blk = Block(toks, int(h * o.get("size", 9) / 100), True, max(3, int(h * 0.0045)), cap.outline_color,
                    max(1, int(h * 0.002)), False, pos, margin, int(w * 0.86))
        anim = LEGACY_ANIM.get(o.get("animation", "pop_bounce"), o.get("animation", "pop_bounce"))
        ev.append(Event(o["a"], o["b"], blk, anim, layer=2))
        cue(o["a"], smap.get("headline"), 2)

    for c in callouts or []:
        if c.get("text", "").strip() and c["b"] > c["a"]:
            blk = Callout(c["text"].strip()[:40], int(c["ax"]), int(c["ay"]), max(14, int(h * 0.024)))
            ev.append(Event(c["a"], c["b"], blk, "callout", layer=1))

    if cta and cta.get("text", "").strip() and cta["b"] > cta["a"]:
        toks = tuple(_tok(t, "#111111") for t in cta["text"].upper().split())
        blk = Block(toks, int(h * 0.05), True, 0, cap.outline_color, 0, False, "bottom", int(h * 0.075),
                    int(w * 0.8), button=cap.highlight_color)
        ev.append(Event(cta["a"], cta["b"], blk, "pulse", layer=3))
        cue(cta["a"], smap.get("cta"), 2)

    if burn_captions and words and cap.preset != "none":
        anims = [LEGACY_ANIM.get(a, a) for a in (getattr(cap, "animations", None) or VIBE_ANIMS.get(vibe, ["pop_bounce"]))]
        pill = cap.preset == "pill_clean"
        if pill:
            anims = ["pill_reveal"]
        palette = [c for c in (getattr(cap, "palette", None) or VIBE_PALETTE.get(vibe, [])) if re.fullmatch(r"#[0-9a-fA-F]{6}", c)]
        palette = palette or [cap.highlight_color]
        emph = {_norm(x) for x in (getattr(cap, "emphasis_words", None) or []) if _norm(x)}
        if pill or vibe == "ugc":
            emph = set()  # clean UGC look: no slammed words
        pos = cap.position
        margin = int(h * (0.22 if pos == "lower_third" else 0.08 if pos in ("top", "bottom") else 0))
        size = int(h * cap.size_pct / 100)
        n = max(1, cap.words_per_caption)
        # never let one caption group span an emphasis word plus others: split around it
        groups: list[list[tuple[str, float, float]]] = []
        cur: list[tuple[str, float, float]] = []
        cuts = sorted(breaks or [])
        words = [wd for wd in words if _norm(wd[0]) not in {"um", "uh", "erm", "hmm", "umm", "uhh"}]
        for wd in words:
            # a new caption starts at every cut, after a pause, and after a sentence end
            if cur and (wd[1] - cur[-1][2] > 0.35 or cur[-1][0].endswith((".", "?", "!"))
                        or any(cur[-1][1] < c <= wd[1] + 0.01 for c in cuts)):
                groups.append(cur)
                cur = []
            if _norm(wd[0]) in emph:
                if cur:
                    groups.append(cur)
                groups.append([wd])
                cur = []
                continue
            cur.append(wd)
            if len(cur) >= n:
                groups.append(cur)
                cur = []
        if cur:
            groups.append(cur)
        last_cue = -9.0
        k_regular = 0
        for gi, g in enumerate(groups):
            nxt = groups[gi + 1][0][1] if gi + 1 < len(groups) else None
            g_end = nxt if nxt is not None and nxt - g[-1][2] < 0.6 else g[-1][2] + 0.15
            if nxt is not None:
                g_end = min(g_end, nxt)
            if g_end <= g[0][1]:
                continue
            upper = cap.uppercase and p["upper"]
            texts = [t.upper() if upper else t for t, _, _ in g]
            is_emph = len(g) == 1 and _norm(g[0][0]) in emph
            if is_emph:
                color = palette[gi % len(palette)]
                anim = "fade_rise" if vibe in SOFT_VIBES else "zoom_slam"
                # a centred headline on screen at the same time -> slam in below it instead of on top of it
                clash = any(e.layer == 2 and e.block.position == "middle" and e.a < g_end and e.b > g[0][1]
                            for e in ev)
                blk = Block((_tok(texts[0].upper(), color),), int(size * 1.6), True, max(p["outline"], 6),
                            cap.outline_color, max(p["shadow"], 1), False, "middle",
                            int(h * 0.17) if clash else 0, int(w * 0.9))
                ev.append(Event(g[0][1], g_end, blk, anim, layer=1))
                cue(g[0][1], smap.get("emphasis"), 3)
                last_cue = g[0][1]
                continue
            anim = anims[k_regular % len(anims)]
            hl = palette[k_regular % len(palette)]
            k_regular += 1

            def block(tokens) -> Block:
                return Block(tuple(tokens), size, p["bold"], p["outline"], cap.outline_color, p["shadow"], p["box"],
                             pos, margin, int(w * 0.84))

            per_word = p["karaoke"] or anim in ("highlight_box", "word_reveal", "pill_reveal")
            if per_word:
                for wi, (_, ws, _) in enumerate(g):
                    start = g[0][1] if wi == 0 else ws
                    end = g[wi + 1][1] if wi + 1 < len(g) else g_end
                    if end <= start:
                        continue
                    toks = []
                    for k, tx in enumerate(texts):
                        if anim == "pill_reveal":
                            toks.append(_tok(tx, "#111111" if k == wi else cap.primary_color, k <= wi,
                                             "#FFFFFF" if k == wi else ""))
                        elif anim == "highlight_box":
                            toks.append(_tok(tx, "#111111" if k == wi else cap.primary_color, True, hl if k == wi else ""))
                        elif anim == "word_reveal":
                            toks.append(_tok(tx, hl if k == wi else cap.primary_color, k <= wi))
                        else:
                            toks.append(_tok(tx, hl if k == wi else cap.primary_color))
                    ev.append(Event(start, end, block(toks), anim, t0=g[0][1]))
            else:
                ev.append(Event(g[0][1], g_end, block(_tok(tx, cap.primary_color) for tx in texts), anim))
            kind = smap.get(anim)
            if kind and g[0][1] - last_cue >= 1.4:  # don't make every caption beep
                cue(g[0][1], kind)
                last_cue = g[0][1]
    return ev, cues


def build_overlay(cap: CaptionStyle, words: list[tuple[str, float, float]], overlays: list[dict], w: int, h: int,
                  burn_captions: bool, duration: float, out_dir: Path, cta: dict | None = None,
                  callouts: list[dict] | None = None, breaks: list[float] | None = None
                  ) -> tuple[Path | None, list[tuple[float, str, float]]]:
    """Write the text layer as PNG states + an ffconcat list.

    Returns (list path or None if nothing to draw, sound-effect cues)."""
    events, cues = build_events(cap, words, overlays, w, h, burn_captions, cta, callouts, breaks)
    events = [e for e in events if e.a < duration]
    if not events:
        return None, cues
    out_dir.mkdir(parents=True, exist_ok=True)
    times = {0.0, round(duration, 3)}
    for e in events:
        e.b = min(e.b, duration)
        times.update((round(e.a, 3), round(e.b, 3)))
        step = 1 / 12 if e.anim == "pulse" else ANIM_STEP
        k = max(0.0, e.a - e.origin())
        k = (math.floor(k / step) + 1) * step
        while k < e.anim_len() - 1e-6 and e.origin() + k < e.b:
            times.add(round(e.origin() + k, 3))
            k += step
    ts = sorted(t for t in times if 0 <= t <= duration)

    block_cache: dict[Block, Image.Image] = {}
    files: dict[str, str] = {}
    entries: list[tuple[str, float]] = []
    for t0, t1 in zip(ts, ts[1:]):
        if t1 - t0 < 1e-3:
            continue
        active = sorted((e for e in events if e.a <= t0 + 1e-6 and t0 < e.b - 1e-6), key=lambda e: e.layer)
        states = [(e.block, *(round(v, 3) for v in e.state(t0))) for e in active]
        key = hashlib.sha1(repr(states).encode()).hexdigest()[:16] if states else "empty"
        if key not in files:
            frame = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            for blk, scale, alpha, dx, dy, rot in states:
                if isinstance(blk, Callout):
                    _draw_callout(frame, blk, scale)
                    continue
                if blk not in block_cache:
                    block_cache[blk] = _draw_block(blk)
                _place(frame, block_cache[blk].copy(), blk, scale, alpha, dx, dy, rot)
            name = f"txt_{key}.png"
            frame.save(out_dir / name, optimize=False, compress_level=3)
            files[key] = name
        if entries and entries[-1][0] == files[key]:
            entries[-1] = (files[key], entries[-1][1] + (t1 - t0))
        else:
            entries.append((files[key], t1 - t0))
    lst = out_dir / "text.ffconcat"
    lines = ["ffconcat version 1.0"]
    for name, d in entries:
        lines += [f"file '{name}'", f"duration {d:.4f}"]
    lines.append(f"file '{entries[-1][0]}'")  # concat demuxer needs the last file repeated to honour its duration
    lst.write_text("\n".join(lines) + "\n")
    log.info("text layer: %d events, %d states, %d images, %d sfx cues", len(events), len(entries), len(files),
             len(cues))
    return lst, cues

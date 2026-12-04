"""Captions and on-screen headlines, drawn with Pillow instead of ffmpeg's libass.

Why: many ffmpeg builds (including Homebrew's default formula) ship without libass, so the `subtitles` filter
does not exist. Here every visible state of the text layer is drawn as a transparent full-frame PNG, the PNGs are
listed with their durations in an ffconcat file, and the renderer lays that single stream over the video with the
`overlay` filter, which every ffmpeg build has. Fonts are bundled (Inter, OFL licence) so text looks the same on
every machine.

Animations (pop, fade, slide-up, karaoke word highlight) are sampled as short sequences of states.
"""
from __future__ import annotations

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
    """One piece of text on screen: a caption group or a headline."""
    tokens: tuple[tuple[str, str], ...]  # (word, hex colour)
    size: int                            # font px
    bold: bool
    outline: int
    outline_color: str
    shadow: int
    box: bool
    position: str                        # top / middle / lower_third / bottom
    margin: int                          # px from the anchored edge
    max_width: int


def _draw_block(b: Block) -> Image.Image:
    """Render a block at scale 1 on a tight transparent canvas."""
    space = _font(b.size, b.bold).getlength(" ")
    words = [(t, c, _font(b.size, b.bold, t)) for t, c in b.tokens]
    # wrap into lines that fit max_width
    lines: list[list[tuple[str, str, ImageFont.FreeTypeFont, float]]] = [[]]
    width = 0.0
    for t, c, f in words:
        wl = f.getlength(t)
        if lines[-1] and width + space + wl > b.max_width:
            lines.append([])
            width = 0.0
        width += (space if lines[-1] else 0) + wl
        lines[-1].append((t, c, f, wl))
    asc, desc = _font(b.size, b.bold).getmetrics()
    line_h = int((asc + desc) * 1.08)
    pad = b.outline + b.shadow * 3 + (int(b.size * 0.28) if b.box else 0) + 4
    line_ws = [sum(w for *_, w in ln) + space * (len(ln) - 1) for ln in lines]
    W = int(max(line_ws) + 2 * pad)
    H = int(line_h * len(lines) + 2 * pad)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    if b.box:
        d = ImageDraw.Draw(img)
        bp = int(b.size * 0.22)
        for i, lw in enumerate(line_ws):
            x0 = (W - lw) / 2 - bp
            y0 = pad + i * line_h - bp * 0.4
            d.rounded_rectangle([x0, y0, x0 + lw + 2 * bp, y0 + line_h + bp * 0.5], radius=int(b.size * 0.18),
                                fill=(0, 0, 0, 160))

    def put(layer: Image.Image, color_of, stroke: int, offset: tuple[int, int] = (0, 0)) -> None:
        d = ImageDraw.Draw(layer)
        for i, ln in enumerate(lines):
            x = (W - line_ws[i]) / 2 + offset[0]
            y = pad + i * line_h + offset[1]
            for t, c, f, wl in ln:
                fill = color_of(c)
                d.text((x, y), t, font=f, fill=fill, stroke_width=stroke,
                       stroke_fill=_rgb(b.outline_color) if stroke else None)
                x += wl + space

    if b.shadow:
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        put(sh, lambda c: (0, 0, 0, 170), b.outline, (b.shadow * 2, b.shadow * 2))
        img = Image.alpha_composite(img, sh.filter(ImageFilter.GaussianBlur(b.shadow * 1.5)))
    put(img, lambda c: _rgb(c), b.outline)
    return img


# ----------------------------------------------------------------------------------- events
@dataclass
class Event:
    a: float
    b: float
    block: Block
    anim: str = "none"        # pop / fade / slide_up / cap_pop / cap_fade / none
    layer: int = 0            # higher draws on top
    keyframes: list[float] = field(default_factory=list)

    def anim_len(self) -> float:
        return {"pop": 0.21, "fade": 0.12, "slide_up": 0.18, "cap_pop": 0.09, "cap_fade": 0.06}.get(self.anim, 0.0)

    def state(self, t: float) -> tuple[float, float, float]:
        """(scale, alpha, y_offset_fraction) at absolute time t."""
        dt = t - self.a
        if self.anim == "pop":
            if dt < 0.12:
                return 0.55 + (1.12 - 0.55) * dt / 0.12, 1.0, 0.0
            if dt < 0.21:
                return 1.12 - 0.12 * (dt - 0.12) / 0.09, 1.0, 0.0
        elif self.anim == "fade" and dt < 0.12:
            return 1.0, max(dt / 0.12, 0.05), 0.0
        elif self.anim == "slide_up" and dt < 0.18:
            k = dt / 0.18
            return 1.0, max(k, 0.05), 0.35 * (1 - k)
        elif self.anim == "cap_pop" and dt < 0.09:
            return 1.12 - 0.12 * dt / 0.09, 1.0, 0.0
        elif self.anim == "cap_fade" and dt < 0.06:
            return 1.0, max(dt / 0.06, 0.05), 0.0
        return 1.0, 1.0, 0.0


def _place(frame: Image.Image, img: Image.Image, b: Block, scale: float, alpha: float, yoff: float) -> None:
    W, H = frame.size
    if abs(scale - 1) > 1e-3:
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    if alpha < 0.999:
        a = img.getchannel("A").point(lambda v: int(v * alpha))
        img.putalpha(a)
    x = (W - img.width) // 2
    if b.position == "top":
        y = b.margin
    elif b.position == "middle":
        y = (H - img.height) // 2
    else:  # lower_third / bottom anchor to the bottom edge
        y = H - b.margin - img.height
    y += int(yoff * img.height)
    frame.alpha_composite(img, (max(x, 0), max(min(y, H - img.height), 0)) if img.height <= H else (max(x, 0), 0))


def build_events(cap: CaptionStyle, words: list[tuple[str, float, float]], overlays: list[dict],
                 w: int, h: int, burn_captions: bool) -> list[Event]:
    p = PRESETS.get(cap.preset, PRESETS["bold_pop"])
    ev: list[Event] = []
    for o in overlays:
        if not o.get("text", "").strip() or o["b"] <= o["a"]:
            continue
        pos = o.get("position", "middle")
        margin = {"top": int(h * 0.14), "middle": 0, "lower_third": int(h * 0.26), "bottom": int(h * 0.12)}[pos]
        hl = {x.strip(".,!?").upper() for x in o.get("highlight", [])}
        toks = tuple((t, cap.highlight_color if t.strip(".,!?").upper() in hl else cap.primary_color)
                     for t in o["text"].split())
        blk = Block(toks, int(h * o.get("size", 9) / 100), True, max(3, int(h * 0.0045)), cap.outline_color,
                    max(1, int(h * 0.002)), False, pos, margin, int(w * 0.86))
        ev.append(Event(o["a"], o["b"], blk, o.get("animation", "pop"), layer=1))
    if burn_captions and words and cap.preset != "none":
        pos = cap.position
        margin = int(h * (0.22 if pos == "lower_third" else 0.08 if pos in ("top", "bottom") else 0))
        size = int(h * cap.size_pct / 100)

        def block(tokens: tuple[tuple[str, str], ...]) -> Block:
            return Block(tokens, size, p["bold"], p["outline"], cap.outline_color, p["shadow"], p["box"], pos, margin,
                         int(w * 0.84))

        n = max(1, cap.words_per_caption)
        groups = [words[i:i + n] for i in range(0, len(words), n)]
        for gi, g in enumerate(groups):
            nxt = groups[gi + 1][0][1] if gi + 1 < len(groups) else None
            g_end = nxt if nxt is not None and nxt - g[-1][2] < 0.6 else g[-1][2] + 0.15
            if nxt is not None:
                g_end = min(g_end, nxt)
            texts = [t.upper() if (cap.uppercase and p["upper"]) else t for t, _, _ in g]
            if p["karaoke"]:
                for wi, (_, ws, _) in enumerate(g):
                    start = g[0][1] if wi == 0 else ws
                    end = g[wi + 1][1] if wi + 1 < len(g) else g_end
                    if end <= start:
                        continue
                    toks = tuple((tx, cap.highlight_color if k == wi else cap.primary_color) for k, tx in enumerate(texts))
                    ev.append(Event(start, end, block(toks), "cap_pop" if (p["pop"] and wi == 0) else "none"))
            elif g_end > g[0][1]:
                ev.append(Event(g[0][1], g_end, block(tuple((tx, cap.primary_color) for tx in texts)), "cap_fade"))
    return ev


def build_overlay(cap: CaptionStyle, words: list[tuple[str, float, float]], overlays: list[dict], w: int, h: int,
                  burn_captions: bool, duration: float, out_dir: Path) -> Path | None:
    """Write the text layer as PNG states + an ffconcat list. Returns the list path, or None if nothing to draw."""
    events = [e for e in build_events(cap, words, overlays, w, h, burn_captions) if e.a < duration]
    if not events:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    # every moment the picture can change: event edges + animation samples
    times = {0.0, round(duration, 3)}
    for e in events:
        e.b = min(e.b, duration)
        times.update((round(e.a, 3), round(e.b, 3)))
        k = ANIM_STEP
        while k < e.anim_len() - 1e-6:
            times.add(round(e.a + k, 3))
            k += ANIM_STEP
    ts = sorted(t for t in times if 0 <= t <= duration)

    block_cache: dict[Block, Image.Image] = {}
    files: dict[str, str] = {}
    entries: list[tuple[str, float]] = []
    for t0, t1 in zip(ts, ts[1:]):
        if t1 - t0 < 1e-3:
            continue
        active = sorted((e for e in events if e.a <= t0 + 1e-6 and t0 < e.b - 1e-6), key=lambda e: e.layer)
        states = [(e.block, *e.state(t0)) for e in active]
        key = hashlib.sha1(repr(states).encode()).hexdigest()[:16] if states else "empty"
        if key not in files:
            frame = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            for blk, scale, alpha, yoff in states:
                if blk not in block_cache:
                    block_cache[blk] = _draw_block(blk)
                _place(frame, block_cache[blk].copy(), blk, scale, alpha, yoff)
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
    log.info("text layer: %d events, %d states, %d images", len(events), len(entries), len(files))
    return lst

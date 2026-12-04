"""STEP 3 — execute the director's script literally.

Per segment: frame-accurate cut -> reframe to target aspect -> punch-in zoom -> speed -> colour look ->
transition -> conform to one output spec (resolution, fps, pixel format, audio format).
Then: concat -> overlay styled captions & on-screen text (drawn by captions.py, no libass needed)
-> loudness normalise -> final.mp4.

Then: music bed (upload > reference-video music > stock > generated original) ducked under the voice, plus
sound effects synced to caption animations and transitions; optional progress bar and pulsing CTA button.

Quality guardrails are enforced here as hard rules, not just checked later:
  * colour is preserved: the source's colour primaries / transfer / matrix are carried through, HDR (iPhone HLG)
    stays HDR in 10-bit HEVC; no tone mapping, no unrequested grade
  * near-lossless intermediates (CRF 10) and one final high-quality encode, so nothing degrades in between —
    every iteration re-renders from the ORIGINAL sources, never from a previous output
  * upscaling capped (MAX_UPSCALE) and never above the source fps
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .. import config, media, providers
from ..providers import music as providers_music
from ..models import AnalysisBundle, EditScript, Segment
from . import audio_fx
from .captions import PRESETS, build_overlay

log = logging.getLogger("ave.renderer")

STANDARD = {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080), "4:5": (1080, 1350)}


@dataclass
class RenderResult:
    path: Path
    width: int
    height: int
    fps: float
    duration: float
    timeline: list[dict] = field(default_factory=list)  # segment placement on output timeline
    captions: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    music_credit: dict | None = None


def _runway():
    from ..providers import runway
    return runway


def capabilities(user_music: bool) -> dict:
    """What the editing engine can execute right now. Given to the director (so it never plans
    something unrenderable) and to the grader (so its fixes are executable)."""
    from ..providers import kling
    from .captions import VIBE_ANIMS
    return {
        "transitions": ["cut", "fade", "flash", "zoom_punch", "whip"],
        "text_animations": ["pop_bounce", "slide_up", "drop_in", "zoom_slam", "wiggle", "fade_rise", "word_reveal",
                            "highlight_box", "shake", "none"],
        "caption_vibes": {k: v for k, v in VIBE_ANIMS.items()},
        "caption_emphasis_words": "big centred impact word with highlight colour, shake and impact sound",
        "text_positions": ["top", "middle", "lower_third", "bottom"],
        "caption_presets": list(PRESETS) + ["none"],
        "punch_in_zoom": "1.0-2.0 static per segment",
        "camera_moves": ["none", "push_in", "pull_out", "pan_left", "pan_right"],
        "camera_shake": "per segment, short impact shake at the start",
        "reframe": ["crop", "blur_fill"],
        "speed": "0.25-4.0 constant per segment",
        "grade": "colour is preserved from the source; only subtle enhancement (never lower contrast or "
                 "saturation, brightness within +-0.04). Do not grade toward the references.",
        "music": ("user upload" if user_music else
                  "music from the reference video when it is music (not speech), else "
                  + ("stock library, else " if providers_music.configured() else "")
                  + "an original generated track by mood (upbeat, chill, hype, quirky, emotional, luxury)"),
        "music_ducking_under_voice": "automatic, about 8 dB under speech",
        "beat_sync": "generated music is phase-aligned so beats land on the cuts",
        "sound_effects": "synthesised, automatic from caption animations, emphasis words, headlines, CTA and "
                         "whip/zoom transitions: " + ", ".join(audio_fx.SFX_KINDS),
        "progress_bar": True,
        "cta_card": "animated pulsing button at the end",
        "generated_clips_kling": kling.configured(),
        "background_replacement_runway": _runway().configured(),
        "background_replacement_max_segment_s": _runway().max_seconds(),
        "max_upscale": config.MAX_UPSCALE if config.ALLOW_UPSCALE else 1.0,
        "loudness_master": "-14 LUFS / -1 dBTP automatic",
    }


def output_size(script: EditScript, bundle: AnalysisBundle) -> tuple[int, int]:
    aw, ah = (int(x) for x in (script.aspect_ratio if script.aspect_ratio in STANDARD else "9:16").split(":"))
    std_w, std_h = STANDARD.get(script.aspect_ratio, STANDARD["9:16"])
    # effective resolution available from the smallest raw source after cropping to the target aspect
    best = None
    for v in bundle.raw:
        sw, sh = v.tech.width, v.tech.height
        if sw / sh > aw / ah:
            ch, cw = sh, sh * aw / ah
        else:
            cw, ch = sw, sw * ah / aw
        best = min(best, ch) if best else ch
    src_h = best or std_h
    # D7: upscale to the platform standard (e.g. 608x1080 crop -> 1080x1920), capped at MAX_UPSCALE
    cap = config.MAX_UPSCALE if config.ALLOW_UPSCALE else 1.0
    h = int(min(std_h, src_h * cap))
    w = int(round(h * aw / ah))
    return w - w % 2, h - h % 2


def upscale_factor(script: EditScript, bundle: AnalysisBundle) -> float:
    w, h = output_size(script, bundle)
    aw, ah = w, h
    worst = 1.0
    for v in bundle.raw:
        sw, sh = v.tech.width, v.tech.height
        ch = sh if sw / sh > aw / ah else sw * ah / aw
        worst = max(worst, h / ch)
    return round(worst, 3)


# ----------------------------------------------------------------------------------- colour-faithful encoding
HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}


@dataclass
class Encoding:
    """How every intermediate and the final file are encoded so colour and detail match the source."""
    hdr: bool
    codec: str
    pix_fmt: str
    color: list[str]          # ffmpeg colour-tag options
    x265_color: str = ""

    def args(self, final: bool) -> list[str]:
        if self.codec == "libx265":
            crf = str(config.RENDER_CRF + 2) if final else "10"
            return ["-c:v", "libx265", "-preset", "fast" if final else "ultrafast", "-crf", crf, "-pix_fmt",
                    self.pix_fmt, "-tag:v", "hvc1", "-x265-params", f"log-level=error:{self.x265_color}", *self.color]
        crf = str(config.RENDER_CRF) if final else "10"
        return ["-c:v", "libx264", "-preset", config.RENDER_PRESET if final else "veryfast", "-crf", crf,
                "-pix_fmt", self.pix_fmt, *self.color]


def _has_encoder(name: str) -> bool:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True)
    return f" {name} " in p.stdout.decode(errors="replace")


def encoding_for(bundle: AnalysisBundle) -> Encoding:
    t = bundle.raw[0].tech
    trc = t.color_transfer
    if trc in HDR_TRANSFERS:
        prim, space = t.color_primaries or "bt2020", t.color_space or "bt2020nc"
        color = ["-color_primaries", prim, "-color_trc", trc, "-colorspace", space, "-color_range", "tv"]
        if _has_encoder("libx265"):
            return Encoding(True, "libx265", "yuv420p10le", color,
                            f"colorprim={prim}:transfer={trc}:colormatrix={space}:range=limited")
        log.warning("HDR source but libx265 missing: keeping HDR colour tags in 8-bit H.264")
        return Encoding(True, "libx264", "yuv420p", color)
    sdr_ok = {"bt709", "smpte170m", "bt470bg", "bt470m", "smpte240m"}
    prim = t.color_primaries if t.color_primaries in sdr_ok else "bt709"
    trc = trc if trc in sdr_ok else "bt709"
    space = t.color_space if t.color_space in sdr_ok else "bt709"
    return Encoding(False, "libx264", "yuv420p",
                    ["-color_primaries", prim, "-color_trc", trc, "-colorspace", space, "-color_range", "tv"])


def _seg_filter(seg: Segment, src_w: int, src_h: int, out_w: int, out_h: int, fps: float, script: EditScript,
                pix_fmt: str = "yuv420p", out_dur: float | None = None) -> str:
    aw, ah = out_w, out_h
    blur_fill = seg.reframe == "blur_fill" and abs(src_w / src_h - aw / ah) > 0.05
    z = max(1.0, seg.zoom)
    f: list[str] = []
    if blur_fill:
        # whole shot (optionally punched in) fitted over a blurred, darkened copy of itself: no crop, no upscale loss
        zw, zh = src_w / z, src_h / z
        x = min(max(seg.zoom_center_x * src_w - zw / 2, 0), src_w - zw)
        y = min(max(seg.zoom_center_y * src_h - zh / 2, 0), src_h - zh)
        if z > 1.001:
            f.append(f"crop={int(zw) - int(zw) % 2}:{int(zh) - int(zh) % 2}:{int(x)}:{int(y)}")
        f.append(f"split=2[bgsrc][fgsrc];[bgsrc]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
                 f"crop={out_w}:{out_h},boxblur=luma_radius={max(8, min(out_w, out_h) // 24)}:luma_power=2,eq=brightness=-0.06[bgb];"
                 f"[fgsrc]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:flags=lanczos[fgs];"
                 f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2")
        crop_h = zh
    else:
        # 1) crop to target aspect around the zoom centre, 2) punch-in
        if src_w / src_h > aw / ah:
            cw, ch = src_h * aw / ah, src_h
        else:
            cw, ch = src_w, src_w * ah / aw
        zw, zh = cw / z, ch / z
        x = min(max(seg.zoom_center_x * src_w - zw / 2, 0), src_w - zw)
        y = min(max(seg.zoom_center_y * src_h - zh / 2, 0), src_h - zh)
        f.append(f"crop={int(zw) - int(zw) % 2}:{int(zh) - int(zh) % 2}:{int(x)}:{int(y)}")
        crop_h = zh
        if seg.camera_move == "none":
            f.append(f"scale={out_w}:{out_h}:flags=lanczos:out_range=tv")
    f.append(f"setpts=(PTS-STARTPTS)/{seg.speed:.4f}")
    f.append(f"fps={fps:.3f}")
    nfr = max(2, int(round((out_dur or 3.0) * fps)))
    if seg.camera_move != "none" and not blur_fill:
        # Ken Burns move computed on the full-resolution crop, output straight at the target size
        zexpr, xexpr = {
            "push_in": (f"1+0.09*on/{nfr}", "iw/2-(iw/zoom/2)"),
            "pull_out": (f"1.09-0.09*on/{nfr}", "iw/2-(iw/zoom/2)"),
            "pan_left": ("1.1", f"(iw-iw/zoom)*(1-on/{nfr})"),
            "pan_right": ("1.1", f"(iw-iw/zoom)*on/{nfr}"),
        }[seg.camera_move]
        f.append(f"zoompan=z='{zexpr}':x='{xexpr}':y='ih/2-(ih/zoom/2)':d=1:s={out_w}x{out_h}:fps={fps:.3f}")
    f.append("setsar=1")
    if seg.transition_in == "zoom_punch":
        # animated punch-in: starts 12% tighter and settles over ~0.3 s (zoompan evaluates per frame)
        n = max(2, int(round(0.3 * fps)))
        f.append(f"zoompan=z='if(lte(on,{n}),1.12-0.12*on/{n},1)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                 f":d=1:s={out_w}x{out_h}:fps={fps:.3f}")
    elif seg.transition_in == "whip":
        # whip-pan in: content slides in from the side with heavy horizontal motion blur for ~0.15 s
        n = max(2, int(round(0.15 * fps)))
        f.append(f"zoompan=z='if(lte(on,{n}),1.1,1)':x='if(lte(on,{n}),(iw-iw/zoom)*(1-on/{n}),0)'"
                 f":y='ih/2-(ih/zoom/2)':d=1:s={out_w}x{out_h}:fps={fps:.3f}")
        f.append(f"avgblur=sizeX={max(8, out_w // 25)}:sizeY=1:enable='lt(t,{0.15 * 0.9:.3f})'")
    if seg.shake:
        amp_x, amp_y = max(4, out_w // 90), max(3, out_h // 160)
        f.append(f"scale={int(out_w * 1.04) // 2 * 2}:{int(out_h * 1.04) // 2 * 2}:flags=lanczos")
        f.append(f"crop={out_w}:{out_h}:x='(iw-ow)/2+{amp_x}*sin(t*55)*exp(-t*5)'"
                 f":y='(ih-oh)/2+{amp_y}*sin(t*43)*exp(-t*5)'")
    lk = script.look
    if any(abs(v) > 1e-3 for v in (lk.brightness, lk.contrast - 1, lk.saturation - 1, lk.gamma - 1)):
        f.append(f"eq=brightness={lk.brightness:.3f}:contrast={lk.contrast:.3f}:saturation={lk.saturation:.3f}:gamma={lk.gamma:.3f}")
    if abs(lk.warmth) > 1e-3:
        w = lk.warmth
        f.append(f"colorbalance=rs={w:.3f}:gs={w / 4:.3f}:bs={-w:.3f}:rm={w / 2:.3f}:bm={-w / 2:.3f}")
    upscale = out_h / max(crop_h, 1)
    sharpen = lk.sharpen if lk.sharpen > 0 else (0.35 if upscale > 1.15 and "10" not in pix_fmt else 0)
    if sharpen > 0:  # compensates the softness that any upscale introduces
        f.append(f"unsharp=5:5:{sharpen:.2f}:5:5:0")
    if lk.vignette:
        f.append("vignette=PI/5")
    if seg.transition_in == "fade":
        f.append("fade=t=in:st=0:d=0.25")
    elif seg.transition_in == "flash":
        f.append("fade=t=in:st=0:d=0.12:color=white")
    f.append(f"format={pix_fmt}")
    return ",".join(f)


def map_point(seg: Segment, src_w: int, src_h: int, out_w: int, out_h: int, x: float, y: float) -> tuple[int, int]:
    """A point given as a fraction of the SOURCE frame -> output pixels, through the segment's crop/zoom."""
    z = max(1.0, seg.zoom)
    px, py = x * src_w, y * src_h
    if seg.reframe == "blur_fill" and abs(src_w / src_h - out_w / out_h) > 0.05:
        zw, zh = src_w / z, src_h / z
        x0 = min(max(seg.zoom_center_x * src_w - zw / 2, 0), src_w - zw)
        y0 = min(max(seg.zoom_center_y * src_h - zh / 2, 0), src_h - zh)
        sc = min(out_w / zw, out_h / zh)
        ox, oy = (out_w - zw * sc) / 2, (out_h - zh * sc) / 2
        qx, qy = ox + (px - x0) * sc, oy + (py - y0) * sc
    else:
        if src_w / src_h > out_w / out_h:
            cw, ch = src_h * out_w / out_h, src_h
        else:
            cw, ch = src_w, src_w * out_h / out_w
        zw, zh = cw / z, ch / z
        x0 = min(max(seg.zoom_center_x * src_w - zw / 2, 0), src_w - zw)
        y0 = min(max(seg.zoom_center_y * src_h - zh / 2, 0), src_h - zh)
        qx, qy = (px - x0) / zw * out_w, (py - y0) / zh * out_h
    # keep the dot on screen even if the subject point was cropped away
    return int(min(max(qx, out_w * 0.12), out_w * 0.88)), int(min(max(qy, out_h * 0.18), out_h * 0.85))


def render_end_card(last_clip: Path, card, logo: Path | None, out: Path, out_w: int, out_h: int, fps: float,
                    enc: Encoding) -> float:
    """Brand end card: the last frame blurs out while logo, brand name and CTA fade in, then holds."""
    from PIL import Image, ImageDraw, ImageFilter

    from .captions import _font

    work = out.parent / "endcard"
    work.mkdir(exist_ok=True)
    last_png = work / "last.png"
    media.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.2", "-i", str(last_clip), "-frames:v", "1",
               "-vf", f"scale={out_w}:{out_h}", "-update", "1", str(last_png)])
    base = Image.open(last_png).convert("RGB").resize((out_w, out_h))
    blur_r = max(6, out_w // 28)
    full_blur = Image.blend(base.filter(ImageFilter.GaussianBlur(blur_r)), Image.new("RGB", base.size, (0, 0, 0)), 0.22)

    # foreground (logo + texts) on a transparent layer
    fg = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(fg)
    y = int(out_h * 0.36)
    if logo is not None and logo.exists():
        try:
            diam = int(out_w * 0.24)
            lg = Image.open(logo).convert("RGBA")
            lg.thumbnail((int(diam * 0.78), int(diam * 0.78)), Image.LANCZOS)
            circ = Image.new("RGBA", (diam, diam), (0, 0, 0, 0))
            ImageDraw.Draw(circ).ellipse([0, 0, diam - 1, diam - 1], fill=(255, 255, 255, 255))
            circ.alpha_composite(lg, ((diam - lg.width) // 2, (diam - lg.height) // 2))
            fg.alpha_composite(circ, ((out_w - diam) // 2, y - diam // 2))
            y += diam // 2 + int(out_h * 0.045)
        except OSError:
            log.warning("logo unreadable: %s", logo)
    else:
        y = int(out_h * 0.44)

    def centred(text: str, size: int, bold: bool, yy: int, alpha: int = 255) -> int:
        f = _font(size, bold, text)
        while f.getlength(text) > out_w * 0.88 and size > 10:
            size = int(size * 0.92)
            f = _font(size, bold, text)
        tw = f.getlength(text)
        d.text(((out_w - tw) / 2 + 2, yy + 3), text, font=f, fill=(0, 0, 0, 90))
        d.text(((out_w - tw) / 2, yy), text, font=f, fill=(255, 255, 255, alpha))
        a, b = f.getmetrics()
        return yy + a + b

    if card.title:
        y = centred(card.title, int(out_h * 0.052), True, y) + int(out_h * 0.008)
    if card.subtitle:
        y = centred(card.subtitle, int(out_h * 0.026), False, y) + int(out_h * 0.025)
    if card.small:
        y = centred(card.small, int(out_h * 0.019), False, y, 220)

    secs = min(max(card.seconds, 1.5), 3.0)
    n = max(4, int(round(0.45 * fps)))
    lines = ["ffconcat version 1.0"]
    for i in range(n):
        k = (i + 1) / n
        fr = Image.blend(base, full_blur, k) if k < 1 else full_blur
        fr = fr.convert("RGBA")
        if k > 0.35:
            a = min(1.0, (k - 0.35) / 0.65)
            layer = fg.copy()
            layer.putalpha(layer.getchannel("A").point(lambda v: int(v * a)))
            fr.alpha_composite(layer)
        name = f"t_{i:03d}.png"
        fr.convert("RGB").save(work / name, compress_level=2)
        lines += [f"file '{name}'", f"duration {1 / fps:.5f}"]
    final = full_blur.convert("RGBA")
    final.alpha_composite(fg)
    final.convert("RGB").save(work / "card.png", compress_level=2)
    lines += ["file 'card.png'", f"duration {max(secs - n / fps, 0.5):.4f}", "file 'card.png'"]
    (work / "card.ffconcat").write_text("\n".join(lines) + "\n")
    media.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(work / "card.ffconcat"),
               "-f", "lavfi", "-t", f"{secs:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
               "-filter_complex", f"[0:v]fps={fps:.3f},scale={out_w}:{out_h},setsar=1,format={enc.pix_fmt}[v]",
               "-map", "[v]", "-map", "1:a", "-t", f"{secs:.3f}", *enc.args(final=False),
               "-c:a", "pcm_s16le", "-ar", "48000", str(out)])
    return media.probe(out).duration


def _atempo(speed: float) -> str:
    parts, s = [], speed
    while s > 2.0:
        parts.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        parts.append("atempo=0.5")
        s /= 0.5
    parts.append(f"atempo={s:.4f}")
    return ",".join(parts)


def render_segment(seg: Segment, src: Path, has_audio: bool, src_w: int, src_h: int, out: Path, out_w: int, out_h: int,
                   fps: float, script: EditScript, enc: Encoding | None = None) -> float:
    enc = enc or Encoding(False, "libx264", "yuv420p", [])
    dur_src = seg.src_end - seg.src_start
    out_dur = dur_src / seg.speed
    vf = _seg_filter(seg, src_w, src_h, out_w, out_h, fps, script, enc.pix_fmt, out_dur)
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{seg.src_start:.3f}", "-t", f"{dur_src:.3f}", "-i", str(src)]
    if has_audio and seg.keep_audio:
        af = f"asetpts=PTS-STARTPTS,{_atempo(seg.speed)},aresample=48000,aformat=channel_layouts=stereo," \
             f"afade=t=in:d=0.02,afade=t=out:st={max(out_dur - 0.03, 0):.3f}:d=0.03"
        cmd += ["-filter_complex", f"[0:v]{vf}[v];[0:a]{af}[a]", "-map", "[v]", "-map", "[a]"]
    else:
        cmd += ["-f", "lavfi", "-t", f"{out_dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
                "-filter_complex", f"[0:v]{vf}[v]", "-map", "[v]", "-map", "1:a"]
    # near-lossless intermediate: the only real encode is the final one
    cmd += ["-t", f"{out_dur:.3f}", *enc.args(final=False), "-c:a", "pcm_s16le", "-ar", "48000", str(out)]
    media.run(cmd)
    return media.probe(out).duration


# ----------------------------------------------------------------------------------- music + sound effects
def _reference_music(bundle: AnalysisBundle):
    """A reference whose soundtrack is music (little or no speech), or None."""
    best = None
    for r in bundle.references:
        if not r.tech.has_audio or r.tech.duration < 3:
            continue
        lufs = r.audio.integrated_lufs
        if lufs is not None and lufs < -45:
            continue  # silent
        wpm = len(r.audio.words) / max(r.tech.duration / 60, 1e-6)
        if wpm > 80:  # mostly talking: can't separate voice from music
            continue
        if best is None or r.tech.duration > best.tech.duration:
            best = r
    return best


def pick_music(script: EditScript, bundle: AnalysisBundle, work: Path, user_music: Path | None, duration: float,
               cut_times: list[float]) -> tuple[Path | None, dict | None, list[str]]:
    warnings: list[str] = []
    src = script.music_source
    if src == "none":
        return None, None, warnings
    if user_music and user_music.exists():
        return user_music, {"provider": "upload", "title": "Your uploaded music"}, warnings
    if src in ("auto", "reference"):
        ref = _reference_music(bundle)
        if ref is not None:
            out = work / "music_reference.wav"
            media.run(["ffmpeg", "-v", "error", "-y", "-i", ref.path, "-vn", "-ac", "2", "-ar", "48000", str(out)])
            return out, {"provider": "reference", "title": f"Music from your reference video ({Path(ref.source).name})",
                         "note": "Only publish this if you have the rights to that music (ads especially)."}, warnings
        if src == "reference":
            warnings.append("Reference video has no usable music (it is mostly speech or silent); generated an "
                            "original track instead.")
    if src in ("auto", "stock") and providers_music.configured():
        picked = providers_music.pick_track(script.music_mood or "upbeat", duration, work)
        if picked:
            return picked[0], picked[1], warnings
    style = audio_fx.style_for(script.music_mood)
    phase = audio_fx.best_beat_phase(cut_times, audio_fx.STYLES[style]["bpm"])
    path, info = audio_fx.synth_music(script.music_mood or style, duration + 0.5, work / "music_generated.wav",
                                      first_beat_at=phase)
    return path, {"provider": "generated", "title": f"Original {info['style']} track, {info['bpm']} BPM "
                                                    f"(generated for this video, royalty-free)",
                  "beats": info["beats"][:200]}, warnings


def transition_cues(timeline: list[dict], script: EditScript) -> list[tuple[float, str, float]]:
    if not script.captions.sfx:
        return []
    base = max(-20.0, min(-3.0, script.captions.sfx_volume_db)) - 3
    cues = []
    segs = {s.id: s for s in script.segments}
    for tl in timeline[1:]:
        s = segs.get(tl["segment"])
        if not s:
            continue
        if s.transition_in in ("whip", "zoom_punch"):
            cues.append((max(0.0, tl["out_start"] - 0.12), "whoosh", base))
        elif s.transition_in == "flash" and script.captions.vibe in ("fun", "hype"):
            cues.append((tl["out_start"], "sparkle", base))
        if s.shake:
            cues.append((tl["out_start"], "impact", base + 1))
    return cues


# ----------------------------------------------------------------------------------- main
def render(script: EditScript, bundle: AnalysisBundle, work: Path, music: Path | None = None,
           logo: Path | None = None) -> RenderResult:
    work.mkdir(parents=True, exist_ok=True)
    out_w, out_h = output_size(script, bundle)
    fps = script.fps
    enc = encoding_for(bundle)
    warnings: list[str] = []

    gen_paths: dict[str, Path] = {}
    for g in script.generated_clips:
        style_frame = next((s.keyframe for v in bundle.raw for s in v.shots if s.keyframe), None)
        p = providers.generate_clip(g.prompt, g.duration, out_w, out_h, fps, style_frame, work / f"gen_{g.id}.mp4")
        if p:
            gen_paths[g.id] = p
        else:
            warnings.append(f"Generated clip '{g.id}' skipped: Kling not configured or generation failed.")

    parts, timeline, used, t = [], [], [], 0.0
    for i, seg in enumerate(script.segments):
        if seg.source.startswith("gen:"):
            gp = gen_paths.get(seg.source[4:])
            if not gp:
                continue
            src, tech = gp, media.probe(gp)
            seg = seg.model_copy(update={"src_start": min(seg.src_start, max(tech.duration - 0.5, 0)),
                                         "src_end": min(seg.src_end, tech.duration), "keep_audio": False})
        else:
            v = bundle.raw[int(seg.source.split(":")[1])]
            src, tech = Path(v.path), v.tech
        out = work / f"seg_{i:03d}.mov"  # .mov: holds near-lossless video + PCM audio
        d = render_segment(seg, src, tech.has_audio, tech.width, tech.height, out, out_w, out_h, fps, script, enc)
        if seg.replace_background and script.background_replacement:
            rw = _runway()
            if not rw.configured():
                warnings.append(f"Segment {seg.id}: background kept (Runway not configured).")
            else:
                try:
                    swapped = rw.replace_background(out, script.background_replacement, work / f"seg_{i:03d}_bg.mov")
                    swapped.replace(out)
                except rw.RunwayError as e:
                    warnings.append(f"Segment {seg.id}: background kept ({e}).")
        parts.append(out)
        used.append(seg)
        timeline.append({"segment": seg.id, "file": out.name, "source": seg.source, "src_start": seg.src_start, "src_end": seg.src_end,
                         "speed": seg.speed, "out_start": round(t, 3), "out_end": round(t + d, 3), "role": seg.role,
                         "transition_in": seg.transition_in, "camera_move": seg.camera_move, "shake": seg.shake,
                         "reframe": seg.reframe,
                         "text": seg.on_screen_text, "text_style": {"position": seg.text_position, "size": seg.text_size_pct,
                                                                   "animation": seg.text_animation,
                                                                   "highlight": seg.text_highlight}})
        t += d
    if not parts:
        raise media.MediaError("script produced no renderable segments")
    t_content = t
    card_file = None
    if script.end_card.title.strip() or script.end_card.subtitle.strip():
        card_file = work / "seg_endcard.mov"
        try:
            cd = render_end_card(parts[-1], script.end_card, logo, card_file, out_w, out_h, fps, enc)
            parts.append(card_file)
            timeline.append({"segment": "end_card", "file": card_file.name, "source": "end_card", "src_start": 0,
                             "src_end": cd, "speed": 1.0, "out_start": round(t, 3), "out_end": round(t + cd, 3),
                             "role": "end_card", "transition_in": "cut", "camera_move": "none", "shake": False,
                             "reframe": "crop", "text": "", "text_style": {}})
            t += cd
        except (media.MediaError, OSError) as e:
            warnings.append(f"End card skipped: {e}")
            card_file = None

    concat_list = work / "concat.txt"
    concat_list.write_text("".join(f"file '{p.name}'\n" for p in parts))
    joined = work / "joined.mov"
    media.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(joined)])

    # captions mapped onto the output timeline
    words: list[tuple[str, float, float]] = []
    for tl, seg in zip(timeline, used):
        if not seg.source.startswith("raw:") or not seg.keep_audio:
            continue
        v = bundle.raw[int(seg.source.split(":")[1])]
        for w in v.audio.words:
            if seg.src_start <= w.start < seg.src_end:
                a = tl["out_start"] + (w.start - seg.src_start) / seg.speed
                b = tl["out_start"] + (min(w.end, seg.src_end) - seg.src_start) / seg.speed
                if b > a:
                    words.append((w.word, round(a, 3), round(b, 3)))
    overlays = [{"text": tl["text"], "a": tl["out_start"], "b": tl["out_end"], **tl["text_style"]}
                for tl in timeline if tl["text"]]
    cta = None
    if script.cta_card.strip():
        cta_len = min(2.8, max(1.2, t_content * 0.25))
        cta = {"text": script.cta_card.strip()[:40], "a": max(0.0, t_content - cta_len), "b": t_content}
    # pointer callouts: consecutive segments with the same label share one animated callout
    callouts: list[dict] = []
    for tl, seg in zip(timeline, used):
        label = (seg.callout or "").strip()
        if not label:
            continue
        if callouts and callouts[-1]["text"] == label and abs(callouts[-1]["b"] - tl["out_start"]) < 0.05:
            callouts[-1]["b"] = tl["out_end"]
            continue
        if seg.source.startswith("raw:"):
            v = bundle.raw[int(seg.source.split(":")[1])]
            ax, ay = map_point(seg, v.tech.width, v.tech.height, out_w, out_h, seg.callout_x, seg.callout_y)
        else:
            ax, ay = int(out_w * seg.callout_x), int(out_h * seg.callout_y)
        callouts.append({"text": label, "a": tl["out_start"], "b": tl["out_end"], "ax": ax, "ay": ay})
    text_layer, cues = build_overlay(script.captions, words, overlays, out_w, out_h, script.burn_captions, t,
                                     work / "text", cta, callouts, breaks=[tl["out_start"] for tl in timeline[1:]])
    cues += transition_cues(timeline, script)
    sfx_track = audio_fx.build_sfx_track(cues, t, work / "sfx.wav") if cues else None

    cut_times = [tl["out_start"] for tl in timeline[1:]]
    if card_file is not None:
        cut_times = cut_times[:-1]
    music, music_credit, mwarn = pick_music(script, bundle, work, music, t, cut_times)
    warnings += mwarn

    final = work / "final.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", joined.name]
    graph: list[str] = []
    n_in = 1
    vlabel = "0:v"
    if text_layer:
        # one transparent PNG stream holding every caption/headline state; plain `overlay` works on any ffmpeg build
        cmd += ["-f", "concat", "-safe", "0", "-i", str(text_layer.resolve())]
        graph.append(f"[{n_in}:v]format=rgba[txt];[{vlabel}][txt]overlay=0:0:format=auto:eof_action=pass[vt]")
        vlabel, n_in = "vt", n_in + 1
    if script.progress_bar:
        bar_h = max(6, out_h // 200)
        cmd += ["-f", "lavfi", "-i", f"color=c={script.captions.highlight_color.lstrip('#') or 'FFD400'}:s={out_w}x{bar_h}:r={fps:.3f}"]
        graph.append(f"[{n_in}:v]format=rgba,colorchannelmixer=aa=0.9[pb];"
                     f"[{vlabel}][pb]overlay=x='-w+w*t/{t:.3f}':y=0:eval=frame:shortest=1[vp]")
        vlabel, n_in = "vp", n_in + 1
    graph.append(f"[{vlabel}]format={enc.pix_fmt}[v]")

    # where someone is talking: transcript words if we have them, otherwise the original audio's activity
    if words:
        speech = audio_fx.merge_regions([(a, b) for _, a, b in words])
    else:
        speech = audio_fx.speech_regions_from_audio(joined, t)
    has_speech = bool(speech)
    # voice levelled first so the music/SFX balance is the same for every source
    graph.append("[0:a]aresample=48000,aformat=channel_layouts=stereo,loudnorm=I=-16:TP=-2:LRA=11[vn]")
    mix = ["[vn]"]
    if music is not None and music.exists():
        # music bed rendered with a deterministic ducking curve relative to the voice level: it sits
        # `music_volume_db` under the voice while someone speaks and rises 7 dB between phrases
        under = max(-15.0, min(-6.0, script.music_volume_db))
        outro_at = None
        if script.music_outro_swell and speech:
            outro_at = speech[-1][1] + 0.25
            if t - outro_at < 0.8:
                outro_at = None
        bed, mix_info = audio_fx.build_music_bed(music, t, speech, under, min(under + 7.0, -2.0),
                                                 work / "music_bed.wav", outro_at=outro_at)
        if music_credit is not None:
            music_credit = {**music_credit, "mix": mix_info}
        cmd += ["-i", str(bed.resolve())]
        chain = f"[{n_in}:a]aresample=48000,aformat=channel_layouts=stereo"
        if has_speech:
            chain += ",equalizer=f=2500:t=q:w=1.2:g=-3"  # leave room for the voice's presence band
        graph.append(f"{chain}[md]")
        n_in += 1
        mix = ["[vn]", "[md]"]
    if sfx_track is not None:
        cmd += ["-i", str(sfx_track.resolve())]
        graph.append(f"[{n_in}:a]aresample=48000,aformat=channel_layouts=stereo[sx]")
        mix.append("[sx]")
        n_in += 1
    master = "loudnorm=I=-14:TP=-1.0:LRA=11,aresample=48000"
    if len(mix) > 1:
        graph.append(f"{''.join(mix)}amix=inputs={len(mix)}:duration=longest:normalize=0,{master}[a]")
    else:
        graph.append(f"{mix[0]}{master}[a]")
    cmd += ["-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]"]
    cmd += ["-t", f"{t:.3f}", *enc.args(final=True), "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            final.name]
    p = subprocess.run(cmd, cwd=work, capture_output=True)
    if p.returncode != 0:
        raise media.MediaError(p.stderr.decode(errors="replace")[-1500:])
    tech = media.probe(final)
    if music_credit:
        music_credit = {**music_credit, "sfx_cues": len(cues)}
    return RenderResult(path=final, width=tech.width, height=tech.height, fps=tech.fps, duration=tech.duration,
                        timeline=timeline, captions=[{"w": a, "t": [b, c]} for a, b, c in words], warnings=warnings,
                        music_credit=music_credit)


def preview_frames(path: Path, out_dir: Path, n: int = 16, extra: list[float] | None = None) -> list[tuple[float, str]]:
    tech = media.probe(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    times = [0.2, 0.8, 1.5, 2.5] + [tech.duration * k / (n - 3) for k in range(1, n - 4)] + (extra or [])
    times = sorted({round(t, 2) for t in times})[:32]
    res = []
    for i, tt in enumerate(sorted(t for t in times if t < tech.duration - 0.05)):
        f = out_dir / f"out_{i:02d}.jpg"
        media.extract_frame(path, tt, f, width=540)
        res.append((round(tt, 2), str(f)))
    return res



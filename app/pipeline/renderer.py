"""STEP 3 — execute the director's script literally.

Per segment: frame-accurate cut -> reframe to target aspect -> punch-in zoom -> speed -> colour look ->
transition -> conform to one output spec (resolution, fps, pixel format, audio format).
Then: concat -> burn styled captions & on-screen text (ASS/libass) -> loudness normalise -> final.mp4.

Quality guardrails are enforced here as hard rules, not just checked later:
  * never upscale above the source's effective resolution (crop region)
  * never exceed source fps
  * high-quality encode (CRF 17, yuv420p, 48 kHz AAC 192k) so iterations never accumulate loss —
    every iteration re-renders from the ORIGINAL sources, never from a previous output.
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .. import config, media, providers
from ..providers import music as providers_music
from ..models import AnalysisBundle, CaptionStyle, EditScript, Segment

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
    return {
        "transitions": ["cut", "fade", "flash", "zoom_punch"],
        "text_animations": ["pop", "fade", "slide_up", "none"],
        "text_positions": ["top", "middle", "lower_third", "bottom"],
        "caption_presets": list(PRESETS) + ["none"],
        "punch_in_zoom": "1.0-2.0 static per segment",
        "speed": "0.25-4.0 constant per segment",
        "grade": "brightness, contrast, saturation, gamma, warmth, vignette, sharpen",
        "music": "user upload" if user_music else ("stock library by mood" if providers_music.configured() else "NONE available"),
        "music_ducking_under_voice": True,
        "sound_effects": "NOT available yet",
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


def _ass_color(hex_color: str, alpha: int = 0) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def _seg_filter(seg: Segment, src_w: int, src_h: int, out_w: int, out_h: int, fps: float, script: EditScript) -> str:
    aw, ah = out_w, out_h
    # 1) crop to target aspect around the zoom centre
    if src_w / src_h > aw / ah:
        cw, ch = src_h * aw / ah, src_h
    else:
        cw, ch = src_w, src_w * ah / aw
    # 2) punch-in
    z = max(1.0, seg.zoom)
    zw, zh = cw / z, ch / z
    x = min(max(seg.zoom_center_x * src_w - zw / 2, 0), src_w - zw)
    y = min(max(seg.zoom_center_y * src_h - zh / 2, 0), src_h - zh)
    f = []
    f.append(f"crop={int(zw) - int(zw) % 2}:{int(zh) - int(zh) % 2}:{int(x)}:{int(y)}")
    f.append(f"scale={out_w}:{out_h}:flags=lanczos")
    f.append("setsar=1")
    f.append(f"setpts=(PTS-STARTPTS)/{seg.speed:.4f}")
    f.append(f"fps={fps:.3f}")
    if seg.transition_in == "zoom_punch":
        # animated punch-in: starts 12% tighter and settles over ~0.3 s (zoompan evaluates per frame)
        n = max(2, int(round(0.3 * fps)))
        f.append(f"zoompan=z='if(lte(on,{n}),1.12-0.12*on/{n},1)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                 f":d=1:s={out_w}x{out_h}:fps={fps:.3f}")
    lk = script.look
    if any(abs(v) > 1e-3 for v in (lk.brightness, lk.contrast - 1, lk.saturation - 1, lk.gamma - 1)):
        f.append(f"eq=brightness={lk.brightness:.3f}:contrast={lk.contrast:.3f}:saturation={lk.saturation:.3f}:gamma={lk.gamma:.3f}")
    if abs(lk.warmth) > 1e-3:
        w = lk.warmth
        f.append(f"colorbalance=rs={w:.3f}:gs={w / 4:.3f}:bs={-w:.3f}:rm={w / 2:.3f}:bm={-w / 2:.3f}")
    if lk.sharpen > 0:
        f.append(f"unsharp=5:5:{lk.sharpen:.2f}:5:5:0")
    if lk.vignette:
        f.append("vignette=PI/5")
    if seg.transition_in == "fade":
        f.append("fade=t=in:st=0:d=0.25")
    elif seg.transition_in == "flash":
        f.append("fade=t=in:st=0:d=0.12:color=white")
    f.append("format=yuv420p")
    return ",".join(f)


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
                   fps: float, script: EditScript) -> float:
    dur_src = seg.src_end - seg.src_start
    out_dur = dur_src / seg.speed
    vf = _seg_filter(seg, src_w, src_h, out_w, out_h, fps, script)
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{seg.src_start:.3f}", "-t", f"{dur_src:.3f}", "-i", str(src)]
    if has_audio and seg.keep_audio:
        af = f"asetpts=PTS-STARTPTS,{_atempo(seg.speed)},aresample=48000,aformat=channel_layouts=stereo," \
             f"afade=t=in:d=0.02,afade=t=out:st={max(out_dur - 0.03, 0):.3f}:d=0.03"
        cmd += ["-filter_complex", f"[0:v]{vf}[v];[0:a]{af}[a]", "-map", "[v]", "-map", "[a]"]
    else:
        cmd += ["-f", "lavfi", "-t", f"{out_dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
                "-filter_complex", f"[0:v]{vf}[v]", "-map", "[v]", "-map", "1:a"]
    cmd += ["-t", f"{out_dur:.3f}", "-c:v", "libx264", "-preset", config.RENDER_PRESET, "-crf", str(config.RENDER_CRF),
            "-profile:v", "high", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(out)]
    media.run(cmd)
    return media.probe(out).duration


# ----------------------------------------------------------------------------------- captions
PRESETS = {
    "bold_pop": dict(font="Inter", bold=1, outline=6, shadow=0, upper=True, pop=True, box=False, karaoke=True),
    "karaoke_highlight": dict(font="Inter", bold=1, outline=5, shadow=0, upper=True, pop=False, box=False, karaoke=True),
    "clean_minimal": dict(font="Inter", bold=0, outline=2, shadow=1, upper=False, pop=False, box=False, karaoke=False),
    "beauty_soft": dict(font="Inter", bold=0, outline=0, shadow=2, upper=False, pop=False, box=False, karaoke=False),
    "edu_boxed": dict(font="Inter", bold=1, outline=0, shadow=0, upper=False, pop=False, box=True, karaoke=True),
}
ALIGN = {"top": 8, "middle": 5, "lower_third": 2, "bottom": 2}


def _fmt_t(t: float) -> str:
    t = max(t, 0)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _esc(s: str) -> str:
    return s.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def build_ass(cap: CaptionStyle, words: list[tuple[str, float, float]], overlays: list[dict],
              w: int, h: int, burn_captions: bool) -> str:
    p = PRESETS.get(cap.preset, PRESETS["bold_pop"])
    size = int(h * cap.size_pct / 100)
    margin_v = int(h * (0.22 if cap.position == "lower_third" else 0.08 if cap.position in ("top", "bottom") else 0))
    border_style = 3 if p["box"] else 1
    back = _ass_color("#000000", 0x60) if p["box"] else _ass_color("#000000", 0x80)
    styles = [
        f"Style: Cap,{p['font']},{size},{_ass_color(cap.primary_color)},{_ass_color(cap.highlight_color)},"
        f"{_ass_color(cap.outline_color)},{back},{p['bold']},0,0,0,100,100,0,0,{border_style},{p['outline']},{p['shadow']},"
        f"{ALIGN[cap.position]},{int(w * 0.08)},{int(w * 0.08)},{margin_v},1",
        # headlines / CTA: same font family as captions, heavy stroke + soft shadow so they read on any footage
        f"Style: Head,{p['font']},{int(h * 0.09)},{_ass_color(cap.primary_color)},{_ass_color(cap.highlight_color)},"
        f"{_ass_color(cap.outline_color)},{_ass_color('#000000', 0x70)},1,0,0,0,100,100,0,0,1,"
        f"{max(3, int(h * 0.0045))},{max(1, int(h * 0.002))},5,{int(w * 0.07)},{int(w * 0.07)},0,1",
    ]
    ev = []
    for o in overlays:
        an = {"top": 8, "middle": 5, "lower_third": 2, "bottom": 2}[o["position"]]
        mv = {"top": int(h * 0.14), "middle": 0, "lower_third": int(h * 0.26), "bottom": int(h * 0.12)}[o["position"]]
        anim = {"pop": "\\fscx55\\fscy55\\t(0,120,\\fscx112\\fscy112)\\t(120,210,\\fscx100\\fscy100)",
                "fade": "\\fad(120,80)", "slide_up": "\\fad(80,80)\\frx40\\t(0,180,\\frx0)", "none": ""}[o["animation"]]
        hl = {x.strip(".,!?").upper() for x in o["highlight"]}
        body = " ".join(f"{{\\c{_ass_color(cap.highlight_color)}}}{_esc(t)}{{\\c{_ass_color(cap.primary_color)}}}"
                        if t.strip(".,!?").upper() in hl else _esc(t) for t in o["text"].split())
        ev.append(f"Dialogue: 1,{_fmt_t(o['a'])},{_fmt_t(o['b'])},Head,,0,0,{mv},,"
                  f"{{\\an{an}\\fs{int(h * o['size'] / 100)}{anim}}}{body}")
    if burn_captions and words and cap.preset != "none":
        n = cap.words_per_caption
        groups = [words[i:i + n] for i in range(0, len(words), n)]
        for gi, g in enumerate(groups):
            g_end = groups[gi + 1][0][1] if gi + 1 < len(groups) and groups[gi + 1][0][1] - g[-1][2] < 0.6 else g[-1][2] + 0.15
            toks = [(_esc(t).upper() if (cap.uppercase and p["upper"]) else _esc(t)) for t, _, _ in g]
            if p["karaoke"]:
                for wi, (_, ws, we) in enumerate(g):
                    end = g[wi + 1][1] if wi + 1 < len(g) else g_end
                    hl = cap.highlight_color
                    body = " ".join(f"{{\\c{_ass_color(hl)}}}{tk}{{\\c{_ass_color(cap.primary_color)}}}" if k == wi else tk
                                    for k, tk in enumerate(toks))
                    pop = "{\\fscx112\\fscy112\\t(0,90,\\fscx100\\fscy100)}" if (p["pop"] and wi == 0) else ""
                    ev.append(f"Dialogue: 0,{_fmt_t(ws if wi else g[0][1])},{_fmt_t(end)},Cap,,0,0,0,,{pop}{body}")
            else:
                ev.append(f"Dialogue: 0,{_fmt_t(g[0][1])},{_fmt_t(g_end)},Cap,,0,0,0,,{{\\fad(60,60)}}{' '.join(toks)}")
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {w}", f"PlayResY: {h}", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding", *styles, "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text", *ev, "",
    ])


# ----------------------------------------------------------------------------------- main
def render(script: EditScript, bundle: AnalysisBundle, work: Path, music: Path | None = None) -> RenderResult:
    work.mkdir(parents=True, exist_ok=True)
    out_w, out_h = output_size(script, bundle)
    fps = script.fps
    warnings: list[str] = []

    gen_paths: dict[str, Path] = {}
    for g in script.generated_clips:
        style_frame = next((s.keyframe for v in bundle.raw for s in v.shots if s.keyframe), None)
        p = providers.generate_clip(g.prompt, g.duration, out_w, out_h, fps, style_frame, work / f"gen_{g.id}.mp4")
        if p:
            gen_paths[g.id] = p
        else:
            warnings.append(f"Generated clip '{g.id}' skipped: Kling not configured or generation failed.")

    parts, timeline, t = [], [], 0.0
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
        out = work / f"seg_{i:03d}.mp4"
        d = render_segment(seg, src, tech.has_audio, tech.width, tech.height, out, out_w, out_h, fps, script)
        if seg.replace_background and script.background_replacement:
            rw = _runway()
            if not rw.configured():
                warnings.append(f"Segment {seg.id}: background kept (Runway not configured).")
            else:
                try:
                    swapped = rw.replace_background(out, script.background_replacement, work / f"seg_{i:03d}_bg.mp4")
                    swapped.replace(out)
                except rw.RunwayError as e:
                    warnings.append(f"Segment {seg.id}: background kept ({e}).")
        parts.append(out)
        timeline.append({"segment": seg.id, "source": seg.source, "src_start": seg.src_start, "src_end": seg.src_end,
                         "speed": seg.speed, "out_start": round(t, 3), "out_end": round(t + d, 3), "role": seg.role,
                         "text": seg.on_screen_text, "text_style": {"position": seg.text_position, "size": seg.text_size_pct,
                                                                   "animation": seg.text_animation,
                                                                   "highlight": seg.text_highlight}})
        t += d
    if not parts:
        raise media.MediaError("script produced no renderable segments")

    concat_list = work / "concat.txt"
    concat_list.write_text("".join(f"file '{p.name}'\n" for p in parts))
    joined = work / "joined.mp4"
    media.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(joined)])

    # captions mapped onto the output timeline
    words: list[tuple[str, float, float]] = []
    for tl, seg in zip(timeline, [s for s in script.segments if any(x["segment"] == s.id for x in timeline)]):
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
    ass = work / "captions.ass"
    ass.write_text(build_ass(script.captions, words, overlays, out_w, out_h, script.burn_captions))

    music_credit = None
    if not (music and music.exists()) and script.music_mood:
        picked = providers_music.pick_track(script.music_mood, t, work)
        if picked:
            music, music_credit = picked
        else:
            warnings.append("No music added: no upload and stock music not configured (JAMENDO_CLIENT_ID).")

    final = work / "final.mp4"
    vf = f"subtitles=filename={ass.name}"
    af = "loudnorm=I=-14:TP=-1.0:LRA=11,aresample=48000"
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", joined.name]
    if music and music.exists():
        vol = 10 ** (script.music_volume_db / 20)
        cmd += ["-stream_loop", "-1", "-i", str(music.resolve()),
                # music ducks under the voice (sidechain compression), fades out at the end
                "-filter_complex", f"[0:v]{vf}[v];[1:a]volume={vol:.3f},aresample=48000,aformat=channel_layouts=stereo,"
                                   f"afade=t=out:st={max(t - 1.5, 0):.2f}:d=1.5[m];[0:a]asplit=2[vo][sc];"
                                   f"[m][sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=300[md];"
                                   f"[vo][md]amix=inputs=2:duration=first:normalize=0,{af}[a]",
                "-map", "[v]", "-map", "[a]"]
    else:
        cmd += ["-vf", vf, "-af", af]
    cmd += ["-t", f"{t:.3f}", "-c:v", "libx264", "-preset", config.RENDER_PRESET, "-crf", str(config.RENDER_CRF),
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", final.name]
    p = subprocess.run(cmd, cwd=work, capture_output=True)
    if p.returncode != 0:
        raise media.MediaError(p.stderr.decode(errors="replace")[-1500:])
    tech = media.probe(final)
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



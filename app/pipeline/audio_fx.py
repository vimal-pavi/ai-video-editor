"""Original music beds and sound effects, synthesised locally with numpy (no samples, no licences, no network).

Music: six styles (upbeat, chill, hype, quirky, emotional, luxury) built from chords, bass, plucks/keys and a
drum kit, with a light reverb. The beat grid can be shifted so beats land on the edit's cuts (beat sync).
SFX: pop, bubble, boing, whoosh, swoosh_up, ding, sparkle, click, tick, impact, chime.
Everything is written as 48 kHz stereo 16-bit WAV.
"""
from __future__ import annotations

import logging
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger("ave.audio_fx")
SR = 48000
_rng = np.random.default_rng(7)


# ----------------------------------------------------------------------------------- dsp helpers
def _t(dur: float) -> np.ndarray:
    return np.arange(int(dur * SR)) / SR


def _env(n: int, a: float = 0.005, d: float = 0.1, s: float = 0.6, r: float = 0.1, hold: float | None = None) -> np.ndarray:
    """ADSR envelope over n samples (times in seconds)."""
    a_n, d_n, r_n = int(a * SR), int(d * SR), int(r * SR)
    hold_n = max(0, n - a_n - d_n - r_n) if hold is None else int(hold * SR)
    e = np.concatenate([np.linspace(0, 1, max(a_n, 1)), np.linspace(1, s, max(d_n, 1)), np.full(hold_n, s),
                        np.linspace(s, 0, max(r_n, 1))])
    if len(e) < n:
        e = np.pad(e, (0, n - len(e)))
    return e[:n]


def _decay(n: int, tau: float) -> np.ndarray:
    return np.exp(-np.arange(n) / (tau * SR))


def _lowpass_kernel(fc: float, taps: int = 101) -> np.ndarray:
    m = np.arange(taps) - (taps - 1) / 2
    k = np.sinc(2 * fc / SR * m) * np.hamming(taps)
    return k / k.sum()


def _lp(x: np.ndarray, fc: float, taps: int = 101) -> np.ndarray:
    return np.convolve(x, _lowpass_kernel(fc, taps), mode="same")


def _hp(x: np.ndarray, fc: float, taps: int = 101) -> np.ndarray:
    return x - _lp(x, fc, taps)


def _bp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return _lp(_hp(x, lo), hi)


def _noise(n: int) -> np.ndarray:
    return _rng.uniform(-1, 1, n)


def _saw(f: float, t: np.ndarray, harmonics: int = 14, detune: float = 0.0) -> np.ndarray:
    out = np.zeros_like(t)
    for k in range(1, harmonics + 1):
        if f * k > SR / 2 - 500:
            break
        out += np.sin(2 * np.pi * f * (1 + detune) * k * t) / k
    return out * 0.55


def _midi(n: float) -> float:
    return 440.0 * 2 ** ((n - 69) / 12)


def _reverb(x: np.ndarray, seconds: float = 1.4, wet: float = 0.22) -> np.ndarray:
    """Stereo convolution reverb with a synthetic decaying-noise impulse response. x: (n, 2)."""
    n_ir = int(seconds * SR)
    out = x.copy()
    for ch in range(2):
        ir = _lp(_noise(n_ir), 6000) * _decay(n_ir, seconds / 6)
        ir[: int(0.012 * SR)] = 0  # pre-delay
        ir /= np.sqrt((ir ** 2).sum()) + 1e-9
        size = 1 << int(np.ceil(np.log2(len(x) + n_ir)))
        y = np.fft.irfft(np.fft.rfft(x[:, ch], size) * np.fft.rfft(ir, size), size)[: len(x)]
        out[:, ch] = x[:, ch] + wet * y
    return out


def _add(buf: np.ndarray, sig: np.ndarray, at: int, pan: float = 0.0, gain: float = 1.0) -> None:
    """Mix mono `sig` into stereo `buf` at sample `at` with equal-power pan (-1 left .. 1 right)."""
    if at >= len(buf) or at + len(sig) <= 0:
        return
    if at < 0:
        sig, at = sig[-at:], 0
    sig = sig[: len(buf) - at]
    l, r = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    buf[at:at + len(sig), 0] += sig * gain * l
    buf[at:at + len(sig), 1] += sig * gain * r


def write_wav(path: Path, stereo: np.ndarray, peak_db: float = -1.0) -> Path:
    peak = np.abs(stereo).max() or 1.0
    y = stereo / peak * 10 ** (peak_db / 20)
    data = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())
    return path


# ----------------------------------------------------------------------------------- instruments
def kick(punch: float = 1.0) -> np.ndarray:
    t = _t(0.45)
    f = 45 + 110 * np.exp(-t / 0.03)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * _decay(len(t), 0.14)
    click = _hp(_noise(len(t)), 2000) * _decay(len(t), 0.004) * 0.3
    return np.tanh((body + click) * 1.6 * punch)


def snare() -> np.ndarray:
    t = _t(0.3)
    tone = np.sin(2 * np.pi * 190 * t) * _decay(len(t), 0.05) * 0.5
    noise = _bp(_noise(len(t)), 1200, 9000) * _decay(len(t), 0.07)
    return tone + noise


def clap() -> np.ndarray:
    n = int(0.3 * SR)
    out = np.zeros(n)
    for off in (0, 0.011, 0.022):
        i = int(off * SR)
        out[i:] += _bp(_noise(n - i), 900, 6000) * _decay(n - i, 0.012 if off < 0.02 else 0.09)
    return out * 0.8


def hat(open_: bool = False) -> np.ndarray:
    n = int((0.25 if open_ else 0.06) * SR)
    return _hp(_noise(n), 7000) * _decay(n, 0.08 if open_ else 0.012) * 0.5


def shaker() -> np.ndarray:
    n = int(0.08 * SR)
    return _hp(_noise(n), 5000) * _env(n, 0.02, 0.03, 0.2, 0.03) * 0.3


def rim() -> np.ndarray:
    t = _t(0.08)
    return (np.sin(2 * np.pi * 820 * t) * 0.6 + _hp(_noise(len(t)), 3000) * 0.4) * _decay(len(t), 0.012)


def pad(freqs: list[float], dur: float) -> np.ndarray:
    t = _t(dur)
    s = sum(_saw(f, t, 10, 0.003) + _saw(f, t, 10, -0.003) for f in freqs) / max(len(freqs), 1)
    return _lp(s, 1800) * _env(len(t), 0.25, 0.3, 0.8, 0.35) * 0.5


def keys(freqs: list[float], dur: float) -> np.ndarray:
    """Soft electric-piano chord."""
    t = _t(dur)
    s = sum(np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) * _decay(len(t), 0.25) for f in freqs)
    return s / max(len(freqs), 1) * _env(len(t), 0.006, 0.6, 0.35, 0.25) * 0.6


def pluck(f: float, dur: float = 0.25, bright: float = 4000) -> np.ndarray:
    t = _t(dur)
    return _lp(_saw(f, t, 12), bright) * _decay(len(t), dur / 3.5) * 0.6


def bass(f: float, dur: float) -> np.ndarray:
    t = _t(dur)
    s = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t)
    return np.tanh(s * 1.3) * _env(len(t), 0.004, 0.12, 0.75, 0.06) * 0.7


# ----------------------------------------------------------------------------------- music styles
MAJ, MIN, MAJ7, MIN7, DOM7 = (0, 4, 7), (0, 3, 7), (0, 4, 7, 11), (0, 3, 7, 10), (0, 4, 7, 10)
STYLES = {
    # bpm, key (MIDI root), chords [(degree semitones, quality)], drum patterns (16 steps per bar), lead
    "upbeat": dict(bpm=112, key=60, chords=[(0, MAJ), (7, MAJ), (9, MIN), (5, MAJ)], lead="pluck",
                   kick="1000001010000000", snare="0000100000001000", hat="1010101010101010", clap=True, reverb=0.18),
    "chill": dict(bpm=82, key=57, chords=[(0, MIN7), (5, MIN7), (10, DOM7), (3, MAJ7)], lead="keys",
                  kick="1000000010100000", snare="0000100000001000", hat="1011101110111011", swing=0.12, reverb=0.3,
                  lofi=True),
    "hype": dict(bpm=126, key=57, chords=[(0, MIN), (8, MAJ), (3, MAJ), (10, MAJ)], lead="stab",
                 kick="1000100010001000", snare="0000100000001000", hat="0010001000100010", open_hat=True, clap=True,
                 reverb=0.15),
    "quirky": dict(bpm=118, key=62, chords=[(0, MAJ), (9, MIN), (2, MIN), (7, MAJ)], lead="pizz",
                   kick="1000001000100000", snare="0000100000001000", hat="1111111111111111", shaker=True,
                   reverb=0.15),
    "emotional": dict(bpm=72, key=60, chords=[(9, MIN), (5, MAJ), (0, MAJ), (7, MAJ)], lead="piano",
                      kick="1000000000000000", snare="0000000000000000", hat="0000000000000000", reverb=0.4),
    "luxury": dict(bpm=96, key=58, chords=[(0, MAJ7), (5, MAJ7), (2, MIN7), (7, DOM7)], lead="keys",
                   kick="1000000100100000", snare="0000100000001000", hat="1010101010101010", rim=True, reverb=0.3),
}
MOOD_TO_STYLE = [
    (("hype", "energetic", "intense", "sport", "gym", "power", "epic", "bold", "aggressive"), "hype"),
    (("chill", "lofi", "lo-fi", "relax", "calm", "cozy", "soft", "aesthetic", "minimal"), "chill"),
    (("quirky", "funny", "playful", "cute", "fun", "silly", "comedy", "whimsical"), "quirky"),
    (("emotional", "cinematic", "inspir", "story", "heart", "sad", "nostalg", "dramatic"), "emotional"),
    (("luxury", "premium", "elegant", "classy", "fashion", "beauty", "sophisticated"), "luxury"),
]


def style_for(mood: str) -> str:
    m = (mood or "").lower()
    for keys_, style in MOOD_TO_STYLE:
        if any(k in m for k in keys_):
            return style
    return "upbeat"


def _render_loop(style: str, variant: int) -> np.ndarray:
    st = STYLES[style]
    beat = 60 / st["bpm"]
    step = beat / 4
    bar = beat * 4
    n = int(bar * 4 * SR)
    buf = np.zeros((n + SR * 2, 2))
    key = st["key"]
    for b, (deg, q) in enumerate(st["chords"]):
        t0 = b * bar
        root = key + deg
        notes = [root + i for i in q]
        freqs = [_midi(x) for x in notes]
        _add(buf, pad(freqs, bar), int(t0 * SR), gain=0.45 if style in ("emotional", "chill", "luxury") else 0.3)
        if st["lead"] in ("keys", "piano"):
            for hit in ((0, 2.0), (2.5, 1.5)) if st["lead"] == "keys" else ((0, 4.0),):
                _add(buf, keys(freqs, hit[1] * beat), int((t0 + hit[0] * beat) * SR), gain=0.55)
        # bass
        bnote = _midi(root - 24)
        pattern = {"hype": [0.5, 1.5, 2.5, 3.5], "quirky": [0, 1, 2, 3], "chill": [0, 2.5],
                   "emotional": [0], "luxury": [0, 1.5, 2.5], "upbeat": [0, 1.5, 2, 3]}[style]
        for k, p in enumerate(pattern):
            f = bnote * (2 if style == "quirky" and k % 2 else 1)
            _add(buf, bass(f, beat * (0.45 if style in ("hype", "quirky") else 0.9)), int((t0 + p * beat) * SR),
                 gain=0.55)
        # lead / arpeggio
        arp = notes + [notes[0] + 12]
        up = 12 if variant else 0
        for i in range(16):
            ts = t0 + i * step
            if st["lead"] == "pluck" and i % 2 == 0:
                _add(buf, pluck(_midi(arp[(i // 2) % len(arp)] + up), 0.3), int(ts * SR), pan=0.3 * ((i // 2) % 2 * 2 - 1),
                     gain=0.35)
            elif st["lead"] == "pizz" and i % 4 in (0, 3):
                _add(buf, pluck(_midi(arp[i % len(arp)] + 12 + up), 0.12, 6000), int(ts * SR),
                     pan=0.4 * (1 if i % 8 < 4 else -1), gain=0.4)
            elif st["lead"] == "stab" and i in (0, 3, 6, 10) and variant:
                _add(buf, pluck(_midi(notes[0] + 12), 0.18, 3000) + pluck(_midi(notes[1] + 12), 0.18, 3000),
                     int(ts * SR), gain=0.3)
            elif st["lead"] == "piano" and i % 2 == 0:
                _add(buf, keys([_midi(arp[(i // 2) % len(arp)] + 12)], 0.9), int(ts * SR), pan=0.2, gain=0.3)
        # drums
        for i in range(16):
            sw = st.get("swing", 0) * step if i % 2 else 0
            at = int((t0 + i * step + sw) * SR)
            if st["kick"][i] == "1":
                _add(buf, kick(), at, gain=0.9)
            if st["snare"][i] == "1":
                _add(buf, clap() if st.get("clap") else snare(), at, gain=0.5)
            if st["hat"][i] == "1":
                _add(buf, _lp(hat(), 11000, 31), at, pan=0.25, gain=0.16 if i % 2 else 0.24)
            if st.get("open_hat") and i % 4 == 2:
                _add(buf, _lp(hat(True), 11000, 31), at, pan=-0.2, gain=0.16)
            if st.get("shaker") and i % 2:
                _add(buf, shaker(), at, pan=-0.3, gain=0.5)
            if st.get("rim") and i in (6, 14):
                _add(buf, rim(), at, gain=0.35)
    # wrap the tail (reverb/decays past the loop end) back to the start so the loop is seamless
    loop = buf[:n].copy()
    loop[: len(buf) - n] += buf[n:]
    return loop


def synth_music(mood: str, duration: float, out: Path, first_beat_at: float = 0.0) -> tuple[Path, dict]:
    """Render an original track at least `duration` long. Returns (wav, info with style/bpm/beat times)."""
    style = style_for(mood)
    st = STYLES[style]
    beat = 60 / st["bpm"]
    a, b = _render_loop(style, 0), _render_loop(style, 1)
    total = int((duration + 4 * beat * 4) * SR)
    parts, k = [], 0
    while sum(len(p) for p in parts) < total + len(a):
        parts.append(a if (k // 2) % 2 == 0 else b)  # AABB form
        k += 1
    track = np.concatenate(parts)
    # intro: first bar without drums would need stems; instead a gentle 1-beat fade-in
    # beat sync: start reading the loop so that a beat lands exactly at first_beat_at
    offset = (-first_beat_at) % beat
    start = int(offset * SR)
    track = track[start:start + int(duration * SR) + SR]
    track = _reverb(track, 1.6, st["reverb"])
    if st.get("lofi"):
        track[:, 0] = _lp(track[:, 0], 5500)
        track[:, 1] = _lp(track[:, 1], 5500)
        crackle = np.zeros(len(track))
        idx = _rng.integers(0, len(track), int(duration * 6))
        crackle[idx] = _rng.uniform(-0.3, 0.3, len(idx))
        track += _lp(crackle, 4000)[:, None] * 0.15
    fade_in, fade_out = int(0.25 * SR), int(1.5 * SR)
    track[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    track[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None]
    track = np.tanh(track * 0.9)
    write_wav(out, track)
    beats = [round(first_beat_at + i * beat, 3) for i in range(int(duration / beat) + 1)]
    return out, {"style": style, "bpm": st["bpm"], "beats": beats}


def best_beat_phase(cut_times: list[float], bpm: int) -> float:
    """Phase (s) of the beat grid that puts the most cuts on a beat (beat-sync skill)."""
    beat = 60 / bpm
    if not cut_times:
        return 0.0
    best, best_err = 0.0, 1e9
    for ph in np.linspace(0, beat, 48, endpoint=False):
        err = sum(min((t - ph) % beat, beat - (t - ph) % beat) for t in cut_times)
        if err < best_err:
            best, best_err = float(ph), err
    return best


# ----------------------------------------------------------------------------------- sound effects
def sfx(kind: str) -> np.ndarray:
    if kind == "pop":
        t = _t(0.09)
        f = 500 + 900 * (t / t[-1])
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * _decay(len(t), 0.025) + _hp(_noise(len(t)), 3000) * _decay(len(t), 0.003) * 0.4
    if kind == "bubble":
        t = _t(0.12)
        f = 280 + 1100 * (t / t[-1]) ** 2
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(len(t), 0.005, 0.03, 0.5, 0.06)
    if kind == "boing":
        t = _t(0.45)
        f = (420 - 220 * t / t[-1]) * (1 + 0.12 * np.sin(2 * np.pi * 18 * t))
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * _decay(len(t), 0.16)
    if kind == "whoosh":
        n = int(0.4 * SR)
        e = np.sin(np.linspace(0, np.pi, n)) ** 2
        return (_bp(_noise(n), 300, 2500) * 0.8 + _bp(_noise(n), 2500, 9000) * 0.3) * e
    if kind == "swoosh_up":
        t = _t(0.3)
        f = 300 + 1600 * (t / t[-1]) ** 2
        e = (t / t[-1]) ** 1.5 * _decay(len(t), 0.5)
        return (np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.35 + _hp(_noise(len(t)), 1500) * 0.5) * e
    if kind == "ding":
        t = _t(0.9)
        return sum(a * np.sin(2 * np.pi * 1318 * r * t) * _decay(len(t), d)
                   for r, a, d in ((1, 1, 0.35), (2.76, 0.4, 0.15), (5.4, 0.2, 0.07)))
    if kind == "chime":
        out = np.zeros(int(0.9 * SR))
        for i, note in enumerate((84, 88, 91)):
            s = sfx_note(_midi(note), 0.7)
            at = int(i * 0.07 * SR)
            out[at:at + len(s)] += s[: len(out) - at]
        return out
    if kind == "sparkle":
        out = np.zeros(int(0.45 * SR))
        for i in range(7):
            f = _rng.uniform(2500, 5200)
            s = np.sin(2 * np.pi * f * _t(0.07)) * _decay(int(0.07 * SR), 0.018)
            at = int(_rng.uniform(0, 0.35) * SR)
            out[at:at + len(s)] += s * 0.6
        return out
    if kind == "click":
        n = int(0.012 * SR)
        return _hp(_noise(n), 2500) * _decay(n, 0.002)
    if kind == "tick":
        t = _t(0.03)
        return np.sin(2 * np.pi * 1700 * t) * _decay(len(t), 0.005)
    if kind == "impact":
        t = _t(0.7)
        f = 40 + 90 * np.exp(-t / 0.05)
        boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * _decay(len(t), 0.22)
        crack = _lp(_noise(len(t)), 5000) * _decay(len(t), 0.03)
        return np.tanh((boom * 1.4 + crack * 0.6) * 1.5)
    return np.zeros(1)


def sfx_note(f: float, dur: float) -> np.ndarray:
    t = _t(dur)
    return (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)) * _decay(len(t), dur / 4)


SFX_KINDS = ["pop", "bubble", "boing", "whoosh", "swoosh_up", "ding", "chime", "sparkle", "click", "tick", "impact"]


def build_sfx_track(events: list[tuple[float, str, float]], duration: float, out: Path) -> Path | None:
    """events: (time_s, kind, gain_db). Returns a stereo WAV the length of the video, or None if empty."""
    events = [e for e in events if 0 <= e[0] < duration and e[1] in SFX_KINDS]
    if not events:
        return None
    buf = np.zeros((int(duration * SR) + 1, 2))
    cache: dict[str, np.ndarray] = {}
    for t, kind, gain_db in events:
        if kind not in cache:
            s = sfx(kind)
            cache[kind] = s / (np.abs(s).max() or 1)
        pan = {"whoosh": -0.3, "swoosh_up": 0.2, "sparkle": 0.25}.get(kind, 0.0)
        _add(buf, cache[kind], int(t * SR), pan=pan, gain=10 ** (gain_db / 20))
    # keep absolute levels (do not renormalise: gains are relative to full scale)
    data = (np.clip(buf, -1, 1) * 32767).astype("<i2")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())
    return out


# ----------------------------------------------------------------------------------- music bed (deterministic ducking)
import re as _re
import subprocess as _sp


def loudness_lufs(path: Path, duration: float | None = None, loop: bool = False) -> float | None:
    """Integrated loudness (EBU R128) of a file, optionally looped/trimmed to `duration`."""
    cmd = ["ffmpeg", "-nostats", "-hide_banner"]
    if loop:
        cmd += ["-stream_loop", "-1"]
    cmd += ["-i", str(path)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vn", "-af", "ebur128=framelog=quiet", "-f", "null", "-"]
    p = _sp.run(cmd, capture_output=True)
    m = _re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", p.stderr.decode(errors="replace"))
    if not m or m[-1] == "-inf":
        return None
    v = float(m[-1])
    return v if v > -70 else None


def decode_stereo(path: Path, duration: float, loop: bool = True) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error"] + (["-stream_loop", "-1"] if loop else []) + [
        "-i", str(path), "-t", f"{duration:.3f}", "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"]
    p = _sp.run(cmd, capture_output=True, check=True)
    x = np.frombuffer(p.stdout, dtype="<f4").reshape(-1, 2).astype(np.float64)
    n = int(round(duration * SR))
    if len(x) < n:
        x = np.vstack([x, np.zeros((n - len(x), 2))])
    return x[:n]


def merge_regions(spans: list[tuple[float, float]], gap: float = 0.45, min_len: float = 0.15) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if b - a >= min_len]


def speech_regions_from_audio(path: Path, duration: float) -> list[tuple[float, float]]:
    """Where the original audio is active (used when there is no transcript): 50 ms RMS gate."""
    try:
        x = decode_stereo(path, duration, loop=False).mean(axis=1)
    except Exception:  # noqa: BLE001 - no audio stream
        return []
    hop = SR // 20
    k = len(x) // hop
    if k == 0:
        return []
    rms = np.sqrt((x[: k * hop].reshape(k, hop) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    if db.max() < -50:
        return []
    gate = max(-45.0, float(np.percentile(db, 95)) - 20)
    spans, start = [], None
    for i, on in enumerate(db > gate):
        if on and start is None:
            start = i
        elif not on and start is not None:
            spans.append((start / 20, i / 20))
            start = None
    if start is not None:
        spans.append((start / 20, k / 20))
    return merge_regions(spans, gap=0.4, min_len=0.2)


def duck_gain_db(duration: float, regions: list[tuple[float, float]], under_db: float, gap_db: float,
                 rate: int = 100, outro_at: float | None = None, outro_db: float = 0.0) -> np.ndarray:
    """Gain curve (dB, at `rate` Hz): `gap_db` between phrases, `under_db` while someone speaks.
    Dips 0.12 s before a phrase (fast), comes back 0.35 s after it (slow, no pumping on short gaps)."""
    n = int(duration * rate) + 2
    target = np.full(n, gap_db)
    for a, b in regions:
        target[max(0, int((a - 0.12) * rate)):min(n, int((b + 0.35) * rate) + 1)] = under_db
    if outro_at is not None:  # after the last line the music takes over (payoff + end card)
        target[max(0, int(outro_at * rate)):] = outro_db
    g = np.empty(n)
    cur = target[0]
    down, up = 1 - np.exp(-1 / (0.04 * rate)), 1 - np.exp(-1 / (0.25 * rate))
    for i in range(n):
        cur += (target[i] - cur) * (down if target[i] < cur else up)
        g[i] = cur
    return g


def build_music_bed(music: Path, duration: float, regions: list[tuple[float, float]], under_db: float,
                    gap_db: float, out: Path, voice_lufs: float = -16.0,
                    outro_at: float | None = None) -> tuple[Path, dict]:
    """Music looped to the video length, levelled to the voice's loudness, then ducked by a known amount.
    Levels are relative to the (loudness-normalised) voice, so `under_db=-10` means 10 dB under the voice."""
    lufs = loudness_lufs(music, duration, loop=True)
    x = decode_stereo(music, duration, loop=True)
    base = (voice_lufs - lufs) if lufs is not None else 0.0
    base = min(base, 30.0)  # near-silent track: don't blow up the noise floor
    if regions:
        g = duck_gain_db(duration, regions, under_db, gap_db, outro_at=outro_at)
        curve = np.interp(np.arange(len(x)) / SR, np.arange(len(g)) / 100, g)
    else:
        curve = np.zeros(len(x))  # no voice: music is the soundtrack
    y = x * (10 ** ((base + curve) / 20))[:, None]
    fi, fo = int(0.4 * SR), int(1.5 * SR)
    y[:fi] *= np.linspace(0, 1, fi)[:, None] if len(y) >= fi else 1
    if len(y) > fo:
        y[-fo:] *= np.linspace(1, 0, fo)[:, None]
    peak = np.abs(y).max()
    if peak > 0.98:  # soft-limit only the rare overs; the master loudnorm sets the final level
        y = np.tanh(y / 0.98) * 0.98
    data = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())
    sp = sum(b - a for a, b in regions)
    return out, {"music_lufs_in": lufs, "under_voice_db": round(under_db, 1) if regions else None,
                 "between_phrases_db": round(gap_db, 1) if regions else 0.0,
                 "speech_seconds": round(sp, 1), "outro_swell_at": round(outro_at, 2) if outro_at else None}

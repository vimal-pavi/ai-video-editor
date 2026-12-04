"""Background music is actually audible in the final file: under the voice while speaking, louder between phrases.

Measured on the output itself (not on settings): the 'voice' is a 440 Hz tone that is on only while words are
spoken, so everything outside that band is music.
Run: AVE_LLM=mock python -m pytest -q tests/test_music.py
"""
from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

os.environ.setdefault("AVE_LLM", "mock")
os.environ.setdefault("AVE_WHISPER_DOWNLOAD_TIMEOUT", "20")

# speech 0.5-4.5 s and 7-11 s, gap 4.5-7 s, tail 11-12 s
PHRASES = [(0.5, 4.5), (7.0, 11.0)]


def _audio(path) -> np.ndarray:
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype="<f4").astype(np.float64)


def _music_vs_voice_db(x: np.ndarray, a: float, b: float) -> tuple[float, float]:
    """(music dB, voice dB) in [a, b]: voice = 400-480 Hz band, music = everything else."""
    seg = x[int(a * 48000):int(b * 48000)]
    F = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / 48000)
    band = (f > 400) & (f < 480)
    n = len(seg) ** 2  # per-sample power, so windows of different lengths compare
    return 10 * np.log10(F[~band].sum() / n + 1e-15), 10 * np.log10(F[band].sum() / n + 1e-15)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("music")
    raw = tmp / "raw.mp4"
    on = "+".join(f"between(t,{a},{b})" for a, b in PHRASES)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=720x1280:r=30:d=12",
                    "-f", "lavfi", "-i", "sine=f=440:r=48000:d=12", "-af", f"volume='0.5*({on})':eval=frame",
                    "-c:v", "libx264", "-c:a", "aac", "-ac", "2", str(raw)], check=True)
    from app.models import WordTiming
    from app.pipeline import analysis

    b = analysis.run_analysis([raw], [], "12 second reel with music", tmp)
    words = []
    for a, e in PHRASES:
        k = int((e - a) / 0.4)
        words += [WordTiming(word=f"w{i}", start=a + i * 0.4, end=a + i * 0.4 + 0.35) for i in range(k)]
    return b, tmp, words


def _render(b, tmp, name, words, **upd):
    from app.models import Segment
    from app.pipeline import director, renderer

    b.raw[0].audio.words = words
    s = director.heuristic_script(b)
    s = s.model_copy(update={"burn_captions": False, "progress_bar": False, "cta_card": "",
                             "captions": s.captions.model_copy(update={"sfx": False}),
                             "segments": [Segment(id="s1", source="raw:0", src_start=0, src_end=12)], **upd})
    return renderer.render(s, b, tmp / name)


@pytest.mark.parametrize("transcript", [True, False])
def test_music_audible_and_ducked(bundle, transcript):
    b, tmp, words = bundle
    r = _render(b, tmp, f"gen_{transcript}", words if transcript else [], music_source="generated",
                music_volume_db=-10)
    assert r.music_credit and r.music_credit["provider"] == "generated"
    x = _audio(r.path)
    assert abs(len(x) / 48000 - 12) < 0.1, f"audio track is {len(x) / 48000:.2f}s, video 12s"
    m_end, _ = _music_vs_voice_db(x, 11.0, 11.8)
    assert m_end > -60, "music missing at the end"
    m_sp, v_sp = _music_vs_voice_db(x, 1.0, 4.0)
    m_gap, v_gap = _music_vs_voice_db(x, 5.2, 6.6)
    under = m_sp - v_sp
    # clearly audible but under the voice while speaking
    assert -16 <= under <= -5, f"music {under:.1f} dB vs voice while speaking"
    # swells between phrases
    assert m_gap - m_sp >= 4, f"music between phrases only {m_gap - m_sp:.1f} dB louder"
    assert v_gap < m_gap, "gap should be music, not voice"


def test_music_louder_setting_is_louder(bundle):
    b, tmp, words = bundle
    soft = _audio(_render(b, tmp, "soft", words, music_source="generated", music_volume_db=-14).path)
    loud = _audio(_render(b, tmp, "loud", words, music_source="generated", music_volume_db=-7).path)
    d_soft = np.subtract(*_music_vs_voice_db(soft, 1.0, 4.0))
    d_loud = np.subtract(*_music_vs_voice_db(loud, 1.0, 4.0))
    assert d_loud - d_soft >= 4, (d_soft, d_loud)


def test_none_from_director_is_overridden(bundle):
    b, _, _ = bundle
    from app.pipeline import director

    s = director.heuristic_script(b).model_copy(update={"music_source": "none", "music_volume_db": -24})
    s = director.sanitize(s, b)
    assert s.music_source == "auto" and s.music_volume_db == -15

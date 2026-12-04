"""Background music: the user's own upload always wins; otherwise pick a stock track by mood.

Stock source: Jamendo API (free developer key, env JAMENDO_CLIENT_ID). Tracks are Creative Commons;
only tracks WITHOUT the NonCommercial clause are requested, and their licence URL is stored next to
the render so it can be shown to the user. Ads at scale should move to a paid commercial library
(Epidemic Sound / Soundstripe / Artlist) — the `pick_track` interface stays the same.
"""
from __future__ import annotations

import json
import logging
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

log = logging.getLogger("ave.music")

MOOD_TAGS = {
    "quirky": "funky+happy", "fun": "happy+upbeat", "energetic": "energetic+electronic", "upbeat": "upbeat+pop",
    "premium": "elegant+ambient", "luxury": "elegant+lounge", "calm": "calm+ambient", "emotional": "emotional+piano",
    "cinematic": "cinematic+epic", "educational": "corporate+light", "minimal": "minimal+electronic",
    "funny": "funny+quirky", "inspiring": "inspirational+uplifting",
}


def configured() -> bool:
    return bool(os.getenv("JAMENDO_CLIENT_ID"))


def tags_for(mood: str) -> str:
    m = (mood or "").lower()
    for k, v in MOOD_TAGS.items():
        if k in m:
            return v
    words = re.findall(r"[a-z]+", m)[:2]
    return "+".join(words) or "upbeat"


def pick_track(mood: str, min_duration: float, out_dir: Path) -> tuple[Path, dict] | None:
    if not configured():
        return None
    q = {
        "client_id": os.environ["JAMENDO_CLIENT_ID"], "format": "json", "limit": "10", "audioformat": "mp32",
        "fuzzytags": tags_for(mood), "order": "popularity_month", "ccnc": "false", "include": "licenses",
        "durationbetween": f"{int(max(min_duration, 10))}_600", "audiodlformat": "mp32",
    }
    url = "https://api.jamendo.com/v3.0/tracks/?" + urllib.parse.urlencode(q, safe="+_")
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            results = json.loads(r.read()).get("results", [])
    except Exception as e:
        log.warning("stock music search failed: %s", e)
        return None
    for t in results:
        lic = t.get("license_ccurl", "")
        if "nc" in lic.split("/licenses/")[-1].split("/")[0]:
            continue  # NonCommercial: never usable in ads
        src = t.get("audiodownload") or t.get("audio")
        if not src or not t.get("audiodownload_allowed", True):
            continue
        out = out_dir / f"stock_{t['id']}.mp3"
        try:
            with urllib.request.urlopen(src, timeout=120) as r:
                out.write_bytes(r.read())
        except Exception as e:
            log.warning("download failed for track %s: %s", t.get("id"), e)
            continue
        return out, {"provider": "jamendo", "id": t["id"], "title": t.get("name"), "artist": t.get("artist_name"),
                     "license": lic, "url": t.get("shareurl")}
    return None

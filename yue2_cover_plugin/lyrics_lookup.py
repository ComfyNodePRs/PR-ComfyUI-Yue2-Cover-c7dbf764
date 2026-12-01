"""Online published lyrics lookup (NetEase Cloud Music LRC) adapted from Ornn8/yue2-cover/yue2_cover/lyrics_step.py.

When enabled (`lyrics_lookup=True`, default), this module:
1. Corrects Whisper transcription typos in the singer's `timbre` reference lyrics using published lyrics
   (preserving only the exact lines sung in the clip).
2. Upgrades untimed target song lyrics (plain text or `[Verse]`/`[Chorus]` blocks) to timestamped LRC
   `[mm:ss.xx]` lines when a high-confidence published match fits the target score's duration, enabling
   exact time-to-section alignment and Chinese `held_tails` note ties.

Offline, slow network, or original/custom lyrics always fall back silently and never fail a cover.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import re
import time
import urllib.parse
import urllib.request

from .lyrics_planner import HAN, UNIT

logger = logging.getLogger("ComfyUI-Yue2-Cover")

SEARCH_URL = "https://music.163.com/api/cloudsearch/pc"
LYRIC_URL = "https://music.163.com/api/song/lyric?id={}&lv=1"
HEADERS = {
    "Referer": "https://music.163.com/",
    "User-Agent": "Mozilla/5.0",
    "Content-Type": "application/x-www-form-urlencoded",
}
TIMEOUT = 6.0
BUDGET = 25.0
MAX_QUERIES = 3
MAX_CANDIDATES = 8
MIN_LINES = 3
ACCEPT_SCORE = 0.50
CLOSE_RATIO = 0.50

NOISE_WORDS = (
    "作词", "作曲", "编曲", "混音", "母带", "字幕", "独播", "剧场",
    "词曲", "订阅", "点赞", "转发", "打赏", "Amara",
)
CREDIT_RE = re.compile(r"^\s*[^：:]{1,12}[：:]|【.*】|^\s*\(.*\)\s*$|^\s*（.*）\s*$")
STAMP_RE = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:\.\d{1,3})?)\]")

_LOOKUP_CACHE: dict[str, dict] = {}


def plain_units(text: str) -> str:
    return "".join(UNIT.findall(text or "")).lower()


def extract_query_lines(lines: list[str]) -> list[str]:
    """Extract deduplicated lines of >=4 sung units, filtering credits/noise."""
    out: list[str] = []
    for raw in lines:
        text = (raw or "").strip()
        if not text or text.startswith("[") or any(nw in text for nw in NOISE_WORDS) or CREDIT_RE.search(text):
            continue
        cjk = len(HAN.findall(text)) >= 0.5 * max(1, len(UNIT.findall(text)))
        parts = re.split(r"[，。,.!?！？\s]+" if cjk else r"[，。,.!?！？]+", text)
        for p in parts:
            p = p.strip()
            if len(UNIT.findall(p)) >= 4:
                out.append(p)
    return list(dict.fromkeys(out))


def parse_netease_lrc(text: str) -> list[tuple[float, str]]:
    """Parse timed LRC text into sorted `[(seconds, line)]`, excluding credits and blank lines."""
    out: list[tuple[float, str]] = []
    for raw in (text or "").splitlines():
        stamps = STAMP_RE.findall(raw)
        words = STAMP_RE.sub("", raw).split("\t")[0].strip()
        if not stamps or not UNIT.search(words) or CREDIT_RE.search(words):
            continue
        if any(nw in words for nw in NOISE_WORDS):
            continue
        for mm, ss in stamps:
            out.append((int(mm) * 60.0 + float(ss), words))
    return sorted(out, key=lambda item: item[0])


def _post_json(url: str, data: dict, deadline: float) -> dict:
    body = urllib.parse.urlencode(data).encode("utf-8")
    timeout = max(1.0, min(TIMEOUT, deadline - time.monotonic()))
    req = urllib.request.Request(url, data=body, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _get_json(url: str, deadline: float) -> dict:
    timeout = max(1.0, min(TIMEOUT, deadline - time.monotonic()))
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def line_overlap(query_lines: list[str], published_texts: list[str]) -> float:
    """Share of query lines that closely match at least one published line."""
    pub_plain = [plain_units(t) for t in published_texts if plain_units(t)]
    if not query_lines or not pub_plain:
        return 0.0
    close = 0
    for ln in query_lines:
        a = plain_units(ln)
        if not a:
            continue
        best = max(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() for b in pub_plain)
        if best >= CLOSE_RATIO:
            close += 1
    return close / len(query_lines)


def lookup_published_lrc(lines: list[str]) -> dict:
    """Search NetEase Cloud Music for published timed LRC lyrics matching `lines`.

    Returns `{'song': {'id', 'name', 'artist'} | None, 'score': float, 'lrc': [(t, text), ...], 'why': str}`.
    Never raises on network or API failures.
    """
    q_lines = extract_query_lines(lines)
    if len(q_lines) < MIN_LINES:
        return {"song": None, "score": 0.0, "lrc": [], "why": "too_few_lines"}

    cache_key = hashlib.sha256("\n".join(q_lines).encode("utf-8")).hexdigest()[:24]
    if cache_key in _LOOKUP_CACHE:
        return _LOOKUP_CACHE[cache_key]

    deadline = time.monotonic() + BUDGET
    queries = sorted(q_lines, key=lambda ln: -len(UNIT.findall(ln)))[:MAX_QUERIES]
    candidates: dict[int, dict] = {}
    try:
        for q in queries:
            if time.monotonic() >= deadline:
                break
            found = _post_json(SEARCH_URL, {"s": q, "type": 1006, "limit": 5, "offset": 0}, deadline)
            for song in (found.get("result") or {}).get("songs") or []:
                sid = song.get("id")
                if sid is None:
                    continue
                candidates.setdefault(
                    sid,
                    {
                        "id": sid,
                        "name": song.get("name", ""),
                        "artist": ",".join(a.get("name", "") for a in (song.get("ar") or []) if a.get("name")),
                    },
                )
            if len(candidates) >= MAX_CANDIDATES:
                break

        best: tuple[float, dict, list[tuple[float, str]]] | None = None
        for song in list(candidates.values())[:MAX_CANDIDATES]:
            if time.monotonic() >= deadline:
                break
            lyric_resp = _get_json(LYRIC_URL.format(song["id"]), deadline)
            raw_lrc = ((lyric_resp.get("lrc") or {}).get("lyric")) or ""
            lrc = parse_netease_lrc(raw_lrc)
            if not lrc:
                continue
            score = line_overlap(q_lines, [txt for _, txt in lrc])
            if best is None or score > best[0]:
                best = (score, song, lrc)

        if best is None or best[0] < ACCEPT_SCORE:
            res = {
                "song": None,
                "score": round(best[0], 3) if best else 0.0,
                "lrc": [],
                "why": "no_close_match",
            }
        else:
            score, song, lrc = best
            res = {"song": song, "score": round(score, 3), "lrc": lrc, "why": "ok"}
    except Exception as exc:
        logger.warning("Online lyrics lookup failed (continuing with local lyrics): %s", exc)
        res = {"song": None, "score": 0.0, "lrc": [], "why": type(exc).__name__}

    _LOOKUP_CACHE[cache_key] = res
    return res


def correct_ref_lyrics_with_lookup(heard_lines: list[str]) -> list[str]:
    """Use NetEase published lyrics to fix minor Whisper typos in `timbre` reference lyrics."""
    if len(heard_lines) < MIN_LINES:
        return heard_lines
    res = lookup_published_lrc(heard_lines)
    if not res["song"] or not res["lrc"]:
        return heard_lines

    # Build searchable published phrase pool (full lines + space-split sub-phrases for CJK)
    pub_phrases: list[tuple[str, str]] = []
    for _, txt in res["lrc"]:
        p = plain_units(txt)
        if p:
            pub_phrases.append((p, txt.strip()))
        if len(HAN.findall(txt)) >= 4 and " " in txt:
            for sub in txt.split():
                sp = plain_units(sub)
                if len(sp) >= 3:
                    pub_phrases.append((sp, sub.strip()))

    corrected: list[str] = []
    n_fixed = 0
    for ln in heard_lines:
        a = plain_units(ln)
        if len(a) < 3:
            corrected.append(ln)
            continue
        best_r = 0.0
        best_txt = ln
        for b, orig_txt in pub_phrases:
            if abs(len(a) - len(b)) > max(1, int(0.25 * len(a))):
                continue
            r = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
            if r > best_r:
                best_r = r
                best_txt = orig_txt
        if best_r >= 0.60 and best_txt != ln:
            corrected.append(best_txt)
            n_fixed += 1
        else:
            corrected.append(ln)

    if n_fixed:
        logger.info(
            "Online lyrics lookup matched timbre clip '%s - %s' (score=%.2f) and corrected %d/%d lines.",
            res["song"]["name"],
            res["song"]["artist"],
            res["score"],
            n_fixed,
            len(heard_lines),
        )
    return corrected


def _fmt_stamp(t: float) -> str:
    t = max(0.0, float(t))
    mm = int(t // 60)
    ss = t - mm * 60
    return f"[{mm:02d}:{ss:05.2f}]"


def upgrade_target_lyrics_to_lrc(user_lyrics: str, target_seconds: float, min_score: float = 0.65) -> str:
    """If `user_lyrics` has no LRC timestamps, look up published LRC and return timed LRC if it cleanly fits."""
    if not (user_lyrics or "").strip():
        return user_lyrics
    # Already has LRC timestamps -> keep as-is
    if len(STAMP_RE.findall(user_lyrics)) >= 4:
        return user_lyrics

    raw_lines = [
        ln.strip()
        for ln in user_lyrics.splitlines()
        if ln.strip() and not ln.strip().startswith("[") and UNIT.search(ln)
    ]
    if len(raw_lines) < 4:
        return user_lyrics

    res = lookup_published_lrc(raw_lines)
    if not res["song"] or not res["lrc"] or res["score"] < min_score:
        return user_lyrics

    lrc = res["lrc"]
    # Case 1: Full-song match (LRC duration fits within target_seconds + 25s)
    if target_seconds >= 75.0 and lrc[-1][0] <= target_seconds + 25.0:
        fitted = [(t, txt) for t, txt in lrc if t <= target_seconds + 3.0]
        if len(fitted) >= 4:
            logger.info(
                "Online lyrics lookup matched '%s - %s' (score=%.2f, %d timed LRC lines).",
                res["song"]["name"],
                res["song"]["artist"],
                res["score"],
                len(fitted),
            )
            return "\n".join(f"{_fmt_stamp(t)}{txt}" for t, txt in fitted) + "\n"

    # Case 2: Excerpt match (find contiguous window of published LRC matching user_lines within target_seconds)
    pub_plain = [plain_units(txt) for _, txt in lrc]
    matched_indices: list[int] = []
    search_from = 0
    for ln in raw_lines:
        a = plain_units(ln)
        if not a:
            continue
        best_idx = None
        best_r = 0.0
        for j in range(search_from, len(pub_plain)):
            r = difflib.SequenceMatcher(None, a, pub_plain[j], autojunk=False).ratio()
            if r >= 0.55 and r > best_r:
                best_r = r
                best_idx = j
                if r >= 0.85:
                    break
        if best_idx is not None:
            matched_indices.append(best_idx)
            search_from = best_idx + 1

    if len(matched_indices) >= max(4, int(0.65 * len(raw_lines))):
        lo, hi = matched_indices[0], matched_indices[-1]
        sub = lrc[lo : hi + 1]
        span = sub[-1][0] - sub[0][0]
        if span <= target_seconds + 5.0:
            t0 = sub[0][0]
            logger.info(
                "Online lyrics lookup matched excerpt '%s - %s' (score=%.2f, %d timed lines, span=%.1fs).",
                res["song"]["name"],
                res["song"]["artist"],
                res["score"],
                len(sub),
                span,
            )
            return "\n".join(f"{_fmt_stamp(t - t0)}{txt}" for t, txt in sub) + "\n"

    return user_lyrics

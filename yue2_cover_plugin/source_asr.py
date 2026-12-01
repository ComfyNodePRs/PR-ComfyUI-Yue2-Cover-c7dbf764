"""Word-timed Whisper ASR on optional `source_audio` with unheard-span refilling.

Adapted from Ornn8/yue2-cover/yue2_cover/asr_step.py (Apache-2.0).
Used when the user connects `source_audio` and leaves `lyrics` empty:
1. Detects language from the most-sung 30s window of the target ABC score;
2. Runs Whisper with `word_timestamps=True` and filters hallucinated repeats (`heard_noise`) and prompt echoes (`prompt_echo`);
3. Re-transcribes any sung stretches missed by the whole-song pass using `clip_timestamps`;
4. Formats timed `[mm:ss.xx]` LRC lines (and optionally upgrades them via NetEase `lyrics_lookup`).
"""

from __future__ import annotations

import logging
from pathlib import Path
import re
import tempfile

import numpy as np
import soundfile as sf
import torch

from .lyrics_lookup import (
    NOISE_WORDS,
    _fmt_stamp,
    correct_ref_lyrics_with_lookup,
    upgrade_target_lyrics_to_lrc,
)
from .lyrics_planner import HAN, UNIT, TargetScoreTimeline
from .whisper_backend import ZH_PROMPT, load_audio_16k_mono, transcribe_audio_hf

logger = logging.getLogger("ComfyUI-Yue2-Cover")

PHRASE_GAP = 1.5
NEAR = 1.0
PAD = 0.5
MIN_SPAN = 2.0


def heard_noise(text: str, seconds: float) -> bool:
    """Drop segments Whisper hallucinated: impossibly fast or one short unit repeated."""
    chars = re.sub(r"[\s\W_]+", "", text or "")
    if len(chars) >= 12 and len(chars) > 12 * max(seconds, 0.1) + 4:
        return True
    for size in range(1, 7):
        unit = chars[:size]
        if len(chars) >= 16 and unit and chars.count(unit) >= 6 and chars.count(unit) * size >= 0.8 * len(chars):
            return True
    return False


def prompt_echo(text: str, prompt: str) -> bool:
    """Drop segments that merely echo the Chinese decoding prompt."""
    chars = re.sub(r"[\s\W_]+", "", text or "")
    base = re.sub(r"[\s\W_]+", "", prompt or "")
    if len(chars) < 4 or len(base) < 2:
        return False
    pieces = {base[i : i + 2] for i in range(len(base) - 1)}
    inside = sum(c in base for c in chars)
    return inside >= 0.8 * len(chars) and any(chars.count(piece) >= 2 for piece in pieces)


def _segments_of(result: dict, prompt: str = "") -> list[dict]:
    out = []
    for s in result.get("segments", []):
        txt = (s.get("text") or "").strip()
        dur = float(s.get("end", 0.0)) - float(s.get("start", 0.0))
        if not txt or heard_noise(txt, dur) or prompt_echo(txt, prompt):
            continue
        out.append({
            "start": round(float(s["start"]), 3),
            "end": round(float(s["end"]), 3),
            "text": txt,
            "words": [
                {"w": w.get("word", ""), "s": round(float(w.get("start", 0.0)), 3), "e": round(float(w.get("end", 0.0)), 3)}
                for w in s.get("words", [])
            ],
        })
    # Drop runs of >=3 consecutive identical short hallucinated segments (e.g. "oh", "walk", "I'm a woman")
    cleaned: list[dict] = []
    i = 0
    while i < len(out):
        key = re.sub(r"[\s\W_]+", "", out[i]["text"]).lower()
        j = i + 1
        while j < len(out) and re.sub(r"[\s\W_]+", "", out[j]["text"]).lower() == key:
            j += 1
        if j - i >= 3 and len(key) <= 16:
            i = j
            continue
        cleaned.extend(out[i:j])
        i = j
    return cleaned


def unheard_spans(segments: list[dict], notes: list[tuple[float, float]]) -> list[list[float]]:
    """Find stretches of vocal notes in the ABC score that no real Whisper word starts near."""
    starts = sorted(
        w["s"]
        for s in segments
        if not any(nw in s["text"] for nw in NOISE_WORDS)
        for w in s.get("words", [])
    )
    spans: list[list[float]] = []
    for a, b in notes:
        if any(a - NEAR <= t <= b + NEAR for t in starts):
            continue
        if spans and a - spans[-1][1] < PHRASE_GAP:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    return [[max(0.0, a - PAD), b + PAD] for a, b in spans if b - a >= MIN_SPAN]


def merge_heard(segments: list[dict], again: list[dict], spans: list[list[float]]) -> list[dict]:
    def inside(seg: dict) -> bool:
        mid = (seg["start"] + seg["end"]) / 2.0
        return any(a <= mid < b for a, b in spans)

    return sorted(
        [s for s in segments if not inside(s)] + [s for s in again if inside(s)],
        key=lambda s: s["start"],
    )


def clamp_spans(spans: list[list[float]], length: float) -> list[list[float]]:
    return [[a, min(b, length)] for a, b in spans if a < length - 0.5]


def _segments_to_lrc(segments: list[dict]) -> str:
    lrc_lines: list[str] = []
    for seg in segments:
        txt = seg["text"].strip()
        if not txt:
            continue
        cjk = len(HAN.findall(txt)) >= 0.5 * max(1, len(UNIT.findall(txt)))
        parts = [
            p.strip()
            for p in re.split(r"[，。,.!?！？]+" if cjk else r"[,.!?！？]+", txt)
            if UNIT.search(p) and not any(nw in p for nw in NOISE_WORDS)
        ]
        if not parts:
            continue
        t0, t1 = float(seg["start"]), float(seg["end"])
        for idx, part in enumerate(parts):
            t = t0 + (t1 - t0) * (idx / max(1, len(parts)))
            lrc_lines.append(f"{_fmt_stamp(t)}{part}")
    return "\n".join(lrc_lines) + ("\n" if lrc_lines else "")


def _try_netease_upgrade(heard_lrc: str, target_seconds: float) -> str | None:
    if not heard_lrc.strip():
        return None
    lrc_lines = [ln for ln in heard_lrc.splitlines() if ln.strip()]
    stamps = [re.match(r"^(\[\d+:\d+(?:\.\d+)?\])", ln) for ln in lrc_lines]
    plain_lines = [re.sub(r"^\[\d+:\d+(?:\.\d+)?\]", "", ln).strip() for ln in lrc_lines]
    plain_heard = "\n".join(plain_lines)
    upgraded = upgrade_target_lyrics_to_lrc(plain_heard, target_seconds=target_seconds, min_score=0.50)
    if upgraded != plain_heard:
        return upgraded
    # Fallback for short clips (e.g. timbre excerpts): fix Whisper typos in-place while keeping timestamps
    corrected = correct_ref_lyrics_with_lookup(plain_lines)
    if corrected != plain_lines:
        rebuilt = [
            f"{m.group(1) if m else ''}{txt}"
            for m, txt in zip(stamps, corrected)
        ]
        return "\n".join(rebuilt) + "\n"
    return None


def transcribe_source_audio_to_lrc(
    source_audio: dict,
    target_abc: str = "",
    checkpoints_dir: str | Path | None = None,
    lyrics_lookup: bool = True,
    language_hint: str = "",
    whisper_model: str = "",
) -> str:
    """Transcribe `source_audio` with HuggingFace Whisper (`ComfyUI/models/whisper/`) + optional NetEase LRC lookup."""
    waveform = source_audio["waveform"]
    sr = int(source_audio["sample_rate"])
    wav = waveform[0] if waveform.ndim == 3 else waveform
    wav_np = np.ascontiguousarray(wav.detach().float().cpu().numpy().T, dtype=np.float32)
    audio_seconds = len(wav_np) / max(1, sr)

    notes: list[tuple[float, float]] = []
    target_seconds = audio_seconds
    if (target_abc or "").strip():
        try:
            timeline = TargetScoreTimeline(target_abc)
            notes = [
                (timeline.seconds(n[0]), timeline.seconds(n[0] + n[2]))
                for n in timeline.vocal.notes
            ]
            if timeline.bars:
                target_seconds = timeline.seconds(timeline.bars[-1][0] + timeline.bars[-1][1])
        except Exception as exc:
            logger.warning("Ignoring invalid optional ABC in AudioToLyrics (%s).", exc)

    starts = [a for a, _ in notes]
    detect_begin = max(starts, key=lambda s: sum(1 for a in starts if s <= a < s + 30.0)) if starts else 0.0

    with tempfile.TemporaryDirectory(prefix="yue2_src_asr_") as tmp:
        wav_path = Path(tmp) / "source.flac"
        sf.write(str(wav_path), wav_np, sr, format="FLAC")

        lang, raw_segs = transcribe_audio_hf(
            wav_path=wav_path,
            language_hint=language_hint,
            checkpoints_dir=checkpoints_dir,
            word_timestamps=True,
            detect_window_start=detect_begin,
            whisper_model=whisper_model,
        )
        prompt = ZH_PROMPT if lang in ("zh", "yue") else ""
        segments = _segments_of({"segments": raw_segs}, prompt)

        # If NetEase already finds a high-confidence published LRC match from pass 1,
        # return it directly without spending extra time refilling unheard spans.
        heard_lrc = _segments_to_lrc(segments)
        if lyrics_lookup:
            upgraded = _try_netease_upgrade(heard_lrc, target_seconds)
            if upgraded is not None:
                return upgraded

        if notes:
            length = len(load_audio_16k_mono(wav_path)) / 16000.0 - 0.05
            spans = clamp_spans(unheard_spans(segments, notes), length)
            if spans:
                logger.info("Refilling %d unheard vocal spans in source_audio ASR ...", len(spans))
                _, again_raw = transcribe_audio_hf(
                    wav_path=wav_path,
                    language_hint=lang,
                    checkpoints_dir=checkpoints_dir,
                    word_timestamps=True,
                    clip_spans=spans,
                    whisper_model=whisper_model,
                )
                segments = merge_heard(segments, _segments_of({"segments": again_raw}, prompt), spans)

    heard_lrc = _segments_to_lrc(segments)
    if not heard_lrc.strip():
        return ""

    if lyrics_lookup:
        upgraded = _try_netease_upgrade(heard_lrc, target_seconds)
        if upgraded is not None:
            return upgraded

    return heard_lrc

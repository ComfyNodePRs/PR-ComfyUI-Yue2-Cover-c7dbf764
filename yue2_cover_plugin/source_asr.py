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

from .downloader import get_whisper_cache_dir
from .lyrics_lookup import NOISE_WORDS, _fmt_stamp, upgrade_target_lyrics_to_lrc
from .lyrics_planner import HAN, UNIT, TargetScoreTimeline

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
    return out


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
        if not txt or any(nw in txt for nw in NOISE_WORDS):
            continue
        cjk = len(HAN.findall(txt)) >= 0.5 * max(1, len(UNIT.findall(txt)))
        parts = [p.strip() for p in re.split(r"[，。,.!?！？]+" if cjk else r"[,.!?！？]+", txt) if UNIT.search(p)]
        if not parts:
            continue
        t0, t1 = float(seg["start"]), float(seg["end"])
        for idx, part in enumerate(parts):
            t = t0 + (t1 - t0) * (idx / max(1, len(parts)))
            lrc_lines.append(f"{_fmt_stamp(t)}{part}")
    return "\n".join(lrc_lines) + ("\n" if lrc_lines else "")


def transcribe_source_audio_to_lrc(
    source_audio: dict,
    target_abc: str,
    checkpoints_dir: str | Path | None = None,
    lyrics_lookup: bool = True,
) -> str:
    """Transcribe `source_audio` with Whisper + unheard-span refill, optionally upgrading via NetEase LRC."""
    import whisper
    import comfy.model_management

    timeline = TargetScoreTimeline(target_abc)
    notes = [
        (timeline.seconds(n[0]), timeline.seconds(n[0] + n[2]))
        for n in timeline.vocal.notes
    ]
    target_seconds = (
        timeline.seconds(timeline.bars[-1][0] + timeline.bars[-1][1])
        if timeline.bars
        else 30.0
    )

    waveform = source_audio["waveform"]
    sr = int(source_audio["sample_rate"])
    wav = waveform[0] if waveform.ndim == 3 else waveform
    wav_np = np.ascontiguousarray(wav.detach().float().cpu().numpy().T, dtype=np.float32)

    dev = comfy.model_management.get_torch_device()
    is_cuda = dev.type == "cuda"
    whisper_env = Path(get_whisper_cache_dir(checkpoints_dir))
    if is_cuda:
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        free_gib = torch.cuda.mem_get_info(dev)[0] / (1024 ** 3)
        model_name = "turbo" if (free_gib >= 4.0 or (whisper_env / "large-v3-turbo.pt").exists()) else "base"
    else:
        model_name = "base"

    with tempfile.TemporaryDirectory(prefix="yue2_src_asr_") as tmp:
        wav_path = Path(tmp) / "source.flac"
        sf.write(str(wav_path), wav_np, sr, format="FLAC")

        logger.info("Transcribing source_audio lyrics with Whisper (%s on %s) ...", model_name, dev)
        w_model = whisper.load_model(model_name, device=str(dev), download_root=str(whisper_env))
        try:
            audio_16k = whisper.load_audio(str(wav_path))
            starts = [a for a, _ in notes]
            begin = max(starts, key=lambda s: sum(1 for a in starts if s <= a < s + 30.0)) if starts else 0.0
            clip = whisper.pad_or_trim(audio_16k[int(begin * 16000) : int((begin + 30.0) * 16000)])
            _, probs = w_model.detect_language(whisper.log_mel_spectrogram(clip, w_model.dims.n_mels).to(w_model.device))
            language = max(probs, key=probs.get)

            prompt = "以下是一首中文歌曲的歌词。" if language == "zh" else None
            options = dict(
                word_timestamps=True,
                condition_on_previous_text=False,
                temperature=0,
                language=language,
                initial_prompt=prompt,
                carry_initial_prompt=False,
                fp16=is_cuda,
                verbose=None,
            )
            res = w_model.transcribe(str(wav_path), **options)
            segments = _segments_of(res, prompt or "")

            # Refill any unheard vocal stretches from the ABC score
            if notes:
                length = len(audio_16k) / 16000.0 - 0.05
                spans = clamp_spans(unheard_spans(segments, notes), length)
                if spans:
                    logger.info("Refilling %d unheard vocal spans in source_audio ASR ...", len(spans))
                    again_res = w_model.transcribe(
                        str(wav_path),
                        clip_timestamps=[t for sp in spans for t in sp],
                        **options,
                    )
                    segments = merge_heard(segments, _segments_of(again_res, prompt or ""), spans)
        finally:
            del w_model
            if is_cuda:
                torch.cuda.empty_cache()

    heard_lrc = _segments_to_lrc(segments)
    if not heard_lrc.strip():
        return ""

    if lyrics_lookup:
        # Strip stamps so upgrade_target_lyrics_to_lrc can look up published LRC on NetEase
        plain_heard = "\n".join(re.sub(r"^\[\d+:\d+(?:\.\d+)?\]", "", ln) for ln in heard_lrc.splitlines())
        upgraded = upgrade_target_lyrics_to_lrc(plain_heard, target_seconds=target_seconds)
        if upgraded != plain_heard:
            return upgraded

    return heard_lrc

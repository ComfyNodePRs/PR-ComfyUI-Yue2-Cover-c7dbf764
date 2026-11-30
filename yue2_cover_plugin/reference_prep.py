"""Automatic singer reference (timbre AUDIO) transcription, tempo scaling, and sample-exact alignment.

Implements Ornn8/yue2-cover's `tools/add_reference.py` + `plan.py` + `job.reference_audio`
in-process inside ComfyUI, with persistent SHA-256 disk caching in
`<ComfyUI>/models/checkpoints/yue2_cover/cache/` so repeated covers with the same
singer timbre audio skip SheetSage2 & Whisper re-transcription completely.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import torch

from .abc_tools import AbcError, beat_tempo, one_section, parse_abc, strip_chords
from .compose_score import compose
from .downloader import ensure_model, get_checkpoints_dir, get_whisper_cache_dir
from .lyrics_planner import HAN, UNIT

logger = logging.getLogger("ComfyUI-Yue2-Cover")

MAX_STRETCH = 1.18
PREP_VERSION = 4
READINGS = (("half-time", 2), ("double-time", 0.5))
NOISE_WORDS = (
    "作词", "作曲", "编曲", "混音", "母带", "字幕", "独播", "剧场",
    "词曲", "订阅", "点赞", "转发", "打赏", "Amara",
)

_CACHED_SHEETSAGE = {"path": None, "encoder": None}


def _audio_dict_to_np(timbre: dict) -> tuple[np.ndarray, int]:
    """Convert ComfyUI AUDIO `{'waveform': [B, C, N], 'sample_rate': sr}` to float32 `[N, C]`."""
    waveform = timbre["waveform"]
    sr = int(timbre["sample_rate"])
    if waveform.ndim == 3:
        wav = waveform[0]
    elif waveform.ndim == 2:
        wav = waveform
    else:
        raise ValueError(f"Unexpected AUDIO waveform shape: {waveform.shape}")
    wav_np = wav.detach().float().cpu().numpy().T  # [N, C]
    if wav_np.shape[1] > 2:
        wav_np = wav_np[:, :2]
    return np.ascontiguousarray(wav_np, dtype=np.float32), sr


def _crop_best_vocal_window(wav_np: np.ndarray, sr: int, max_seconds: float = 30.0) -> np.ndarray:
    """If the user passes a full song as `timbre`, pick the most active ~28s vocal window."""
    # Trim extreme leading/trailing digital silence (<-65 dB) first
    mono = wav_np.mean(axis=1)
    win = max(1, int(sr * 0.05))
    if len(mono) > win * 4:
        rms = np.array([
            np.sqrt(np.mean(mono[i * win : (i + 1) * win] ** 2) + 1e-12)
            for i in range(len(mono) // win)
        ])
        active = np.where(20.0 * np.log10(np.maximum(rms, 1e-6)) > -62.0)[0]
        if len(active) >= 4:
            start_s = max(0, (int(active[0]) - 2) * win)
            end_s = min(len(wav_np), (int(active[-1]) + 3) * win)
            if end_s - start_s >= sr * 2:
                wav_np = wav_np[start_s:end_s]
                mono = wav_np.mean(axis=1)

    total_sec = len(wav_np) / sr
    if total_sec <= max_seconds:
        # Avoid exact (30n, 30n+1)s MERT tail zone
        if 30.0 < total_sec < 31.0:
            wav_np = wav_np[: int(29.8 * sr)]
        return wav_np

    # If the user already supplied a short timbre clip (<=45s), take from the clean start
    # instead of chopping mid-phrase in the middle of the clip.
    if total_sec <= 45.0:
        return wav_np[: int(min(max_seconds, 29.5) * sr)]

    # For a full song (>45s), choose the ~28.0s window with strongest energy
    target_len = int(min(max_seconds, 28.0) * sr)
    hop = max(1, sr // 2)
    best_score = -1.0
    best_start = 0
    for s in range(0, len(mono) - target_len + 1, hop):
        seg = mono[s : s + target_len]
        score = float(np.sqrt(np.mean(seg ** 2)))
        if score > best_score:
            best_score = score
            best_start = s
    return wav_np[best_start : best_start + target_len]


def _get_sheetsage_encoder(audio_encoder=None, checkpoints_dir: str | Path | None = None):
    """Return a loaded SheetSage2AudioEncoder (reusing connected input or cached checkpoint)."""
    if audio_encoder is not None and hasattr(audio_encoder, "model") and hasattr(audio_encoder.model, "transcribe"):
        return audio_encoder

    sheetsage_path = ensure_model("sheetsage2", checkpoints_dir)
    if _CACHED_SHEETSAGE["path"] == str(sheetsage_path) and _CACHED_SHEETSAGE["encoder"] is not None:
        return _CACHED_SHEETSAGE["encoder"]

    import comfy.audio_encoders.audio_encoders
    import comfy.utils

    sd = comfy.utils.load_torch_file(str(sheetsage_path), safe_load=True)
    enc = comfy.audio_encoders.audio_encoders.load_audio_encoder_from_sd(sd)
    _CACHED_SHEETSAGE["path"] = str(sheetsage_path)
    _CACHED_SHEETSAGE["encoder"] = enc
    return enc


def _ensure_vocal_notes_in_ref_abc(raw_abc: str) -> tuple[str, bool]:
    """If SheetSage2 put all melody notes on `V: Ins` (e.g. humming/solo), copy `Ins` into `Vocal`."""
    parsed = parse_abc(raw_abc)
    if parsed.voices["Vocal"].notes:
        return raw_abc, False
    if not parsed.voices["Ins"].notes:
        raise AbcError("No sung or melodic notes detected in timbre audio; please provide a clip with clear vocals.")

    lines = raw_abc.splitlines()
    out = lines[:8]
    i = 8
    while i < len(lines):
        if lines[i].startswith("% "):
            out.append(lines[i])
            i += 1
            continue
        # Parse Vocal group then Ins group
        assert lines[i] == "V: Vocal"
        v_meta = []
        i += 1
        while i < len(lines) and lines[i].startswith(("M:", "K:")):
            v_meta.append(lines[i])
            i += 1
        _v_music = lines[i]
        i += 1
        assert lines[i] == "V: Ins"
        i_meta = []
        i += 1
        while i < len(lines) and lines[i].startswith(("M:", "K:")):
            i_meta.append(lines[i])
            i += 1
        i_music = lines[i]
        i += 1

        out.append("V: Vocal")
        out.extend(v_meta)
        out.append(i_music)
        out.append("V: Ins")
        out.extend(i_meta)
        n_bars = len([b for b in i_music.rstrip("|").split("|") if b.strip()])
        out.append(f"Z{n_bars if n_bars > 1 else ''}|")
    swapped = "\n".join(out) + "\n"
    parse_abc(swapped)
    return swapped, True


def _transcribe_ref_lyrics_whisper(
    wav_path: Path,
    checkpoints_dir: str | Path | None = None,
    language_hint: str = "",
) -> tuple[list[str], list[tuple[float, float, list[str]]]]:
    """Auto-transcribe the reference clip's sung words using openai-whisper cached in checkpoints.

    Returns `(flat_lines, timed_segments)` where each segment is `(start, end, lines)`.
    """
    try:
        import whisper
    except ImportError:
        logger.warning("openai-whisper not installed; using placeholder reference lyric line.")
        return ["la la la"], []

    import comfy.model_management
    dev = comfy.model_management.get_torch_device()
    is_cuda = dev.type == "cuda"
    if is_cuda:
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        free_gib = torch.cuda.mem_get_info(dev)[0] / (1024 ** 3)
        whisper_env = Path(get_whisper_cache_dir(checkpoints_dir))
        # large-v3-turbo uses ~2.5 GiB VRAM in FP16 and produces vastly better Chinese ref lyrics than `base`
        model_name = "turbo" if (free_gib >= 4.0 or (whisper_env / "large-v3-turbo.pt").exists()) else "base"
    else:
        whisper_env = Path(get_whisper_cache_dir(checkpoints_dir))
        model_name = "base"
    device = str(dev)
    model_override = __import__("os").environ.get("YUE2_COVER_WHISPER", "").strip()
    if model_override:
        model_name = model_override

    logger.info("Transcribing timbre reference lyrics with Whisper (%s on %s) ...", model_name, device)
    w_model = whisper.load_model(model_name, device=device, download_root=str(whisper_env))
    try:
        audio_16k = whisper.load_audio(str(wav_path))
        lang = language_hint if language_hint in ("zh", "en", "ja", "ko") else None
        if lang is None:
            mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio_16k), w_model.dims.n_mels).to(w_model.device)
            _, probs = w_model.detect_language(mel)
            lang = max(probs, key=probs.get)
        prompt = "以下是一首中文歌曲的歌词。" if lang == "zh" else None
        res = w_model.transcribe(
            str(wav_path),
            condition_on_previous_text=False,
            temperature=0,
            language=lang,
            initial_prompt=prompt,
            carry_initial_prompt=False,
            fp16=is_cuda,
            verbose=None,
        )
    finally:
        del w_model
        if is_cuda:
            torch.cuda.empty_cache()

    timed_segments: list[tuple[float, float, list[str]]] = []
    lines: list[str] = []
    for seg in res.get("segments", []):
        txt = seg.get("text", "").strip()
        if not txt or any(nw in txt for nw in NOISE_WORDS):
            continue
        if prompt and sum(c in prompt for c in txt) >= 0.8 * max(1, len(txt)):
            continue
        seg_lines: list[str] = []
        for part in re.split(r"[，。,.!?！？]+", txt):
            part = part.strip()
            if UNIT.search(part):
                seg_lines.append(part)
        if seg_lines:
            timed_segments.append((float(seg.get("start", 0.0)), float(seg.get("end", 0.0)), seg_lines))
            lines.extend(seg_lines)

    if lines and sum(len(HAN.findall(ln)) for ln in lines) >= 0.5 * sum(len(UNIT.findall(ln)) for ln in lines):
        lines = [ln for ln in lines if HAN.search(ln)]
        timed_segments = [
            (s, e, [ln for ln in sl if HAN.search(ln)])
            for s, e, sl in timed_segments
            if any(HAN.search(ln) for ln in sl)
        ]

    return (lines if lines else ["la la la"]), timed_segments


def analyze_timbre_reference(
    timbre: dict,
    timbre_lyrics: str = "",
    audio_encoder=None,
    checkpoints_dir: str | Path | None = None,
    max_prompt_seconds: float = 30.0,
    language_hint: str = "",
    lyrics_lookup: bool = True,
) -> dict:
    """Analyze singer `timbre` AUDIO into `{wav_48k, score_abc, true_bpm, first_note_seconds, first_note_quarter, seconds, lyrics}`."""
    import comfy.audio
    import comfy.model_management
    from comfy.audio_encoders.sheetsage2_abc import events_to_abc

    wav_np, sr = _audio_dict_to_np(timbre)
    if len(wav_np) < sr:
        raise ValueError("Timbre reference audio must be at least 1 second long.")
    was_truncated = (len(wav_np) / sr) > max_prompt_seconds
    wav_cropped = _crop_best_vocal_window(wav_np, sr, max_seconds=max_prompt_seconds)

    # Resample to canonical 48 kHz stereo for deterministic hashing & alignment
    wav_tensor = torch.from_numpy(wav_cropped.T)[None]  # [1, C, N]
    if wav_tensor.shape[1] == 1:
        wav_tensor = wav_tensor.repeat(1, 2, 1)
    if sr != 48000:
        wav_48k_t = comfy.audio.resample(wav_tensor, sr, 48000)
    else:
        wav_48k_t = wav_tensor
    wav_48k = np.ascontiguousarray(wav_48k_t[0].cpu().numpy().T, dtype=np.float32)  # [N_48k, 2]
    duration_sec = len(wav_48k) / 48000.0

    audio_hash = hashlib.sha256(wav_48k.tobytes()).hexdigest()[:24]
    cache_dir = get_checkpoints_dir(checkpoints_dir) / "yue2_cover" / "cache" / audio_hash
    meta_file = cache_dir / "ref_meta.json"
    score_file = cache_dir / "ref_score.abc"
    wav_file = cache_dir / "ref_48k.flac"

    user_ref_lines = [
        ln.strip()
        for ln in (timbre_lyrics or "").splitlines()
        if ln.strip() and not ln.strip().startswith("[")
    ]

    if meta_file.exists() and score_file.exists() and wav_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("prep_version") == PREP_VERSION and (
            user_ref_lines or meta.get("lyrics_lookup") == bool(lyrics_lookup)
        ):
            if "drums" not in meta:
                from .audio_features import measure_audio_features
                w_cached, sr_cached = sf.read(str(wav_file), dtype="float32", always_2d=True)
                meta["drums"] = measure_audio_features(w_cached, sr_cached)["drums"]
                meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            score_text = score_file.read_text(encoding="utf-8")
            lyrics = user_ref_lines if user_ref_lines else meta.get("lyrics") or ["la la la"]
            return {
                **meta,
                "score_abc": score_text,
                "wav_path": wav_file,
                "lyrics": lyrics,
                "audio_hash": audio_hash,
            }

    cache_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_file), wav_48k, 48000, format="FLAC")

    # 1. Transcribe reference lyrics FIRST so if the clip was hard-cropped mid-word,
    # we can snap the end cleanly back to the last complete sung phrase boundary!
    if user_ref_lines:
        auto_lyrics = user_ref_lines
    else:
        auto_lyrics, timed_segs = _transcribe_ref_lyrics_whisper(
            wav_file, checkpoints_dir=checkpoints_dir, language_hint=language_hint
        )
        if was_truncated and len(timed_segs) >= 2:
            last_end = timed_segs[-1][1]
            # If the last Whisper segment was cut off right at the crop boundary, drop it and end at the previous phrase
            if last_end >= duration_sec - 0.6:
                prev_end = timed_segs[-2][1]
                if prev_end >= 12.0:
                    clean_sec = min(duration_sec, prev_end + 0.15)
                    clean_samples = int(round(clean_sec * 48000))
                    wav_48k = np.ascontiguousarray(wav_48k[:clean_samples].copy(), dtype=np.float32)
                    fade = min(len(wav_48k), int(0.05 * 48000))
                    if fade > 1:
                        wav_48k[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
                    duration_sec = len(wav_48k) / 48000.0
                    wav_48k_t = torch.from_numpy(wav_48k.T)[None]
                    sf.write(str(wav_file), wav_48k, 48000, format="FLAC")
                    kept_lines = [ln for _, _, sl in timed_segs[:-1] for ln in sl]
                    if kept_lines:
                        auto_lyrics = kept_lines
                    logger.info(
                        "Snapped truncated timbre clip to clean phrase boundary %.2fs (dropped cut-off tail).",
                        duration_sec,
                    )
        if lyrics_lookup and auto_lyrics:
            from .lyrics_lookup import correct_ref_lyrics_with_lookup
            auto_lyrics = correct_ref_lyrics_with_lookup(auto_lyrics)

    # 2. Transcribe final clean reference audio with ComfyUI's native SheetSage2
    sheetsage = _get_sheetsage_encoder(audio_encoder=audio_encoder, checkpoints_dir=checkpoints_dir)
    mono_24k = comfy.audio.resample(wav_48k_t.float().mean(dim=1), 48000, 24000)  # [1, N_24k]
    comfy.model_management.load_model_gpu(sheetsage.patcher)
    events = sheetsage.model.transcribe(mono_24k.to(sheetsage.load_device))
    if audio_encoder is None and str(sheetsage.load_device) == "cpu":
        _CACHED_SHEETSAGE["encoder"] = None
        _CACHED_SHEETSAGE["path"] = None
        del sheetsage
        __import__("gc").collect()
    raw_abc = events_to_abc(events, mono_24k.shape[-1] / 24000.0, melody_only=False)
    raw_abc, used_ins = _ensure_vocal_notes_in_ref_abc(raw_abc)
    ref_abc = one_section(raw_abc)
    parsed = parse_abc(ref_abc)

    beats = [
        float(ev["time"])
        for ev in events
        if "eighth_position" in ev["values"].get("rhythm", {})
    ]
    true_bpm = round(beat_tempo(beats), 3) if len(beats) >= 2 else float(parsed.bpm)

    target_track = 1 if used_ins else 0
    vocal_onsets = sorted(
        float(ev["time"])
        for ev in events
        for nt in ev["values"].get("melody", ())
        if nt["track"] == target_track
    )
    first_note_sec = vocal_onsets[0] if vocal_onsets else 0.0
    first_note_q = str(Fraction(parsed.voices["Vocal"].notes[0][0]))

    vocal_pitches = [nt[1] for nt in parsed.voices["Vocal"].notes]
    vocal_midi_median = float(np.median(vocal_pitches)) if vocal_pitches else 72.0
    from .audio_features import measure_audio_features
    mix_feats = measure_audio_features(wav_48k, 48000)

    meta = {
        "prep_version": PREP_VERSION,
        "lyrics_lookup": bool(lyrics_lookup),
        "score_bpm": parsed.bpm,
        "true_bpm": true_bpm,
        "first_note_seconds": round(first_note_sec, 4),
        "first_note_quarter": first_note_q,
        "seconds": round(duration_sec, 3),
        "score_quarters": str(Fraction(parsed.voices["Vocal"].time)),
        "vocal_midi_median": round(vocal_midi_median, 1),
        "drums": mix_feats["drums"],
        "lyrics": auto_lyrics,
    }
    score_file.write_text(ref_abc, encoding="utf-8")
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        **meta,
        "score_abc": ref_abc,
        "wav_path": wav_file,
        "lyrics": auto_lyrics,
        "audio_hash": audio_hash,
    }


def scale_score(text: str, factor: float) -> str:
    """Rescale a reference clip's score to half-time (`factor=2`) or double-time (`factor=0.5`)."""
    lines = text.splitlines()
    unit = Fraction(1, int(lines[3].split("/")[1])) * Fraction(factor)
    if unit.numerator != 1 or unit.denominator > 1024 or (unit.denominator & (unit.denominator - 1)) != 0:
        raise AbcError(f"Cannot rescale unit to {unit}")
    lines[3] = f"L:1/{unit.denominator}"
    lines[4] = f"Q:1/4={max(1, round(int(lines[4].split('=')[1]) * factor))}"
    for i, line in enumerate(lines):
        if line.startswith("M:"):
            n, d = (int(x) for x in line[2:].split("/"))
            if factor == 2 and d > 1:
                lines[i] = f"M:{n}/{d // 2}"
            elif factor == 0.5 and d * 2 <= 1024:
                lines[i] = f"M:{n}/{d * 2}"
            else:
                meter = Fraction(n, d) * Fraction(factor)
                lines[i] = f"M:{meter.numerator}/{meter.denominator}"
    out = "\n".join(lines) + "\n"
    parse_abc(out)
    return out


def align_and_stretch_reference_audio(
    wav_path: Path,
    rate: float,
    lead_seconds: float,
    target_samples_48k: int,
) -> np.ndarray:
    """Pitch-preserving time stretch + sample-exact first-note shift + pad/trim to 48 kHz stereo."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        with tempfile.TemporaryDirectory(prefix="yue2_align_") as tmp:
            out_flac = Path(tmp) / "aligned.flac"
            chain = [f"atempo={rate:.6f}"]
            if lead_seconds >= 0:
                chain.append(f"adelay=delays={round(lead_seconds * 48000)}S:all=1")
            else:
                chain.append(f"atrim=start_sample={round(-lead_seconds * 48000)},asetpts=PTS-STARTPTS")
            chain += [f"apad=whole_len={target_samples_48k}", f"atrim=end_sample={target_samples_48k}"]
            subprocess.run(
                [ffmpeg_bin, "-v", "error", "-nostdin", "-y", "-i", str(wav_path),
                 "-af", ",".join(chain), "-ar", "48000", "-ac", "2", "-c:a", "flac", str(out_flac)],
                check=True,
                timeout=120,
            )
            aligned, sr = sf.read(str(out_flac), dtype="float32", always_2d=True)
            assert sr == 48000 and len(aligned) == target_samples_48k
            return aligned

    # Fallback via librosa if ffmpeg binary is missing
    import librosa

    raw, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    chans = [librosa.effects.time_stretch(raw[:, c], rate=rate) for c in range(raw.shape[1])]
    stretched = np.stack(chans, axis=1)
    shift = round(lead_seconds * 48000)
    if shift >= 0:
        stretched = np.pad(stretched, ((shift, 0), (0, 0)))
    else:
        stretched = stretched[min(len(stretched), -shift):]
    if len(stretched) < target_samples_48k:
        stretched = np.pad(stretched, ((0, target_samples_48k - len(stretched)), (0, 0)))
    return stretched[:target_samples_48k].astype(np.float32)


def build_reference_composite_plan(
    ref_info: dict,
    target_abc: str,
    melody_only: bool = False,
) -> dict:
    """Choose best tempo view (direct / half-time / double-time / clamped), compose ABC, and align audio."""
    target_score = parse_abc(target_abc)
    target_bpm = target_score.bpm
    base_ref_abc = strip_chords(ref_info["score_abc"]) if melody_only else ref_info["score_abc"]

    candidates = [("direct", 1.0, ref_info["true_bpm"], base_ref_abc, Fraction(ref_info["first_note_quarter"]))]
    for name, factor in READINGS:
        try:
            scaled = scale_score(base_ref_abc, factor)
            candidates.append((
                name,
                factor,
                ref_info["true_bpm"] * factor,
                scaled,
                Fraction(ref_info["first_note_quarter"]) * Fraction(factor),
            ))
        except Exception:
            continue

    # Prefer direct if within MAX_STRETCH; else best reading within MAX_STRETCH; else minimal log-stretch clamped
    direct_dist = abs(math.log(target_bpm / candidates[0][2]))
    if direct_dist <= math.log(MAX_STRETCH):
        chosen = candidates[0]
        clamped = False
    else:
        fitting = [c for c in candidates[1:] if abs(math.log(target_bpm / c[2])) <= math.log(MAX_STRETCH)]
        if fitting:
            chosen = min(fitting, key=lambda c: abs(math.log(target_bpm / c[2])))
            clamped = False
        else:
            chosen = min(candidates, key=lambda c: abs(math.log(target_bpm / c[2])))
            clamped = True

    reading_name, _factor, counted_bpm, ref_abc_chosen, first_note_q = chosen
    raw_rate = target_bpm / counted_bpm
    rate = min(max(raw_rate, 1.0 / MAX_STRETCH), MAX_STRETCH) if clamped else raw_rate

    composite_abc, _, _, invariant, timing = compose(
        ref_abc_chosen, target_abc, reference_audio_seconds=ref_info["seconds"]
    )
    if not invariant["pass"]:
        raise ValueError("Composite ABC score failed target melody invariance check.")

    lead_seconds = float(first_note_q) * 60.0 / target_bpm - ref_info["first_note_seconds"] / rate
    aligned_audio_48k = align_and_stretch_reference_audio(
        ref_info["wav_path"],
        rate=rate,
        lead_seconds=lead_seconds,
        target_samples_48k=timing["reference_samples_48khz"],
    )

    return {
        "composite_abc": composite_abc,
        "aligned_audio_48k": aligned_audio_48k,
        "rate": rate,
        "tempo_reading": reading_name + ("+clamped" if clamped else ""),
        "lead_seconds": lead_seconds,
        "reference_samples_48k": timing["reference_samples_48khz"],
        "reference_frames": timing["reference_codec_frames"],
        "reference_seconds": timing["reference_samples_48khz"] / 48000.0,
        "boundary_quarters": Fraction(timing["reference_boundary_quarters"]),
        "target_seconds": timing["target_seconds"],
        "composite_seconds": timing["composite_seconds"],
    }

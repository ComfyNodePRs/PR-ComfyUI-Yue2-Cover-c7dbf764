"""ComfyUI custom nodes for voice-preserving YuE2 song covers (Ornn8/yue2-cover).

Two decoupled nodes designed to combine with ComfyUI's official YuE2 nodes:
1. `YuE2AudioToLyrics`: Audio -> LRC/text lyrics via HuggingFace Whisper (`ComfyUI/models/whisper/`)
   with optional NetEase Cloud Music online lyrics lookup & typo correction.
2. `YuE2VoiceCover`: `(model, clip, vae, abc, style, lyrics, [timbre], [timbre_lyrics])` -> `audio`.
   Does zero lyrics ASR internally.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

from .abc_tools import parse_abc, sanitize_target_abc, transpose_abc
from .downloader import ensure_model, get_checkpoints_dir
from .generator import (
    cut_prefix_and_trim_seam,
    generate_style_only_conditioning,
    generate_voice_cover_conditioning,
    synthesize_audio_from_conditioning,
)
from .lyrics_planner import (
    build_composite_lyrics_and_ties,
    build_target_only_lyrics_and_ties,
    format_style,
)
from .realaudio_encoder import encode_audio_to_semantic_tokens, validate_codes
from .reference_prep import (
    analyze_timbre_reference,
    build_reference_composite_plan,
)
from .source_asr import transcribe_source_audio_to_lrc
from .whisper_backend import DEFAULT_WHISPER_DIRNAME, list_whisper_model_options

logger = logging.getLogger("ComfyUI-Yue2-Cover")


class YuE2AudioToLyrics:
    """Dedicated Lyrics Recognition & Lookup Node: `audio -> lyrics` (Whisper + optional NetEase LRC lookup)."""

    SEARCH_ALIASES = ["yue2 lyrics", "audio to lyrics", "whisper lyrics", "听歌识词", "歌词识别"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": (
                    "AUDIO",
                    {
                        "tooltip": "Input song or singer reference clip to transcribe into timed LRC / plain lyrics.",
                    },
                ),
            },
            "optional": {
                "whisper_model": (
                    list_whisper_model_options(),
                    {
                        "default": DEFAULT_WHISPER_DIRNAME,
                        "tooltip": "HuggingFace Whisper model under `ComfyUI/models/whisper/` (defaults to `whisper-small`; local folders appear first).",
                    },
                ),
                "asr_language": (
                    ["auto", "zh", "en", "ja", "ko", "yue"],
                    {
                        "default": "auto",
                        "tooltip": "Language for Whisper lyrics ASR (`auto` uses probability-weighted multi-window audio detection; pick explicitly if needed).",
                    },
                ),
                "lyrics_lookup": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Online lyrics lookup (NetEase Cloud Music LRC): upgrades recognized lyrics to official timed LRC and corrects Whisper typos (falls back silently if offline or for original songs).",
                    },
                ),
                "abc": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Optional ABC score from `SheetSage2 Audio to ABC`. When connected, enables vocal-note unheard-span refilling if online lookup does not match.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("lyrics",)
    FUNCTION = "recognize_lyrics"
    CATEGORY = "audio/yue2"
    DESCRIPTION = (
        "Recognize song or reference-clip lyrics from audio using HuggingFace Whisper "
        "(`ComfyUI/models/whisper/`, default `whisper-small`) with built-in vocal-focus HPSS "
        "preprocessing and optional NetEase Cloud Music LRC lookup."
    )

    def recognize_lyrics(
        self,
        audio: dict,
        whisper_model: str = DEFAULT_WHISPER_DIRNAME,
        asr_language: str = "auto",
        lyrics_lookup: bool = True,
        abc: str = "",
    ):
        checkpoints_dir = get_checkpoints_dir()
        resolved_lang = "" if asr_language == "auto" else asr_language

        clean_abc = ""
        if (abc or "").strip():
            try:
                clean_abc = sanitize_target_abc(abc)
            except Exception as exc:
                logger.warning("Ignoring invalid optional ABC in YuE2AudioToLyrics (%s).", exc)

        lyrics_out = transcribe_source_audio_to_lrc(
            source_audio=audio,
            target_abc=clean_abc,
            checkpoints_dir=checkpoints_dir,
            lyrics_lookup=lyrics_lookup,
            language_hint=resolved_lang,
            whisper_model=whisper_model,
        )
        return (lyrics_out.strip(),)


class YuE2VoiceCover:
    """Keep-Timbre YuE2 Song Cover Node: `(model, clip, vae, abc, style, lyrics, [timbre]) -> audio`."""

    SEARCH_ALIASES = ["yue2 cover", "voice cover", "timbre cover", "音色翻唱", "翻唱"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (
                    "MODEL",
                    {
                        "tooltip": "Connect MODEL from official Load Checkpoint (YuE2).",
                    },
                ),
                "clip": (
                    "CLIP",
                    {
                        "tooltip": "Connect CLIP from official Load Checkpoint (YuE2).",
                    },
                ),
                "vae": (
                    "VAE",
                    {
                        "tooltip": "Connect VAE from official Load Checkpoint (YuE2).",
                    },
                ),
                "abc": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Required ABC notation score. Connect `abc` from official `SheetSage2 Audio to ABC` or `YuE2 Generate ABC`.",
                    },
                ),
                "style": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": True,
                        "default": "Mandarin female vocal, emotional C-pop ballad, acoustic guitar, warm piano, natural studio recording",
                        "tooltip": "Musical style, genre, language, tempo, and arrangement description.",
                    },
                ),
                "lyrics": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": True,
                        "default": "",
                        "tooltip": "Required target song lyrics ([Verse]/[Chorus] blocks, LRC [mm:ss.xx] timestamps, or plain lines). Connect `YuE2 Audio to Lyrics` or paste manually.",
                    },
                ),
            },
            "optional": {
                "seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                        "tooltip": "Generation seed (automatically retries with derived seeds if an early stop occurs).",
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 32,
                        "min": 4,
                        "max": 128,
                        "tooltip": "NAR flow-matching steps (32 with dpm_2 = 64 ODE evaluations, matching Ornn8/yue2-cover).",
                    },
                ),
                "max_retries": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 6,
                        "tooltip": "Maximum fresh-seed attempts if YuE2 stops right after the forced voice prefix.",
                    },
                ),
                "timbre_lyrics": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Lyrics sung in the `timbre` reference clip (required when `timbre` is connected; paste manually or connect `YuE2 Audio to Lyrics`).",
                    },
                ),
                "trim_seam": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Trim leading dead air after cutting off the reference voice prefix.",
                    },
                ),
                "auto_key_match": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically transpose the target ABC score when the singer's vocal register differs by >=5 semitones (prevents male/female voice flipping on cross-gender covers).",
                    },
                ),
                "timbre": (
                    "AUDIO",
                    {
                        "tooltip": "Optional singer voice reference audio (15-35s). Leave unconnected to generate purely from `style` without voice cloning.",
                    },
                ),
                "audio_encoder": (
                    "AUDIO_ENCODER",
                    {
                        "tooltip": "Optional: connect SheetSage2 AUDIO_ENCODER from official Load Audio Encoder.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate_cover"
    CATEGORY = "audio/yue2"
    DESCRIPTION = (
        "Zero-shot voice-preserving song cover based on Ornn8/yue2-cover. "
        "Connect `model`, `clip`, `vae` from Load Checkpoint (YuE2), `abc` from `SheetSage2 Audio to ABC` "
        "or `YuE2 Generate ABC`, provide `style`, required `lyrics`, and optional single `timbre` (+ `timbre_lyrics`). "
        "Use `YuE2 Audio to Lyrics` upstream for automatic Whisper lyrics recognition & online lookup."
    )

    def generate_cover(
        self,
        model,
        clip,
        vae,
        abc: str,
        style: str,
        lyrics: str,
        seed: int = 42,
        steps: int = 32,
        max_retries: int = 3,
        timbre_lyrics: str = "",
        trim_seam: bool = True,
        auto_key_match: bool = True,
        timbre: dict | None = None,
        audio_encoder=None,
    ):
        import comfy.model_management

        checkpoints_dir = get_checkpoints_dir()

        # 1. Validate required ABC score and required lyrics
        clean_target_abc = sanitize_target_abc(abc)
        working_lyrics = (lyrics or "").strip()
        if not working_lyrics:
            raise ValueError(
                "Empty `lyrics` input. Provide target song lyrics or connect `YuE2 Audio to Lyrics` to `lyrics`."
            )

        target_score = parse_abc(clean_target_abc)
        has_chords = len(target_score.voices["Vocal"].chords) > 0
        cot_mode = "full" if has_chords else "melody"
        target_seconds = float(target_score.voices["Vocal"].time) * 60.0 / target_score.bpm

        # === ZERO-TIMBRE PURE-STYLE MODE ===
        if timbre is None:
            final_abc, target_lyrics, detected_lang = build_target_only_lyrics_and_ties(
                target_abc=clean_target_abc,
                user_lyrics=working_lyrics,
            )
            final_style = format_style(style, detected_lang, bpm=target_score.bpm)

            conditioning, total_seconds, receipt = generate_style_only_conditioning(
                clip=clip,
                style=final_style,
                target_lyrics=target_lyrics,
                target_abc=final_abc,
                cot_mode=cot_mode,
                target_seconds=target_seconds,
                seed=seed,
            )
            full_audio = synthesize_audio_from_conditioning(
                model=model,
                vae=vae,
                conditioning=conditioning,
                total_seconds=total_seconds,
                seed=receipt["chosen_seed"],
                steps=steps,
                cfg=1.0,
                sampler_name="dpm_2",
                scheduler="sgm_uniform",
                checkpoints_dir=checkpoints_dir,
                apply_v9_nar_lora=False,
            )
            out_dur = full_audio["waveform"].shape[-1] / full_audio["sample_rate"]
            logger.info(
                "YuE2VoiceCover (pure-style mode, no timbre) finished: seed=%d, cover=%.2fs",
                receipt["chosen_seed"],
                out_dur,
            )
            return (full_audio,)

        # === SINGLE-TIMBRE VOICE-PRESERVING COVER MODE ===
        # 2. Analyze single timbre clip (cached by SHA-256; never runs Whisper inside main node)
        ref_info = analyze_timbre_reference(
            timbre=timbre,
            timbre_lyrics=timbre_lyrics,
            audio_encoder=audio_encoder,
            checkpoints_dir=checkpoints_dir,
        )

        # 2b. Optional automatic vocal-range key matching (prevents male/female voice flipping on cross-gender covers)
        key_shift = 0
        if auto_key_match and target_score.voices["Vocal"].notes:
            ref_med = float(ref_info.get("vocal_midi_median", 0.0))
            tgt_pitches = np.array([nt[1] for nt in target_score.voices["Vocal"].notes], dtype=np.float32)
            tgt_med = float(np.median(tgt_pitches))
            if ref_med > 0:
                raw_shift = int(round(ref_med - tgt_med))
                if abs(raw_shift) >= 5:
                    tgt_p10 = float(np.percentile(tgt_pitches, 10))
                    tgt_p90 = float(np.percentile(tgt_pitches, 90))
                    if raw_shift > 0:
                        key_shift = min(raw_shift, 7, max(0, int(round(80.0 - tgt_p90))))
                    else:
                        key_shift = max(raw_shift, -7, min(0, int(round(54.0 - tgt_p10))))
                    if key_shift != 0:
                        clean_target_abc = transpose_abc(clean_target_abc, key_shift)
                        target_score = parse_abc(clean_target_abc)
                        logger.info(
                            "Auto key-matched target score by %+d semitones (ref_med=%.1f, tgt_med=%.1f).",
                            key_shift,
                            ref_med,
                            tgt_med,
                        )

        # 3. Unify tempo, compose [reference_bars][target_bars] ABC aligned to 25 Hz codec frame, and stretch/align audio
        comp_plan = build_reference_composite_plan(
            ref_info=ref_info,
            target_abc=clean_target_abc,
            melody_only=(not has_chords),
        )

        # 4. Section-aligned composite lyrics & Chinese held-note ties
        final_composite_abc, composite_lyrics, detected_lang = build_composite_lyrics_and_ties(
            composite_abc=comp_plan["composite_abc"],
            target_abc=clean_target_abc,
            boundary_quarters=comp_plan["boundary_quarters"],
            ref_lyrics=ref_info["lyrics"],
            user_lyrics=working_lyrics,
        )
        final_style = format_style(style, detected_lang, bpm=target_score.bpm)

        # 5. Encode aligned reference audio into raw int32 YuE2 semantic prefix tokens (cached by aligned audio hash)
        aligned_hash = hashlib.sha256(comp_plan["aligned_audio_48k"].tobytes()).hexdigest()[:20]
        prefix_cache = (
            Path(checkpoints_dir)
            / "yue2_cover"
            / "cache"
            / ref_info["audio_hash"]
            / f"semantic_prefix_{aligned_hash}_{comp_plan['reference_frames']}.npy"
        )
        if prefix_cache.exists():
            semantic_prefix = np.load(prefix_cache, allow_pickle=False)
            validate_codes(semantic_prefix, comp_plan["reference_frames"])
        else:
            mert_path = ensure_model("mert_v2", checkpoints_dir)
            head_path = ensure_model("tokenizer_head_v9", checkpoints_dir)
            enc_device = comfy.model_management.get_torch_device()
            semantic_prefix = encode_audio_to_semantic_tokens(
                audio_48k=comp_plan["aligned_audio_48k"],
                sample_rate=48000,
                expected_frames=comp_plan["reference_frames"],
                mert_safetensors=mert_path,
                head_safetensors=head_path,
                device=enc_device,
            )
            prefix_cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(prefix_cache, semantic_prefix, allow_pickle=False)

        # 6. Forced-Prefix AR semantic generation (with automatic early-stop detection & fresh-seed retry)
        conditioning, total_seconds, receipt = generate_voice_cover_conditioning(
            clip=clip,
            style=final_style,
            composite_lyrics=composite_lyrics,
            composite_abc=final_composite_abc,
            cot_mode=cot_mode,
            semantic_prefix_codes=semantic_prefix,
            target_seconds=comp_plan["target_seconds"],
            composite_seconds=comp_plan["composite_seconds"],
            seed=seed,
            max_retries=max_retries,
        )

        # 7. NAR flow-matching synthesis (with Joint-v9 NAR LoRA) + Audio VAE decode
        full_audio = synthesize_audio_from_conditioning(
            model=model,
            vae=vae,
            conditioning=conditioning,
            total_seconds=total_seconds,
            seed=receipt["chosen_seed"],
            steps=steps,
            cfg=1.0,
            sampler_name="dpm_2",
            scheduler="sgm_uniform",
            checkpoints_dir=checkpoints_dir,
            apply_v9_nar_lora=True,
        )

        # 8. Cut off the singer voice-prompt prefix at the exact bar boundary & trim any seam dead air
        cover_audio, trimmed_sec = cut_prefix_and_trim_seam(
            audio_dict=full_audio,
            reference_seconds=comp_plan["reference_seconds"],
            enable_trim_seam=trim_seam,
        )

        out_dur = cover_audio["waveform"].shape[-1] / cover_audio["sample_rate"]
        logger.info(
            "YuE2VoiceCover finished: seed=%d, ref=%.2fs (%s, rate=%.3f), trimmed=%.2fs, cover=%.2fs, early_stops=%d",
            receipt["chosen_seed"],
            comp_plan["reference_seconds"],
            comp_plan["tempo_reading"],
            comp_plan["rate"],
            trimmed_sec,
            out_dur,
            len(receipt["early_stops"]),
        )
        return (cover_audio,)


NODE_CLASS_MAPPINGS = {
    "YuE2VoiceCover": YuE2VoiceCover,
    "YuE2AudioToLyrics": YuE2AudioToLyrics,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "YuE2VoiceCover": "YuE2 Voice Cover",
    "YuE2AudioToLyrics": "YuE2 Audio to Lyrics",
}

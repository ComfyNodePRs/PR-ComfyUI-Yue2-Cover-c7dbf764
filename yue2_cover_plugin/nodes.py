"""ComfyUI custom nodes for voice-preserving YuE2 song covers (Ornn8/yue2-cover).

Designed to combine directly with ComfyUI's official YuE2 nodes:
- `SheetSage2AudioToABC` (from a reference song) -> `abc`
- `YuE2GenerateABC` (from style + lyrics) -> `abc`
feeding `(abc, style, lyrics, timbre)` into `YuE2VoiceCover` -> synthesized `AUDIO`.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
import numpy as np
import torch

from .abc_tools import parse_abc, sanitize_target_abc, transpose_abc
from .audio_features import measure_audio_features, select_best_reference
from .downloader import MODEL_SPECS, ensure_model, get_checkpoints_dir
from .generator import (
    cut_prefix_and_trim_seam,
    generate_style_only_conditioning,
    generate_voice_cover_conditioning,
    load_yue2_bundle,
    synthesize_audio_from_conditioning,
)
from .lyrics_lookup import upgrade_target_lyrics_to_lrc
from .lyrics_planner import (
    build_composite_lyrics_and_ties,
    build_target_only_lyrics_and_ties,
    detect_language,
    format_style,
)
from .realaudio_encoder import encode_audio_to_semantic_tokens, validate_codes
from .reference_prep import (
    _audio_dict_to_np,
    _get_sheetsage_encoder,
    analyze_timbre_reference,
    build_reference_composite_plan,
)
from .source_asr import transcribe_source_audio_to_lrc

logger = logging.getLogger("ComfyUI-Yue2-Cover")


def _checkpoint_dropdown_options() -> tuple[list[str], str]:
    default_int8 = MODEL_SPECS["yue2_int8"]["filename"]
    default_bf16 = MODEL_SPECS["yue2_bf16"]["filename"]
    options: list[str] = []
    try:
        import folder_paths
        for name in folder_paths.get_filename_list("checkpoints"):
            # Hide auxiliary sub-weights in yue2_cover/ from main YuE2 checkpoint dropdown
            if not str(name).replace("\\", "/").startswith("yue2_cover/") and "sheetsage2" not in str(name).lower():
                options.append(name)
    except Exception:
        pass

    for builtin in (default_int8, default_bf16):
        if builtin not in options:
            options.append(builtin)

    preferred = default_int8 if default_int8 in options else options[0]
    return options, preferred


class YuE2VoiceCover:
    """Keep-Timbre YuE2 Song Cover Node: `(abc, style, lyrics, timbre) -> audio`."""

    SEARCH_ALIASES = ["yue2 cover", "voice cover", "timbre cover", "音色翻唱", "翻唱"]

    @classmethod
    def INPUT_TYPES(cls):
        ckpt_options, default_ckpt = _checkpoint_dropdown_options()
        return {
            "required": {
                "abc": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "ABC notation score (from `SheetSage2 Audio to ABC` or `YuE2 Generate ABC`). Can be left empty if `source_audio` is connected—the node will auto-transcribe `source_audio` with SheetSage2.",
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
                        "tooltip": "Target song lyrics ([Verse]/[Chorus] blocks, LRC [mm:ss.xx] timestamps, or plain lines). Leave empty when `source_audio` is connected to auto-transcribe with Whisper (+ optional NetEase LRC lookup).",
                    },
                ),
            },
            "optional": {
                "ckpt_name": (
                    ckpt_options,
                    {
                        "default": default_ckpt,
                        "tooltip": "YuE2 3B checkpoint in ComfyUI/models/checkpoints (auto-downloaded on first run if missing).",
                    },
                ),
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
                        "tooltip": "Optional lyrics sung in `timbre` audio. Leave empty to transcribe automatically with Whisper.",
                    },
                ),
                "trim_seam": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically trim any dead-air gap right after cutting off the voice reference prefix.",
                    },
                ),
                "auto_key_match": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically transpose target score key when singer timbre vocal range differs by >=5 semitones (e.g. female covering male song), preventing male/female voice flipping.",
                    },
                ),
                "lyrics_lookup": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Online lyrics lookup (NetEase Cloud Music LRC): automatically corrects Whisper reference typos and upgrades untimed target lyrics to timestamped LRC for exact section alignment (silently falls back if offline or for original/custom lyrics).",
                    },
                ),
                "timbre": (
                    "AUDIO",
                    {
                        "tooltip": "Optional 1st singer voice reference audio (15-35s). Leave ALL `timbre*` unconnected to generate purely from `style` without voice cloning.",
                    },
                ),
                "timbre_2": (
                    "AUDIO",
                    {
                        "tooltip": "Optional 2nd singer timbre clip. When 2+ clips are connected, the node automatically selects the clip best matching the target song's BPM and drum density.",
                    },
                ),
                "timbre_3": (
                    "AUDIO",
                    {
                        "tooltip": "Optional 3rd singer timbre clip for multi-clip smart selection.",
                    },
                ),
                "timbre_4": (
                    "AUDIO",
                    {
                        "tooltip": "Optional 4th singer timbre clip for multi-clip smart selection.",
                    },
                ),
                "source_audio": (
                    "AUDIO",
                    {
                        "tooltip": "Optional original song audio. Enables automatic Whisper ASR (with unheard-span refill) when `lyrics` is empty, and HPSS drum-density matching when 2+ timbre clips are provided.",
                    },
                ),
                "model": (
                    "MODEL",
                    {
                        "tooltip": "Optional: connect MODEL from official Load Checkpoint (YuE2) to share loaded weights.",
                    },
                ),
                "clip": (
                    "CLIP",
                    {
                        "tooltip": "Optional: connect CLIP from official Load Checkpoint (YuE2) to share loaded weights.",
                    },
                ),
                "vae": (
                    "VAE",
                    {
                        "tooltip": "Optional: connect VAE from official Load Checkpoint (YuE2) to share loaded weights.",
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
        "Connect `abc` from official `SheetSage2 Audio to ABC` or `YuE2 Generate ABC`, "
        "provide `style`, `lyrics`, and singer `timbre` (AUDIO), and synthesize the full cover song."
    )

    def generate_cover(
        self,
        abc: str,
        style: str,
        lyrics: str,
        ckpt_name: str = MODEL_SPECS["yue2_int8"]["filename"],
        seed: int = 42,
        steps: int = 32,
        max_retries: int = 3,
        timbre_lyrics: str = "",
        trim_seam: bool = True,
        auto_key_match: bool = True,
        lyrics_lookup: bool = True,
        timbre: dict | None = None,
        timbre_2: dict | None = None,
        timbre_3: dict | None = None,
        timbre_4: dict | None = None,
        source_audio: dict | None = None,
        model=None,
        clip=None,
        vae=None,
        audio_encoder=None,
    ):
        import comfy.model_management

        checkpoints_dir = get_checkpoints_dir()

        # 1. Resolve target ABC: use `abc` if provided, else auto-transcribe `source_audio` via SheetSage2
        raw_abc = (abc or "").strip()
        if not raw_abc:
            if source_audio is None:
                raise ValueError(
                    "Empty ABC score input: provide `abc` or connect `source_audio` (at least one is required)."
                )
            import comfy.audio
            from comfy.audio_encoders.sheetsage2_abc import events_to_abc

            logger.info("`abc` is empty; auto-transcribing `source_audio` with SheetSage2 ...")
            src_wf = source_audio["waveform"]
            src_sr = int(source_audio["sample_rate"])
            if src_wf.ndim == 2:
                src_wf = src_wf[None]
            mono_24k = comfy.audio.resample(src_wf.float().mean(dim=1), src_sr, 24000)
            sheetsage = _get_sheetsage_encoder(audio_encoder=audio_encoder, checkpoints_dir=checkpoints_dir)
            comfy.model_management.load_model_gpu(sheetsage.patcher)
            with torch.inference_mode():
                events = sheetsage.model.transcribe(mono_24k.to(sheetsage.load_device))
            raw_abc = events_to_abc(events, mono_24k.shape[-1] / 24000.0, melody_only=False)

        # Validate & normalize incoming ABC score (supports both `full` with chords and `melody` without chords)
        clean_target_abc = sanitize_target_abc(raw_abc)
        target_score = parse_abc(clean_target_abc)
        has_chords = len(target_score.voices["Vocal"].chords) > 0
        cot_mode = "full" if has_chords else "melody"
        target_seconds = float(target_score.voices["Vocal"].time) * 60.0 / target_score.bpm

        # 1b. Optional automatic Whisper ASR on `source_audio` when `lyrics` is empty
        working_lyrics = lyrics or ""
        if not working_lyrics.strip() and source_audio is not None:
            working_lyrics = transcribe_source_audio_to_lrc(
                source_audio=source_audio,
                target_abc=clean_target_abc,
                checkpoints_dir=checkpoints_dir,
                lyrics_lookup=lyrics_lookup,
            )

        lang_hint = detect_language(working_lyrics)

        # Collect all connected timbre clips (0 = pure style mode, 1 = single clip, 2+ = smart selection)
        timbre_clips = [t for t in (timbre, timbre_2, timbre_3, timbre_4) if t is not None]

        # === ZERO-TIMBRE PURE-STYLE MODE ===
        if not timbre_clips:
            effective_lyrics = (
                upgrade_target_lyrics_to_lrc(working_lyrics, target_seconds)
                if lyrics_lookup
                else working_lyrics
            )
            final_abc, target_lyrics, detected_lang = build_target_only_lyrics_and_ties(
                target_abc=clean_target_abc,
                user_lyrics=effective_lyrics,
            )
            final_style = format_style(style, detected_lang, bpm=target_score.bpm)

            if model is None or clip is None or vae is None:
                loaded_model, loaded_clip, loaded_vae = load_yue2_bundle(ckpt_name, checkpoints_dir)
                model = model or loaded_model
                clip = clip or loaded_clip
                vae = vae or loaded_vae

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

        # === VOICE-PRESERVING COVER MODE (1 OR MORE TIMBRE CLIPS) ===
        # 2. Analyze all connected timbre clips (cached by SHA-256) and smart-select best match if 2+
        analyzed_refs = [
            analyze_timbre_reference(
                timbre=clip_audio,
                timbre_lyrics=(timbre_lyrics if len(timbre_clips) == 1 else ""),
                audio_encoder=audio_encoder,
                checkpoints_dir=checkpoints_dir,
                language_hint=lang_hint if lang_hint != "other" else "",
                lyrics_lookup=lyrics_lookup,
            )
            for clip_audio in timbre_clips
        ]
        target_drums = None
        if len(analyzed_refs) > 1 and source_audio is not None:
            src_np, src_sr = _audio_dict_to_np(source_audio)
            target_drums = measure_audio_features(src_np, src_sr)["drums"]
        ref_info, _sel_report = select_best_reference(
            candidates=analyzed_refs,
            target_bpm=target_score.bpm,
            target_drums=target_drums,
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
                    # Clamp shift so the transposed vocal range stays comfortable for the target singer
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

        # 4. Optional online published LRC lookup + section-aligned composite lyrics & Chinese held-note ties
        effective_lyrics = (
            upgrade_target_lyrics_to_lrc(working_lyrics, comp_plan["target_seconds"])
            if lyrics_lookup
            else working_lyrics
        )
        final_composite_abc, composite_lyrics, detected_lang = build_composite_lyrics_and_ties(
            composite_abc=comp_plan["composite_abc"],
            target_abc=clean_target_abc,
            boundary_quarters=comp_plan["boundary_quarters"],
            ref_lyrics=ref_info["lyrics"],
            user_lyrics=effective_lyrics,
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

        # 6. Load YuE2 (MODEL, CLIP, VAE) if not passed via optional inputs
        if model is None or clip is None or vae is None:
            loaded_model, loaded_clip, loaded_vae = load_yue2_bundle(ckpt_name, checkpoints_dir)
            model = model or loaded_model
            clip = clip or loaded_clip
            vae = vae or loaded_vae

        # 7. Forced-Prefix AR semantic generation (with automatic early-stop detection & fresh-seed retry)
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

        # 8. NAR flow-matching synthesis (with Joint-v9 NAR LoRA) + Audio VAE decode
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

        # 9. Cut off the singer voice-prompt prefix at the exact bar boundary & trim any seam dead air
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
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "YuE2VoiceCover": "YuE2 Voice Cover (保持音色翻唱)",
}

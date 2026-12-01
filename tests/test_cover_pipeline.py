"""Unit and integration tests for ComfyUI-Yue2-Cover."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yue2_cover_plugin.abc_tools import (
    beat_tempo,
    one_section,
    parse_abc,
    sanitize_target_abc,
    strip_chords,
)
from yue2_cover_plugin.compose_score import compose
from yue2_cover_plugin.generator import cut_prefix_and_trim_seam, seam_start
from yue2_cover_plugin.lyrics_planner import build_composite_lyrics_and_ties
from yue2_cover_plugin.nodes import NODE_CLASS_MAPPINGS, YuE2AudioToLyrics, YuE2VoiceCover


REF_ABC = """X:1
T:
M:4/4
L:1/16
Q:1/4=80
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:C
% verse
V: Vocal
z4"C"G4c4e4|"G"d4c4B4z4|
V: Ins
Z2|
"""

TARGET_ABC_FULL = """X:1
T:
M:4/4
L:1/16
Q:1/4=96
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:G
% intro
V: Vocal
Z2|
V: Ins
g4f4e4d4|c4B4A4G4|
% verse
V: Vocal
"G"G4B4d4d4|"Em"e4e4d4d4|
V: Ins
Z2|
% chorus
V: Vocal
"C"c4c4B4B4|"D7"A4A4"G"G4G4|
V: Ins
Z2|
"""


def test_node_schema_matches_requirements():
    assert "YuE2VoiceCover" in NODE_CLASS_MAPPINGS
    assert "YuE2AudioToLyrics" in NODE_CLASS_MAPPINGS

    cover_schema = YuE2VoiceCover.INPUT_TYPES()
    assert list(cover_schema["required"].keys()) == ["model", "clip", "vae", "abc", "style", "lyrics"]
    assert list(cover_schema["optional"].keys()) == [
        "seed",
        "steps",
        "max_retries",
        "timbre_lyrics",
        "trim_seam",
        "auto_key_match",
        "timbre",
        "audio_encoder",
    ]
    for removed in ("ckpt_name", "timbre_2", "timbre_3", "timbre_4", "source_audio", "lyrics_lookup", "asr_language", "whisper_model"):
        assert removed not in cover_schema["optional"]
    assert YuE2VoiceCover.RETURN_TYPES == ("AUDIO",)
    assert YuE2VoiceCover.RETURN_NAMES == ("audio",)

    asr_schema = YuE2AudioToLyrics.INPUT_TYPES()
    assert list(asr_schema["required"].keys()) == ["audio"]
    assert list(asr_schema["optional"].keys()) == ["whisper_model", "asr_language", "lyrics_lookup", "abc"]
    assert "style_hint" not in asr_schema["optional"]
    assert asr_schema["optional"]["asr_language"][0] == ["auto", "zh", "en", "ja", "ko", "yue"]
    assert asr_schema["optional"]["whisper_model"][1]["default"] == "whisper-small"
    assert "whisper-small" in asr_schema["optional"]["whisper_model"][0]
    assert "whisper-medium" in asr_schema["optional"]["whisper_model"][0]
    assert YuE2AudioToLyrics.RETURN_TYPES == ("STRING",)
    assert YuE2AudioToLyrics.RETURN_NAMES == ("lyrics",)


def test_sanitize_target_abc_handles_missing_section_and_single_voice():
    raw = """```abc
X:1
T:
M:4/4
L:1/16
Q:1/4=95.6
V: Vocal
K:C
c4d4e4f4|g8g8|
```"""
    cleaned = sanitize_target_abc(raw)
    parsed = parse_abc(cleaned)
    assert parsed.bpm == 96
    assert len(parsed.voices["Vocal"].bars) == 2
    assert len(parsed.voices["Ins"].bars) == 2
    assert "% verse" in cleaned


def test_compose_aligns_to_exact_25hz_codec_frame_and_preserves_target():
    joined, _, _, inv, timing = compose(REF_ABC, TARGET_ABC_FULL, reference_audio_seconds=6.0)
    assert inv["pass"] is True
    assert timing["target_and_composite_bpm"] == 96
    assert abs(timing["reference_normalized_seconds"] * 25 - timing["reference_codec_frames"]) < 1e-9
    assert timing["reference_samples_48khz"] == int(round(timing["reference_normalized_seconds"] * 48000))


def test_melody_only_mode_strips_chords_cleanly():
    target_melody = strip_chords(TARGET_ABC_FULL)
    ref_melody = strip_chords(REF_ABC)
    joined, _, _, inv, _ = compose(ref_melody, target_melody)
    assert inv["pass"] is True
    comp = parse_abc(joined)
    assert comp.voices["Vocal"].chords == []


def test_official_yue2_tagged_lyrics_leave_instrumental_intro_empty():
    joined, _, _, _, timing = compose(REF_ABC, TARGET_ABC_FULL)
    user_lyrics = "[Verse]\n清晨阳光照进窗台\n微风吹过街道\n\n[Chorus]\n陪我奔向远方\n把阴影留在身后"
    final_abc, comp_lyrics, lang = build_composite_lyrics_and_ties(
        composite_abc=joined,
        target_abc=TARGET_ABC_FULL,
        boundary_quarters=Fraction(timing["reference_boundary_quarters"]),
        ref_lyrics=["歌手参考音色第一句"],
        user_lyrics=user_lyrics,
    )
    assert lang == "zh"
    # Intro must be an empty [Intro] block while Verse and Chorus carry their lyrics
    assert "[Intro]\n\n[Verse]\n清晨阳光照进窗台" in comp_lyrics
    assert "[Chorus]\n陪我奔向远方" in comp_lyrics
    assert comp_lyrics.startswith("[Verse]\n歌手参考音色第一句")
    parse_abc(final_abc)


def test_lrc_lyrics_apply_chinese_held_tail_ties():
    joined, _, _, _, timing = compose(REF_ABC, TARGET_ABC_FULL)
    # Verse starts at bar 2 = 8 quarters at 96 BPM -> 5.0s; Chorus at bar 4 = 16 quarters -> 10.0s
    # Notice Verse bar 2 has 4 notes (`e4e4d4d4`) for a 3-char line -> last same-pitch pair `d4-d4` gets tied!
    lrc = (
        "[00:05.00]看阳光\n"
        "[00:07.50]微风吹\n"
        "[00:10.00]向远方\n"
        "[00:12.50]不回头\n"
    )
    final_abc, comp_lyrics, lang = build_composite_lyrics_and_ties(
        composite_abc=joined,
        target_abc=TARGET_ABC_FULL,
        boundary_quarters=Fraction(timing["reference_boundary_quarters"]),
        ref_lyrics=["参考句"],
        user_lyrics=lrc,
    )
    assert lang == "zh"
    assert "d4-d4" in final_abc or "G4-G4" in final_abc
    assert "看阳光" in comp_lyrics


def test_cut_prefix_and_trim_seam():
    sr = 16000
    t1 = np.linspace(0, 1, sr * 2, endpoint=False)
    ref_part = 0.25 * np.sin(2 * np.pi * 220 * t1)
    echo_part = 0.2 * np.sin(2 * np.pi * 330 * np.linspace(0, 1, int(sr * 0.5), endpoint=False))
    dead_air = np.zeros(int(sr * 0.6), dtype=np.float32)
    song_part = 0.3 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, sr * 3, endpoint=False))
    full = np.concatenate([ref_part, echo_part, dead_air, song_part]).astype(np.float32)
    wav = torch.from_numpy(np.stack([full, full], axis=0))[None]  # [1, 2, N]

    cut_audio, trimmed = cut_prefix_and_trim_seam(
        {"waveform": wav, "sample_rate": sr},
        reference_seconds=2.0,
        enable_trim_seam=True,
    )
    assert 0.95 <= trimmed <= 1.15
    out_sec = cut_audio["waveform"].shape[-1] / sr
    assert abs(out_sec - 3.05) < 0.1
    assert seam_start(song_part[:, None], sr) is None


def test_one_section_and_beat_tempo():
    sec = one_section(TARGET_ABC_FULL)
    assert sec.count("% ") == 1 and "% verse" in sec
    beats = [0.25 + 0.5 * k for k in range(20)]
    assert abs(beat_tempo(beats) - 120.0) < 1e-3


def test_transpose_abc_shifts_all_pitches_chords_and_keys():
    from yue2_cover_plugin.abc_tools import parse_abc, transpose_abc

    orig = parse_abc(REF_ABC)
    up5 = transpose_abc(REF_ABC, 5)
    shifted = parse_abc(up5)
    assert shifted.voices["Vocal"].keys[0][1] == "F"
    assert shifted.voices["Vocal"].chords[0][1] == "F"
    assert [n[1] for n in shifted.voices["Vocal"].notes] == [n[1] + 5 for n in orig.voices["Vocal"].notes]
    assert [n[1] for n in shifted.voices["Ins"].notes] == [n[1] + 5 for n in orig.voices["Ins"].notes]


def test_lyrics_planner_never_puts_lyrics_into_zero_note_interlude():
    from yue2_cover_plugin.lyrics_planner import _assign_tagged_blocks_to_sections

    # Mirrors Xu Wei LanLianHua SheetSage2 8-section layout (interludes have 0 vocal notes!)
    sec_list = [
        {"label": "verse", "note_count": 64, "is_sung": True},
        {"label": "chorus", "note_count": 20, "is_sung": True},
        {"label": "interlude", "note_count": 0, "is_sung": False},
        {"label": "verse", "note_count": 63, "is_sung": True},
        {"label": "chorus", "note_count": 20, "is_sung": True},
        {"label": "interlude", "note_count": 0, "is_sung": False},
        {"label": "verse", "note_count": 60, "is_sung": True},
        {"label": "outro", "note_count": 30, "is_sung": True},
    ]
    user_blocks = [
        ("verse 1", ["没有什么能够阻挡", "你对自由的向往", "天马行空的生涯", "你的心了无牵挂"]),
        ("pre-chorus", ["穿过幽暗的岁月", "也曾感到彷徨", "当你低头的瞬间", "才发觉脚下的路"]),
        ("chorus", ["心中那自由的世界", "如此的清澈高远", "盛开着永不凋零", "蓝莲花"]),
        ("pre-chorus", ["穿过幽暗的岁月", "也曾感到彷徨", "当你低头的瞬间", "才发觉脚下的路"]),
        ("pre-chorus", ["穿过幽暗的岁月", "也曾感到彷徨", "当你低头的瞬间", "才发觉脚下的路"]),
        ("chorus", ["心中那自由的世界", "如此的清澈高远", "盛开着永不凋零", "蓝莲花"]),
        ("guitar solo", []),
        ("outro", []),
    ]
    assigned = _assign_tagged_blocks_to_sections(user_blocks, sec_list)
    assert assigned[2] == [], "0-note interlude must remain empty!"
    assert assigned[5] == [], "0-note interlude must remain empty!"
    assert assigned[6] == [], "trailing guitar solo must remain empty!"
    assert assigned[7] == [], "trailing outro must remain empty!"
    assert len(assigned[0]) >= 6 and len(assigned[1]) >= 2
    assert len(assigned[3]) >= 6 and len(assigned[4]) >= 2


def test_lyrics_lookup_schema_and_offline_helpers():
    from yue2_cover_plugin.lyrics_lookup import (
        extract_query_lines,
        line_overlap,
        parse_netease_lrc,
    )

    spec = YuE2AudioToLyrics.INPUT_TYPES()
    assert "lyrics_lookup" in spec["optional"]
    assert spec["optional"]["lyrics_lookup"][0] == "BOOLEAN"
    assert spec["optional"]["lyrics_lookup"][1]["default"] is True

    sample_lrc = "[00:00.40]作词：许巍\n[00:05.71]没有什么能够阻挡\n[00:11.13]你对自由的向往\n[00:16.69]天马行空的生涯\n"
    parsed = parse_netease_lrc(sample_lrc)
    assert len(parsed) == 3
    assert parsed[0] == (5.71, "没有什么能够阻挡")

    q = extract_query_lines(["没有什么能够阻挡", "你对自由的向往", "天马星空的生涯"])
    assert line_overlap(q, [t for _, t in parsed]) == 1.0


def test_smart_multi_clip_reference_selection_uses_tempo_and_drums():
    from yue2_cover_plugin.audio_features import select_best_reference

    ballad_clip = {"name": "ballad", "true_bpm": 88.0, "drums": 0.12}
    rock_clip = {"name": "rock", "true_bpm": 91.0, "drums": 0.45}
    fast_clip = {"name": "fast", "true_bpm": 140.0, "drums": 0.42}

    # For a 90 BPM rock song (drums=0.44), rock_clip beats ballad_clip even though both fit MAX_STRETCH
    chosen, rep = select_best_reference([ballad_clip, rock_clip, fast_clip], target_bpm=90, target_drums=0.44)
    assert chosen["name"] == "rock"
    assert rep["chosen_index"] == 1

    # For a 90 BPM acoustic ballad (drums=0.10), ballad_clip wins
    chosen2, _ = select_best_reference([ballad_clip, rock_clip, fast_clip], target_bpm=90, target_drums=0.10)
    assert chosen2["name"] == "ballad"


def test_source_asr_noise_filter_and_unheard_spans():
    from yue2_cover_plugin.source_asr import heard_noise, prompt_echo, unheard_spans

    assert heard_noise("词曲" * 10, 1.0) is True
    assert heard_noise("没有什么能够阻挡", 4.0) is False
    assert prompt_echo("以下是一首中文歌曲的歌词以下是一首中文歌曲", "以下是一首中文歌曲的歌词。") is True
    assert prompt_echo("没有什么能够阻挡", "以下是一首中文歌曲的歌词。") is False

    # Notes from 0-5s are heard; notes from 10-15s are unheard -> should emit 1 refill span around [9.5, 15.5]
    segs = [{"start": 0.0, "end": 5.0, "text": "没有什么能够阻挡", "words": [{"w": "没", "s": 0.5, "e": 1.0}, {"w": "挡", "s": 4.2, "e": 4.8}]}]
    notes = [(0.5, 1.0), (4.2, 4.8), (10.0, 11.0), (11.2, 13.0), (13.2, 15.0)]
    spans = unheard_spans(segs, notes)
    assert len(spans) == 1
    assert spans[0][0] == 9.5 and spans[0][1] == 15.5


def test_zero_timbre_pure_style_lyrics_planner():
    from yue2_cover_plugin.lyrics_planner import build_target_only_lyrics_and_ties

    final_abc, formatted, lang = build_target_only_lyrics_and_ties(
        REF_ABC, "[Verse]\n分手应该体面\n谁都不要说抱歉\n"
    )
    assert lang == "zh"
    assert "[Verse]" in formatted
    assert "分手应该体面" in formatted
    assert parse_abc(final_abc).bpm == 80


def test_intro_pickup_notes_are_never_silenced():
    from yue2_cover_plugin.lyrics_planner import build_target_only_lyrics_and_ties

    houlai_like = """X:1
T:
M:4/4
L:1/16
Q:1/4=75
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:Eb
% intro
V: Vocal
z4"Ab"z4"Bb"z4g2fe|
V: Ins
z6ggf4z4|
% verse
V: Vocal
"Eb"e4z2e2e2f2g2a2|"Gm"g6a2f2ef3dd|
V: Ins
Z2|
"""
    final_abc, formatted, _ = build_target_only_lyrics_and_ties(
        houlai_like, "[Verse]\n后来我总算学会了如何去爱\n"
    )
    assert "g2fe|" in final_abc, "Intro pickup notes (anacrusis) for Line 1 must NEVER be silenced!"
    assert "[Intro]" in formatted and "[Verse]\n后来我总算学会了如何去爱" in formatted


def test_hf_whisper_dir_discovery_priority(tmp_path):
    from yue2_cover_plugin.whisper_backend import resolve_hf_whisper_dir

    ckpt_dir = tmp_path / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    whisper_dir = tmp_path / "models" / "whisper"
    # Place two different versions under ComfyUI/models/whisper/
    for name in ("whisper-base", "whisper-large-v3"):
        d = whisper_dir / name
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"0")

    chosen = resolve_hf_whisper_dir(checkpoints_dir=ckpt_dir, auto_download=False)
    assert chosen.name == "whisper-large-v3"

    # Preferred whisper-small takes top priority when present
    sm = whisper_dir / "whisper-small"
    sm.mkdir(parents=True)
    (sm / "config.json").write_text("{}", encoding="utf-8")
    (sm / "model.safetensors").write_bytes(b"0")
    chosen2 = resolve_hf_whisper_dir(checkpoints_dir=ckpt_dir, auto_download=False)
    assert chosen2.name == "whisper-small"

    # Explicit model_name overrides priority
    chosen3 = resolve_hf_whisper_dir(checkpoints_dir=ckpt_dir, auto_download=False, model_name="whisper-base")
    assert chosen3.name == "whisper-base"


def test_enhance_vocals_for_asr_suppresses_percussion_and_preserves_length():
    from yue2_cover_plugin.whisper_backend import enhance_vocals_for_asr

    sr = 16000
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    # Harmonic vocal-range tone (440 Hz) + strong percussive impulses
    harmonic = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    rng = np.random.default_rng(0)
    drums = np.zeros_like(harmonic)
    for hit in range(0, len(drums) - 640, sr // 4):
        env = np.exp(-np.linspace(0.0, 6.0, 640, dtype=np.float32))
        drums[hit : hit + 640] = 0.6 * rng.standard_normal(640).astype(np.float32) * env
    mixed = harmonic + drums

    out, perc_ratio = enhance_vocals_for_asr(mixed, sr=sr)
    assert out.shape == mixed.shape
    assert perc_ratio > 0.08
    # Pure harmonic bypasses HPSS subtraction cleanly
    out_dry, dry_perc = enhance_vocals_for_asr(harmonic, sr=sr)
    assert out_dry.shape == harmonic.shape
    assert dry_perc < 0.08

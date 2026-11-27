"""Join a transcribed reference voice score and a target song ABC score under a single tempo.

Adapted from Ornn8/yue2-cover/yue2_cover/compose_score.py (Apache-2.0).
Guarantees:
1. One unified tempo (target song's BPM) across the entire composite score.
2. Exact alignment of the reference/target boundary to a 25 Hz YuE2 codec frame.
3. Avoidance of (30n, 30n+1) second MERT-v2 sub-second chunk tail truncation.
4. Bit-exact preservation of all target song notes, bars, chords, keys, and sections.
"""

from __future__ import annotations

from fractions import Fraction
import math

from .abc_tools import AbcError, DURATIONS, TOKEN, VOICES, parse_abc


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AbcError(message)


def scale_music_token(match, factor: int) -> str:
    if match.group("note") is None or factor == 1:
        return match.group(0)
    units = int(match.group("duration") or "1") * factor
    chunks = []
    while units:
        chunk = max(n for n in DURATIONS if n <= units)
        chunks.append(chunk)
        units -= chunk
    pitch = (match.group("acc") or "") + match.group("note") + match.group("oct")
    rest = match.group("note") == "z"
    return "".join(
        pitch + (str(n) if n != 1 else "")
        + ("-" if not rest and (i < len(chunks) - 1 or match.group("tie")) else "")
        for i, n in enumerate(chunks)
    )


def normalize(text: str, unit: Fraction, bpm: int) -> str:
    original = parse_abc(text)
    factor = original.unit / unit
    require(factor.denominator == 1, "Common unit must represent all original durations")
    lines = text.splitlines()
    lines[3] = f"L:1/{unit.denominator}"
    lines[4] = f"Q:1/4={bpm}"
    for index in original.music_lines:
        lines[index] = TOKEN.sub(lambda match: scale_music_token(match, factor.numerator), lines[index])
    output = "\n".join(lines) + "\n"
    normalized = parse_abc(output)
    for name in VOICES:
        before, after = original.voices[name], normalized.voices[name]
        require(
            before.notes == after.notes
            and before.bars == after.bars
            and before.chords == after.chords
            and before.keys == after.keys,
            f"Unit normalization changed {name} events",
        )
    return output


def sections(score) -> list[tuple[Fraction, str]]:
    positions = dict.fromkeys(VOICES, Fraction(0))
    bar_indices = dict.fromkeys(VOICES, 0)
    events = []
    for index, line in enumerate(score.text.splitlines()):
        if line.startswith("% "):
            require(positions["Vocal"] == positions["Ins"], "Section occurs between unsynchronized voices")
            events.append((positions["Vocal"], line))
        if index in score.music_lines:
            voice = score.music_lines[index]
            count = sum(
                int(bar[1:] or "1") if bar.startswith("Z") else 1
                for bar in (part.strip() for part in line[:-1].split("|") if part.strip())
            )
            bar_indices[voice] += count
            last = score.voices[voice].bars[bar_indices[voice] - 1]
            positions[voice] = last[0] + last[1]
    return events


def effective_keys(events):
    by_time = {}
    for onset, key in events:
        by_time[onset] = key
    result = []
    for onset, key in sorted(by_time.items()):
        if not result or result[-1][1] != key:
            result.append((onset, key))
    return result


def target_body_with_boundary(target_text: str) -> str:
    lines = target_text.splitlines()
    boundary = {"M": lines[2], "K": lines[7]}
    seen, output = set(), []
    for index in range(8, len(lines)):
        line = lines[index]
        output.append(line)
        if line in ("V: Vocal", "V: Ins") and line not in seen:
            seen.add(line)
            next_index, fields = index + 1, set()
            while next_index < len(lines) and lines[next_index].startswith(("M:", "K:")):
                fields.add(lines[next_index].split(":", 1)[0])
                next_index += 1
            for name in ("M", "K"):
                if name not in fields:
                    output.append(boundary[name])
    require(len(seen) == 2, "Target does not begin with both native voices")
    return "\n".join(output) + "\n"


def verify_target(target, composite, offset: Fraction) -> dict:
    checks = {}
    for name in VOICES:
        expected, actual = target.voices[name], composite.voices[name]
        require(
            not any(t < offset < t + d for t, _, d in actual.notes),
            f"A {name} note crosses the reference/target boundary",
        )
        notes = [[t - offset, p, d] for t, p, d in actual.notes if t >= offset]
        chords = [(t - offset, c) for t, c in actual.chords if t >= offset]
        bars = [(t - offset, d, meter) for t, d, meter in actual.bars if t >= offset]
        keys = [(t - offset, k) for t, k in actual.keys if t >= offset]
        checks[name] = {
            "notes_exact": notes == expected.notes,
            "chords_exact": chords == expected.chords,
            "bars_exact": bars == expected.bars,
            "effective_keys_exact": effective_keys(keys) == effective_keys(expected.keys),
            "note_count": len(notes),
            "bar_count": len(bars),
            "chord_count": len(chords),
        }
        require(
            all(checks[name][k] for k in ("notes_exact", "chords_exact", "bars_exact", "effective_keys_exact")),
            f"Target {name} relative events changed",
        )
    expected_sections = sections(target)
    actual_sections = [(t - offset, label) for t, label in sections(composite) if t >= offset]
    require(actual_sections == expected_sections, "Target section positions/labels changed")
    require(composite.bpm == target.bpm, "Target tempo changed")
    require(composite.voices["Vocal"].time - offset == target.voices["Vocal"].time, "Target duration changed")
    return {
        "pass": True,
        "tempo_exact": True,
        "sections_exact": True,
        "duration_exact": True,
        "voices": checks,
    }


def _render_padding_bars(padding_quarters: Fraction, unit: Fraction) -> str:
    """Render padding_quarters as valid 1..64 bar Z rests with power-of-two meter denominator."""
    # meter = padding_quarters / 4. Its denominator divides 4 * unit.denominator (always a power of 2 <= 4096).
    # If meter.denominator == 2048 or 4096 (> 1024 limit in meter_value), split into multiple bars!
    meter = padding_quarters / 4
    bars = 1
    while meter.denominator > 1024 or meter.numerator > 64:
        if meter.numerator % 2 == 0:
            meter = Fraction(meter.numerator // 2, meter.denominator)
            bars *= 2
        else:
            break
    z_token = f"Z{bars}|" if bars > 1 else "Z|"
    return (
        "% interlude\n"
        f"V: Vocal\nM:{meter.numerator}/{meter.denominator}\n{z_token}\n"
        f"V: Ins\nM:{meter.numerator}/{meter.denominator}\n{z_token}\n"
    )


def compose(reference_text: str, target_text: str, reference_audio_seconds: float | None = None):
    """Join reference_text + target_text under target_text's BPM with exact 25 Hz frame alignment."""
    reference, target = parse_abc(reference_text), parse_abc(target_text)
    unit = min(reference.unit, target.unit)
    normalized_ref = normalize(reference_text, unit, target.bpm)
    normalized_target = normalize(target_text, unit, target.bpm)
    original_quarters = reference.voices["Vocal"].time

    # Smallest native length grid that also lands on an exact 25 Hz codec frame
    quarter_unit = unit * 4
    frame_unit = quarter_unit * 1500 / target.bpm
    boundary_step = quarter_unit * frame_unit.denominator
    boundary_quarters = boundary_step * math.ceil(original_quarters / boundary_step)
    # If the target starts directly with a sung section (e.g. `% verse`), always ensure a short
    # `% interlude` rest separator (`padding_quarters > 0`) so two `[Verse]` blocks never collide back-to-back.
    target_secs = sections(target)
    first_target_label = target_secs[0][1][2:].strip().lower() if target_secs else ""
    if boundary_quarters == original_quarters and first_target_label not in ("intro", "interlude", "silence"):
        boundary_quarters += boundary_step
    # Avoid (30n, 30n+1) seconds where MERT-v2 30s chunking would drop a sub-second tail
    while (boundary_quarters * 60 / target.bpm) > 30 and Fraction(0) < (boundary_quarters * 60 / target.bpm) % 30 < 1:
        boundary_quarters += boundary_step

    padding_quarters = boundary_quarters - original_quarters
    if padding_quarters:
        normalized_ref += _render_padding_bars(padding_quarters, unit)

    parse_abc(normalized_ref)
    joined = normalized_ref + target_body_with_boundary(normalized_target)
    composite = parse_abc(joined)
    invariant = verify_target(target, composite, boundary_quarters)

    duration = boundary_quarters * 60 / target.bpm
    frames = duration * 25
    require(frames.denominator == 1, "Reference boundary does not align to a 25 Hz codec frame")
    target_seconds = target.voices["Vocal"].time * 60 / target.bpm
    original_score_seconds = original_quarters * 60 / reference.bpm
    rate = Fraction(target.bpm, reference.bpm)

    timing = {
        "reference_original_bpm": reference.bpm,
        "target_and_composite_bpm": target.bpm,
        "common_unit": str(unit),
        "reference_original_quarters": str(original_quarters),
        "reference_original_score_seconds": float(original_score_seconds),
        "reference_atempo_rate": float(rate),
        "reference_padding_quarters": str(padding_quarters),
        "reference_padding_seconds": float(padding_quarters * 60 / target.bpm),
        "reference_boundary_quarters": str(boundary_quarters),
        "reference_normalized_seconds": float(duration),
        "reference_codec_frames": int(frames.numerator),
        "reference_samples_48khz": int(duration * 48000),
        "target_seconds": float(target_seconds),
        "composite_seconds": float(duration + target_seconds),
        "composite_nominal_codec_frames": int(round(float((duration + target_seconds) * 25))),
    }
    if reference_audio_seconds is not None:
        require(math.isfinite(reference_audio_seconds) and reference_audio_seconds > 0, "Invalid reference audio duration")
        timing["input_reference_audio_seconds"] = float(reference_audio_seconds)
    return joined, normalized_ref, normalized_target, invariant, timing

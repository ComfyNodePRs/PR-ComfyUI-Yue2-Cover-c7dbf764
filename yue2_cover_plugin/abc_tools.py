"""Inspect and normalize the two-voice ABC dialect used by YuE2 and SheetSage2.

Adapted from Ornn8/yue2-cover (Apache-2.0) with robustness extensions for
ComfyUI official YuE2GenerateABC and SheetSage2AudioToABC node outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import re


VOICES = ("Vocal", "Ins")
DURATIONS = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48}
QUALITIES = (
    "", "m", "dim", "aug", "7", "maj7", "m7", "dim7", "m7b5",
    "sus4", "sus2", "6", "m6", "7sus4", "m(maj7)",
)
PITCH_NAME = r"[A-G](?:bb|##|b|#)?"
CHORD = re.compile(
    PITCH_NAME + "(?:" + "|".join(re.escape(q) for q in QUALITIES)
    + ")(?:/" + PITCH_NAME + ")?"
)
TOKEN = re.compile(
    r'"(?P<chord>[^"\n]*)"|\[K:(?P<key>[^\]\n]+)\]|'
    r"(?P<acc>\^\^|__|\^|_|=)?(?P<note>[A-Ga-gz])"
    r"(?P<oct>[,']*)(?P<duration>[0-9]*)(?P<tie>-?)"
)
NATURAL = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
KEYS = {
    **dict(zip(("Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#"), range(-7, 8))),
    **dict(zip(("Abm", "Ebm", "Bbm", "Fm", "Cm", "Gm", "Dm", "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m"), range(-7, 8))),
}


class AbcError(ValueError):
    """Unsupported notation or a failed structural invariant."""


def fail(condition: bool, message: str) -> None:
    if condition:
        raise AbcError(message)


def key_accidentals(key: str) -> dict[str, int]:
    fail(key not in KEYS, f"Unsupported key {key!r}; use a standard major or minor K: field")
    count = KEYS[key]
    result = {letter: 0 for letter in NATURAL}
    for letter in ("FCGDAEB" if count > 0 else "BEADGCF")[:abs(count)]:
        result[letter] = 1 if count > 0 else -1
    return result


def meter_value(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", text.strip())
    fail(match is None, f"Unsupported meter {text!r}; write an explicit fraction")
    n, d = map(int, match.groups())
    fail(d > 1024 or d & (d - 1) != 0, f"Unsupported meter denominator {d}")
    return n, d


@dataclass
class Voice:
    meter: tuple[int, int]
    key: str
    time: Fraction = Fraction(0)
    notes: list = field(default_factory=list)
    bars: list = field(default_factory=list)
    chords: list = field(default_factory=list)
    keys: list = field(default_factory=list)
    pending: tuple | None = None


@dataclass
class Score:
    text: str
    unit: Fraction
    bpm: int
    voices: dict[str, Voice]
    music_lines: dict[int, str]


def parse_bar(body: str, voice: Voice, unit: Fraction, context: str) -> None:
    n, d = voice.meter
    length = Fraction(4 * n, d)
    start = voice.time
    offset = Fraction(0)
    local = {}
    if body == "Z":
        fail(voice.pending is not None, f"{context}: tie enters a full-measure rest")
        offset = length
    else:
        cursor = 0
        while cursor < len(body):
            if body[cursor].isspace():
                cursor += 1
                continue
            match = TOKEN.match(body, cursor)
            fail(match is None, f"{context}: unsupported token at {body[cursor:cursor + 24]!r}")
            cursor = match.end()
            chord, key = match.group("chord", "key")
            fail(offset >= length, f"{context}: event after the measure end")
            if chord is not None:
                fail(CHORD.fullmatch(chord) is None, f"{context}: unsupported chord {chord!r}")
                voice.chords.append((start + offset, chord))
                continue
            if key is not None:
                key_accidentals(key)
                voice.key = key
                voice.keys.append((start + offset, key))
                local = {}
                continue
            note, acc, octave, tie = match.group("note", "acc", "oct", "tie")
            units = int(match.group("duration") or "1")
            fail(units not in DURATIONS, f"{context}: unsupported duration {units}; split it into tied supported lengths")
            duration = units * unit * 4
            fail(offset + duration > length, f"{context}: note/rest exceeds meter duration")
            fail("," in octave and "'" in octave, f"{context}: mixed octave marks")
            if note == "z":
                fail(bool(acc or octave or tie), f"{context}: a rest cannot have accidentals, octave marks or ties")
                fail(voice.pending is not None, f"{context}: tie enters a rest")
            else:
                letter = note.upper()
                written = 60 + NATURAL[letter] + (12 if note.islower() else 0)
                written += 12 * (octave.count("'") - octave.count(","))
                alteration = local.get(letter, key_accidentals(voice.key)[letter])
                if acc:
                    alteration = {"=": 0, "_": -1, "__": -2, "^": 1, "^^": 2}[acc]
                    local[letter] = alteration
                pitch = written + alteration
                if voice.pending is not None:
                    old_pitch, old_written = voice.pending
                    if not acc and written == old_written:
                        pitch = old_pitch
                    fail(pitch != old_pitch, f"{context}: tie changes pitch from {old_pitch} to {pitch}")
                    voice.notes[-1][2] += duration
                else:
                    fail(not 0 <= pitch <= 127, f"{context}: pitch {pitch} is outside MIDI range")
                    voice.notes.append([start + offset, pitch, duration])
                voice.pending = (pitch, written) if tie else None
            offset += duration
    fail(offset != length, f"{context}: duration {offset} quarter notes != meter duration {length}")
    voice.bars.append((start, length, voice.meter))
    voice.time += length


def parse_abc(text: str) -> Score:
    """Parse native YuE2 / SheetSage2 two-voice ABC into exact quarter-note events."""
    lines = text.splitlines()
    fail(len(lines) < 12, "Incomplete native two-voice ABC")
    fail(lines[0:2] != ["X:1", "T:"], "Expected native X:1 and blank T: header")
    fail(not lines[2].startswith("M:"), "Missing header M:")
    meter = meter_value(lines[2][2:])
    unit_match = re.fullmatch(r"L:1/([1-9][0-9]*)", lines[3])
    fail(unit_match is None, "Expected L:1/<power of two>, usually L:1/32")
    denominator = int(unit_match.group(1))
    fail(denominator > 1024 or denominator & (denominator - 1) != 0, "Unsupported L: denominator")
    unit = Fraction(1, denominator)
    tempo_match = re.fullmatch(r"Q:1/4=([1-9][0-9]*)", lines[4])
    fail(tempo_match is None, "Expected integer quarter-note tempo Q:1/4=<BPM>")
    expected_voices = [
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
        'V: Ins clef=treble name="Ins Melody" snm="Inst."',
    ]
    fail(lines[5:7] != expected_voices, "Preserve native Vocal and Ins voice definitions")
    fail(not lines[7].startswith("K:"), "Missing header K:")
    key = lines[7][2:].strip()
    key_accidentals(key)
    voices = {name: Voice(meter, key, keys=[(Fraction(0), key)]) for name in VOICES}
    music_lines = {}
    cursor = 8
    group = 0
    while cursor < len(lines):
        while cursor < len(lines) and lines[cursor].startswith("% "):
            cursor += 1
        fail(cursor == len(lines), "Dangling section comment without music")
        group += 1
        counts = []
        for name in VOICES:
            context = f"group {group}, {name}"
            fail(cursor >= len(lines) or lines[cursor] != f"V: {name}", f"{context}: expected V: {name}")
            cursor += 1
            voice = voices[name]
            fields = set()
            while cursor < len(lines) and lines[cursor].startswith(("M:", "K:")):
                field_name, value = lines[cursor].split(":", 1)
                fail(field_name in fields, f"{context}: duplicate {field_name}: field")
                fields.add(field_name)
                if field_name == "M":
                    voice.meter = meter_value(value)
                else:
                    value = value.strip()
                    key_accidentals(value)
                    voice.key = value
                    voice.keys.append((voice.time, value))
                cursor += 1
            fail(cursor >= len(lines), f"{context}: missing music line")
            line = lines[cursor]
            fail(not line.endswith("|"), f"{context}: music line must end with a plain barline")
            music_lines[cursor] = name
            cursor += 1
            bars = []
            for bar in line[:-1].split("|"):
                bar = bar.strip()
                fail(not bar, f"{context}: empty measure or unsupported double/repeat barline")
                rest = re.fullmatch(r"Z([0-9]+)?", bar)
                if rest:
                    bars.extend(["Z"] * int(rest.group(1) or "1"))
                else:
                    bars.append(bar)
            fail(not 1 <= len(bars) <= 64, f"{context}: invalid measure count after expanding Z rests")
            counts.append(len(bars))
            for bar in bars:
                parse_bar(bar, voice, unit, f"{context}, bar {len(voice.bars) + 1}")
        fail(counts[0] != counts[1], f"group {group}: voices have different measure counts")
    for name, voice in voices.items():
        fail(voice.pending is not None, f"{name}: unresolved tie at end of score")
    fail(voices["Ins"].chords != [], "Native chord symbols belong in Vocal, not Ins")
    fail(voices["Vocal"].bars != voices["Ins"].bars, "Voice meter/time grids differ")
    fail(voices["Vocal"].keys != voices["Ins"].keys, "Voice key-change timelines differ")
    return Score(text, unit, int(tempo_match.group(1)), voices, music_lines)


def strip_chords(text: str, keep_voice: str = "both") -> str:
    """Remove chord symbols cleanly while preserving exact Vocal/Ins melody notes."""
    source = parse_abc(text)
    lines = text.splitlines(keepends=True)
    for index, name in source.music_lines.items():
        def transform(match):
            if match.group("chord") is not None:
                return ""
            if keep_voice != "both" and name != keep_voice and match.group("note") is not None:
                return "z" + match.group("duration")
            return match.group(0)
        lines[index] = TOKEN.sub(transform, lines[index])
    output = "".join(lines)
    parse_abc(output)
    return output


def _count_bar_measures(music_line: str) -> int:
    count = 0
    for bar in music_line.rstrip("|").split("|"):
        bar = bar.strip()
        if not bar:
            continue
        rest = re.fullmatch(r"Z([0-9]+)?", bar)
        count += int(rest.group(1) or "1") if rest else 1
    return count


def _line_is_rests_only(music_line: str) -> bool:
    stripped = re.sub(r'"[^"]*"', "", music_line)
    stripped = re.sub(r"\[K:[^\]]+\]", "", stripped)
    return bool(re.fullmatch(r"[zZ0-9|\s]+", stripped))


def sanitize_target_abc(raw_abc: str | list[str]) -> str:
    """Normalize ABC coming from SheetSage2AudioToABC, YuE2GenerateABC, or user text."""
    if isinstance(raw_abc, list):
        raw_abc = raw_abc[0] if raw_abc else ""
    text = str(raw_abc or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    # Strip optional markdown code fences
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    fail(not text, "Empty ABC score input; connect SheetSage2AudioToABC or YuE2GenerateABC.")

    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip() or ln == "T:"]
    # Ensure blank T: is preserved even if stripped
    fixed_lines: list[str] = []
    for ln in text.splitlines():
        s = ln.rstrip()
        if s == "T:" or s:
            fixed_lines.append(s)
    lines = fixed_lines

    # Normalize float tempo Q:1/4=95.6 -> Q:1/4=96 if present
    for idx in range(min(8, len(lines))):
        m_q = re.fullmatch(r"Q:1/4=([0-9]+(?:\.[0-9]+)?)", lines[idx])
        if m_q:
            bpm = max(1, int(round(float(m_q.group(1)))))
            lines[idx] = f"Q:1/4={bpm}"

    # Check if single-voice Vocal-only ABC (e.g. custom edited melody without V: Ins)
    has_ins_header = any(ln.startswith('V: Ins') for ln in lines[:10])
    if not has_ins_header:
        # Insert V: Ins header right after V: Vocal header
        new_lines = []
        inserted_header = False
        for ln in lines:
            new_lines.append(ln)
            if not inserted_header and ln.startswith("V: Vocal"):
                if "clef=" not in ln:
                    new_lines[-1] = 'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"'
                new_lines.append('V: Ins clef=treble name="Ins Melody" snm="Inst."')
                inserted_header = True
        # Also synthesize V: Ins rest groups after each V: Vocal group
        rebuilt = new_lines[:8]
        i = 8
        while i < len(new_lines):
            if new_lines[i].startswith("% "):
                rebuilt.append(new_lines[i])
                i += 1
                continue
            if new_lines[i] == "V: Vocal":
                group_meta = []
                i += 1
                while i < len(new_lines) and new_lines[i].startswith(("M:", "K:")):
                    group_meta.append(new_lines[i])
                    i += 1
                music = new_lines[i]
                i += 1
                n_bars = _count_bar_measures(music)
                rebuilt.append("V: Vocal")
                rebuilt.extend(group_meta)
                rebuilt.append(music)
                rebuilt.append("V: Ins")
                rebuilt.extend(group_meta)
                rebuilt.append(f"Z{n_bars if n_bars > 1 else ''}|")
            else:
                # Bare music line in single-voice ABC without preceding `V: Vocal`
                group_meta = []
                while i < len(new_lines) and new_lines[i].startswith(("M:", "K:")):
                    group_meta.append(new_lines[i])
                    i += 1
                if i < len(new_lines):
                    music = new_lines[i]
                    i += 1
                    n_bars = _count_bar_measures(music)
                    rebuilt.append("V: Vocal")
                    rebuilt.extend(group_meta)
                    rebuilt.append(music)
                    rebuilt.append("V: Ins")
                    rebuilt.extend(group_meta)
                    rebuilt.append(f"Z{n_bars if n_bars > 1 else ''}|")
        lines = rebuilt

    # Ensure there is a `% <section>` comment at the start of the body (line 8)
    if len(lines) > 8 and not lines[8].startswith("% "):
        # Check if the first V: Vocal music line is rests-only -> % intro, else % verse
        first_music = next(
            (lines[j] for j in range(8, min(len(lines), 16))
             if not lines[j].startswith(("V:", "M:", "K:", "% "))),
            "",
        )
        default_label = "% intro" if (first_music and _line_is_rests_only(first_music)) else "% verse"
        lines.insert(8, default_label)

    # Collapse multiple consecutive `% label` comments on the same group into one
    # (plan.py expects one `% label` per section start)
    cleaned: list[str] = lines[:8]
    pending_comments: list[str] = []
    for ln in lines[8:]:
        if ln.startswith("% "):
            pending_comments.append(ln)
        else:
            if pending_comments:
                cleaned.append(pending_comments[-1])
                pending_comments.clear()
            cleaned.append(ln)

    normalized = "\n".join(cleaned) + "\n"
    parse_abc(normalized)
    return normalized


def one_section(text: str) -> str:
    """Format a transcribed singer clip score as a single `% verse` section without trailing rest-only groups."""
    lines = text.splitlines()
    head = []
    while lines and not lines[0].startswith("% ") and len(head) < 8:
        head.append(lines.pop(0))
    groups: list[list[str]] = []
    for line in lines:
        if line.startswith("% "):
            continue
        if line.startswith("V: Vocal"):
            groups.append([])
        if not groups:
            raise AbcError("Unexpected reference score layout near: " + line[:60])
        groups[-1].append(line)

    def rests_only(group: list[str]) -> bool:
        music = [line for line in group if not re.match(r"^[A-Z]:", line)]
        return all(_line_is_rests_only(line) for line in music)

    while len(groups) > 1 and rests_only(groups[-1]):
        groups.pop()
    out = "\n".join(head + ["% verse"] + [line for g in groups for line in g]) + "\n"
    parse_abc(out)
    return out


def beat_tempo(beats: list[float]) -> float:
    """Least-squares seconds per beat over all beats (steadier than median gap for short clips)."""
    n = len(beats)
    if n < 2:
        raise AbcError("Too few beats in the timbre audio clip; use at least 5-10 seconds of singing.")
    mx = (n - 1) / 2.0
    my = sum(beats) / n
    denom = sum((i - mx) ** 2 for i in range(n))
    slope = sum((i - mx) * (t - my) for i, t in enumerate(beats)) / denom
    if slope <= 0:
        raise AbcError("Non-increasing beat timestamps in timbre audio clip.")
    return 60.0 / slope


_MAJOR_KEYS_PC = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_MINOR_KEYS_PC = ["Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "G#m", "Am", "Bbm", "Bm"]
_KEY_TO_PC = {
    "C": 0, "B#": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4,
    "F": 5, "E#": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11,
}
_PC_SHARP = [("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0), ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0)]
_PC_FLAT = [("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0), ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0)]


def _transpose_key_name(key: str, semitones: int) -> str:
    minor = key.endswith("m")
    root = key[:-1] if minor else key
    pc = (_KEY_TO_PC[root] + semitones) % 12
    return _MINOR_KEYS_PC[pc] if minor else _MAJOR_KEYS_PC[pc]


def _transpose_pitch_name(name: str, semitones: int, prefer_flats: bool) -> str:
    m = re.fullmatch(r"([A-G])(bb|##|b|#)?", name)
    if not m:
        return name
    acc_map = {None: 0, "#": 1, "##": 2, "b": -1, "bb": -2}
    pc = (NATURAL[m.group(1)] + acc_map[m.group(2)] + semitones) % 12
    names = _MAJOR_KEYS_PC if prefer_flats else ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return names[pc]


def _transpose_chord(chord: str, semitones: int, prefer_flats: bool) -> str:
    m = re.fullmatch(r"([A-G](?:bb|##|b|#)?)([^/]*)(?:/([A-G](?:bb|##|b|#)?))?", chord)
    if not m:
        return chord
    root = _transpose_pitch_name(m.group(1), semitones, prefer_flats)
    qual = m.group(2) or ""
    bass = m.group(3)
    return f"{root}{qual}/{_transpose_pitch_name(bass, semitones, prefer_flats)}" if bass else f"{root}{qual}"


def _midi_to_abc_note(midi: int, key_acc: dict[str, int], out_local: dict[str, int], prefer_flats: bool) -> str:
    midi = max(0, min(127, midi))
    pc = midi % 12
    # Prefer a letter whose current active accidental in this bar already gives `pc`
    table = _PC_FLAT if prefer_flats else _PC_SHARP
    letter, alt = table[pc]
    for cand_letter, cand_nat in NATURAL.items():
        cur_alt = out_local.get(cand_letter, key_acc[cand_letter])
        if (cand_nat + cur_alt) % 12 == pc:
            letter, alt = cand_letter, cur_alt
            break
    # Compute octave so that written + alt == midi
    written = midi - alt
    octave_diff = (written - (60 + NATURAL[letter])) // 12
    if octave_diff <= 0:
        note_str = letter + ("," * (-octave_diff))
    else:
        note_str = letter.lower() + ("'" * (octave_diff - 1))

    active_alt = out_local.get(letter, key_acc[letter])
    if alt != active_alt:
        acc_str = {0: "=", 1: "^", 2: "^^", -1: "_", -2: "__"}[alt]
        out_local[letter] = alt
    else:
        acc_str = ""
    return acc_str + note_str


def transpose_abc(text: str, semitones: int) -> str:
    """Transpose a two-voice YuE2 ABC score (Vocal, Ins, chords, and K: keys) by exact `semitones`."""
    if semitones == 0:
        return text
    orig_score = parse_abc(text)
    lines = text.splitlines()
    header_key = lines[7][2:].strip()
    new_header_key = _transpose_key_name(header_key, semitones)
    lines[7] = f"K:{new_header_key}"

    voice_in_key = {"Vocal": header_key, "Ins": header_key}
    voice_out_key = {"Vocal": new_header_key, "Ins": new_header_key}
    voice_pending: dict[str, tuple[int, int] | None] = {"Vocal": None, "Ins": None}

    cur_voice = None
    for idx in range(8, len(lines)):
        line = lines[idx]
        if line.startswith("% "):
            continue
        if line.startswith("V: "):
            cur_voice = line[3:].strip()
            continue
        if line.startswith("K:"):
            k = line[2:].strip()
            nk = _transpose_key_name(k, semitones)
            if cur_voice in voice_in_key:
                voice_in_key[cur_voice] = k
                voice_out_key[cur_voice] = nk
            lines[idx] = f"K:{nk}"
            continue
        if line.startswith("M:") or cur_voice not in voice_in_key:
            continue

        # Process music line bar-by-bar
        bars = line[:-1].split("|")
        new_bars = []
        for bar in bars:
            stripped = bar.strip()
            if not stripped or re.fullmatch(r"Z([0-9]+)?", stripped):
                new_bars.append(bar)
                continue
            in_local: dict[str, int] = {}
            out_local: dict[str, int] = {}

            def repl(m):
                chord, key = m.group("chord", "key")
                if chord is not None:
                    prefer_flats = KEYS[voice_out_key[cur_voice]] < 0
                    return f'"{_transpose_chord(chord, semitones, prefer_flats)}"'
                if key is not None:
                    voice_in_key[cur_voice] = key
                    nk = _transpose_key_name(key, semitones)
                    voice_out_key[cur_voice] = nk
                    in_local.clear()
                    out_local.clear()
                    return f"[K:{nk}]"
                note, acc, octave, dur, tie = m.group("note", "acc", "oct", "duration", "tie")
                if note == "z":
                    voice_pending[cur_voice] = None
                    return m.group(0)
                letter = note.upper()
                written = 60 + NATURAL[letter] + (12 if note.islower() else 0)
                written += 12 * (octave.count("'") - octave.count(","))
                alteration = in_local.get(letter, key_accidentals(voice_in_key[cur_voice])[letter])
                if acc:
                    alteration = {"=": 0, "_": -1, "__": -2, "^": 1, "^^": 2}[acc]
                    in_local[letter] = alteration
                pitch = written + alteration
                pending = voice_pending[cur_voice]
                if pending is not None and not acc and written == pending[1]:
                    pitch = pending[0]
                voice_pending[cur_voice] = (pitch, written) if tie else None

                out_k = voice_out_key[cur_voice]
                out_acc = key_accidentals(out_k)
                prefer_flats = KEYS[out_k] < 0
                new_note = _midi_to_abc_note(pitch + semitones, out_acc, out_local, prefer_flats)
                return f"{new_note}{dur}{tie}"

            new_bars.append(TOKEN.sub(repl, bar))
        lines[idx] = "|".join(new_bars) + "|"

    out = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    new_score = parse_abc(out)
    for v in VOICES:
        if len(new_score.voices[v].notes) != len(orig_score.voices[v].notes):
            raise AbcError(f"Transpose changed note count in {v}")
        for o_n, n_n in zip(orig_score.voices[v].notes, new_score.voices[v].notes):
            if n_n[1] != max(0, min(127, o_n[1] + semitones)):
                raise AbcError(f"Transpose pitch mismatch in {v}: {o_n[1]}+{semitones} != {n_n[1]}")
    return out


def _merge_rests_in_bar(bar: str) -> str:
    """Merge consecutive `z<dur>` rests in a silenced bar into minimal valid DURATIONS tokens."""
    out_parts: list[str] = []
    pending_z = 0
    has_non_rest = False

    def flush_z():
        nonlocal pending_z
        while pending_z > 0:
            chunk = max(d for d in DURATIONS if d <= pending_z)
            out_parts.append("z" if chunk == 1 else f"z{chunk}")
            pending_z -= chunk

    cursor = 0
    while cursor < len(bar):
        if bar[cursor].isspace():
            cursor += 1
            continue
        m = TOKEN.match(bar, cursor)
        if m is None:
            flush_z()
            out_parts.append(bar[cursor])
            has_non_rest = True
            cursor += 1
            continue
        cursor = m.end()
        if m.group("chord") is not None or m.group("key") is not None:
            flush_z()
            out_parts.append(m.group(0))
            has_non_rest = True
            continue
        dur = int(m.group("duration") or "1")
        pending_z += dur

    if not has_non_rest and pending_z > 0:
        return "Z"
    flush_z()
    return "".join(out_parts)


def silence_vocal_in_sections(text: str, empty_section_indices: set[int]) -> str:
    """Replace V: Vocal notes with clean rests and relabel vocal-only tags to `% interlude` in empty sections."""
    if not empty_section_indices:
        return text
    lines = text.splitlines()
    sec_idx = -1
    cur_voice = None
    for i in range(8, len(lines)):
        line = lines[i]
        if line.startswith("% "):
            sec_idx += 1
            if sec_idx in empty_section_indices:
                lbl = line[2:].strip().lower()
                if lbl not in ("intro", "interlude", "outro", "instrumental", "silence", "solo"):
                    lines[i] = "% interlude"
            continue
        if line.startswith("V: "):
            cur_voice = line[3:].strip()
            continue
        if line.startswith(("M:", "K:")) or cur_voice != "Vocal" or sec_idx not in empty_section_indices:
            continue

        bars = line[:-1].split("|")
        new_bars = [
            b if (not b.strip() or re.fullmatch(r"Z([0-9]+)?", b.strip())) else _merge_rests_in_bar(b)
            for b in bars
        ]
        lines[i] = "|".join(new_bars) + "|"

    out = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    parse_abc(out)
    return out


def ensure_opening_chord(text: str) -> str:
    """In chord-annotated (`full`) scores, if the opening vocal phrase has no chord symbol yet,
    insert the current `K:` tonic chord at the start of the first bar with a vocal note.

    This prevents YuE2 from drifting off-key on Line 1 right after the voice-prefix seam.
    """
    score = parse_abc(text)
    vocal = score.voices["Vocal"]
    if not vocal.notes or not vocal.chords:
        return text
    first_note_q = vocal.notes[0][0]
    first_chord_q = vocal.chords[0][0]
    if first_chord_q <= first_note_q:
        return text

    # Find which bar contains the first vocal note (or the bar right after a pickup if the pickup is near bar end)
    lines = text.splitlines()
    cur_key = lines[7][2:].strip()
    cur_voice = None
    inserted = False
    for i in range(8, len(lines)):
        line = lines[i]
        if line.startswith("% "):
            continue
        if line.startswith("V: "):
            cur_voice = line[3:].strip()
            continue
        if line.startswith("K:"):
            if cur_voice == "Vocal":
                cur_key = line[2:].strip()
            continue
        if line.startswith("M:") or cur_voice != "Vocal":
            continue

        bars = line[:-1].split("|")
        for bi, bar in enumerate(bars):
            stripped = bar.strip()
            if not stripped or re.fullmatch(r"Z([0-9]+)?", stripped):
                continue
            # Check if this bar has any pitched vocal note
            has_note = any(
                m.group("note") is not None and m.group("note") != "z"
                for m in TOKEN.finditer(bar)
            )
            if has_note:
                # Insert tonic chord at the start of this bar (and if this bar is only a short pickup
                # starting with a rest, also anchor the next bar if it has no chord!)
                if not re.search(r'"[^"]+"', bar):
                    bars[bi] = f'"{cur_key}"' + bar.lstrip()
                    inserted = True
                if bi + 1 < len(bars):
                    nxt = bars[bi + 1]
                    nxt_has_note = any(
                        m.group("note") is not None and m.group("note") != "z"
                        for m in TOKEN.finditer(nxt)
                    )
                    if nxt_has_note and not re.search(r'"[^"]+"', nxt):
                        bars[bi + 1] = f'"{cur_key}"' + nxt.lstrip()
                        inserted = True
                break
        if inserted:
            lines[i] = "|".join(bars) + "|"
            break

    if not inserted:
        return text
    out = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    parse_abc(out)
    return out

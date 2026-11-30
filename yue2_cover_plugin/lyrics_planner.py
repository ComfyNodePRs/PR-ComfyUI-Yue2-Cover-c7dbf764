"""Section-aware lyric planning, LRC alignment, style formatting, and Chinese held-note ties.

Adapted from Ornn8/yue2-cover/yue2_cover/plan.py (Apache-2.0) to seamlessly support:
1. Official ComfyUI YuE2 `[Verse]` / `[Chorus]` / `[Bridge]` / `[Outro]` tagged lyrics,
2. Timed LRC `[mm:ss.xx]` lyrics,
3. Plain untagged line-by-line lyrics,
while enforcing YuE2's strict 1-block-per-ABC-section rule (empty blocks on instrumental
sections) and tying split same-pitch line-end notes for Chinese vocals.
"""

from __future__ import annotations

from fractions import Fraction
import math
import re

from .abc_tools import TOKEN, meter_value, parse_abc, silence_vocal_in_sections

HAN = re.compile(r"[\u4e00-\u9fff]")
UNIT = re.compile(
    r"[\u4e00-\u9fff]|[\uac00-\ud7a3]|[\u3041-\u3096\u30a1-\u30fa]"
    r"[\u3041\u3043\u3045\u3047\u3049\u3083\u3085\u3087\u308e\u30a1\u30a3\u30a5\u30a7\u30a9\u30e3\u30e5\u30e7\u30ee]?\u30fc?"
    r"|[A-Za-z][A-Za-z']*"
)
KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
HANGUL = re.compile(r"[\uac00-\ud7a3]")
LATIN = re.compile(r"[A-Za-z]")
LRC_TAG_RE = re.compile(r"\[(\d{1,3}):(\d{2}(?:\.\d{1,3})?)\]")
SECTION_HEADER_RE = re.compile(r"^\s*\[([A-Za-z0-9 _-]+)\]\s*$")
BRACKET_LINE_RE = re.compile(r"^\s*\[.*\]\s*$")

DEFAULT_ARRANGEMENT = "emotional C-pop ballad"
INSTRUMENTAL_LABELS = frozenset({
    "intro", "outro", "interlude", "instrumental", "silence", "solo", "fade-out",
})


def detect_language(text_or_lines: str | list[str]) -> str:
    if isinstance(text_or_lines, str):
        lines = text_or_lines.splitlines()
    else:
        lines = list(text_or_lines)
    units = [u for line in lines for u in UNIT.findall(line) if not SECTION_HEADER_RE.match(line)]
    if not units:
        return "other"
    kana = sum(bool(KANA.match(u)) for u in units)
    hangul = sum(bool(HANGUL.match(u)) for u in units)
    han = sum(bool(HAN.match(u)) for u in units)
    latin = sum(bool(LATIN.match(u)) for u in units)
    if kana >= 0.15 * len(units):
        return "ja"
    if hangul and hangul >= max(han, latin):
        return "ko"
    if han >= 0.5 * len(units):
        return "zh"
    if latin >= 0.5 * len(units):
        return "en"
    return "other"


def format_style(style: str, language: str, bpm: int | None = None) -> str:
    """Format the user's ComfyUI style prompt, hoisting vocal/gender tags to the front for YuE2."""
    cleaned = re.sub(r"[\r\n\t]+", " ", (style or "")).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned:
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        vocal_parts = [p for p in parts if re.search(r"\b(female|male|vocal|voice|singer)\b", p, re.I)]
        other_parts = [p for p in parts if p not in vocal_parts]
        if vocal_parts and other_parts and parts[0] not in vocal_parts:
            return ", ".join(vocal_parts + other_parts)
        return cleaned
    singer = {
        "zh": "Mandarin vocal",
        "en": "English vocal",
        "ja": "Japanese vocal",
        "ko": "Korean vocal",
    }.get(language, "expressive vocal")
    tempo_part = f", {bpm} BPM" if bpm else ""
    return (
        f"{singer}, {DEFAULT_ARRANGEMENT}{tempo_part}, "
        "faithful original vocal melody and phrasing, natural studio recording"
    )


class TargetScoreTimeline:
    """Nominal bar and section timeline derived directly from a two-voice ABC score."""

    def __init__(self, abc_text: str):
        self.text = abc_text
        self.score = parse_abc(abc_text)
        self.vocal = self.score.voices["Vocal"]
        self.bars = self.vocal.bars
        spb = 60.0 / self.score.bpm
        self.downs = [float(bar[0]) * spb for bar in self.bars]

    def seconds(self, q: Fraction) -> float:
        return float(q) * 60.0 / self.score.bpm

    def sections(self) -> list[dict]:
        """Return ordered section dicts: {label, q0, q1, t0, t1, note_count, is_sung}."""
        found: list[list] = []
        voice = None
        for line in self.text.splitlines():
            if line.startswith("% "):
                found.append([line[2:].strip(), 0])
            elif line.startswith("V:"):
                voice = line.split()[1]
            elif voice == "Vocal" and found and not re.match(r"^[A-Z]:", line):
                bar_count = 0
                for b in line[:-1].split("|"):
                    b = b.strip()
                    if not b:
                        continue
                    m = re.fullmatch(r"Z([0-9]+)?", b)
                    bar_count += int(m.group(1) or "1") if m else 1
                found[-1][1] += bar_count

        out = []
        b = 0
        for label, n_bars in found:
            if n_bars <= 0:
                continue
            q0 = self.bars[b][0]
            q1 = self.bars[b + n_bars - 1][0] + self.bars[b + n_bars - 1][1]
            notes_in_sec = [nt for nt in self.vocal.notes if q0 <= nt[0] < q1]
            out.append({
                "label": label,
                "q0": q0,
                "q1": q1,
                "t0": self.seconds(q0),
                "t1": self.seconds(q1),
                "note_count": len(notes_in_sec),
                "is_sung": len(notes_in_sec) > 0 and label.lower() not in {"silence"},
            })
            b += n_bars
        if b != len(self.bars):
            raise ValueError(f"ABC section bar count mismatch ({b} != {len(self.bars)})")
        return out


def parse_lrc(text: str) -> list[tuple[float, str]]:
    """Parse `[mm:ss.xx]lyric` lines if present."""
    entries: list[tuple[float, str]] = []
    for raw in (text or "").splitlines():
        tags = LRC_TAG_RE.findall(raw)
        if not tags:
            continue
        body = LRC_TAG_RE.sub("", raw).strip()
        if not UNIT.search(body):
            continue
        for mm, ss in tags:
            t = int(mm) * 60.0 + float(ss)
            if math.isfinite(t) and t >= 0:
                entries.append((t, body))
    entries.sort(key=lambda item: item[0])
    return entries


def parse_tagged_blocks(lyrics: str) -> list[tuple[str, list[str]]] | None:
    """Parse official ComfyUI YuE2 `[Verse]` / `[Chorus]` tagged lyric blocks if headers exist."""
    blocks: list[tuple[str, list[str]]] = []
    saw_header = False
    for raw in (lyrics or "").splitlines():
        m = SECTION_HEADER_RE.match(raw)
        if m:
            saw_header = True
            blocks.append((m.group(1).strip().lower(), []))
        elif BRACKET_LINE_RE.match(raw):
            # Ignore bracketed stage directions like `[Warm acoustic guitar strumming, ...]`
            continue
        else:
            clean = re.sub(r"\s+", " ", raw).strip()
            if clean and UNIT.search(clean):
                if not blocks:
                    blocks.append(("verse", []))
                blocks[-1][1].append(clean)
    return blocks if saw_header else None


def _select_sung_section_indices(sec_list: list[dict], total_units: int) -> list[int]:
    """Choose active sung sections (`note_count > 0`), excluding 0-note interludes and trailing guitar solos."""
    sung_indices = [
        i for i, s in enumerate(sec_list)
        if s["note_count"] > 0 and s["label"].lower() not in INSTRUMENTAL_LABELS
    ]
    if not sung_indices:
        sung_indices = [i for i, s in enumerate(sec_list) if s["note_count"] > 0]
    if not sung_indices or total_units <= 0:
        return sung_indices

    # If SheetSage2 transcribed a trailing guitar/instrumental solo into `V: Vocal`,
    # total vocal notes can vastly exceed total lyric syllables. Detect a clean prefix of
    # sung sections whose cumulative notes closely match `total_units * 1.12`.
    total_notes = sum(sec_list[i]["note_count"] for i in sung_indices)
    if total_notes > total_units * 1.35 and len(sung_indices) > 1:
        best_k = None
        best_err = float("inf")
        cum = 0
        for k, sec_idx in enumerate(sung_indices, start=1):
            cum += sec_list[sec_idx]["note_count"]
            ratio = cum / total_units
            if 0.80 <= ratio <= 1.38:
                err = abs(ratio - 1.12)
                if err < best_err:
                    best_err = err
                    best_k = k
        if best_k is not None:
            return sung_indices[:best_k]

    return sung_indices


def _distribute_lines_by_notes(lines: list[str], sec_list: list[dict]) -> list[list[str]]:
    """Distribute plain lyric lines across active sung sections proportional to Vocal note counts."""
    n_sec = len(sec_list)
    result: list[list[str]] = [[] for _ in range(n_sec)]
    if not lines or not n_sec:
        return result

    line_units = [max(1, len(UNIT.findall(ln))) for ln in lines]
    total_units = sum(line_units)
    sung_indices = _select_sung_section_indices(sec_list, total_units)
    if not sung_indices:
        result[0] = list(lines)
        return result

    total_notes = sum(sec_list[i]["note_count"] for i in sung_indices)
    cursor = 0
    cum_notes = 0
    for pos, sec_idx in enumerate(sung_indices):
        if pos == len(sung_indices) - 1:
            result[sec_idx] = lines[cursor:]
            break
        cum_notes += sec_list[sec_idx]["note_count"]
        target_units = total_units * (cum_notes / total_notes)
        acc = sum(line_units[:cursor])
        while cursor < len(lines) and (
            acc + line_units[cursor] <= target_units + 0.40 * line_units[cursor]
        ):
            result[sec_idx].append(lines[cursor])
            acc += line_units[cursor]
            cursor += 1
    return result


def _assign_tagged_blocks_to_sections(
    user_blocks: list[tuple[str, list[str]]],
    sec_list: list[dict],
) -> list[list[str]]:
    """Map user `[Verse]` / `[Chorus]` blocks cleanly onto target ABC's `% label` sections.

    Never places lyrics into 0-note instrumental sections (`interlude`/`silence`/empty `outro`).
    """
    n_sec = len(sec_list)
    result: list[list[str]] = [[] for _ in range(n_sec)]
    if not user_blocks or not n_sec:
        return result

    nonempty_blocks = [blk_lines for _, blk_lines in user_blocks if blk_lines]
    if not nonempty_blocks:
        return result

    flat_lines = [ln for blk in nonempty_blocks for ln in blk]
    total_units = sum(max(1, len(UNIT.findall(ln))) for ln in flat_lines)
    sung_indices = _select_sung_section_indices(sec_list, total_units)

    # Case 1: Exact 1-to-1 match ONLY if every non-empty user block lands on a sung section
    # with a compatible syllable-to-note ratio (never into 0-note interludes).
    if len(user_blocks) == n_sec:
        ok = True
        for i, (_, blk_lines) in enumerate(user_blocks):
            if blk_lines:
                sec_notes = sec_list[i]["note_count"]
                if sec_notes <= 0:
                    ok = False
                    break
                blk_units = sum(max(1, len(UNIT.findall(ln))) for ln in blk_lines)
                ratio = blk_units / sec_notes
                if ratio < 0.35 or ratio > 2.5:
                    ok = False
                    break
        if ok:
            for i, (_, blk_lines) in enumerate(user_blocks):
                result[i] = list(blk_lines)
            return result

    # Case 2: Non-empty user blocks match the active sung sections AND proportions are compatible
    if len(nonempty_blocks) == len(sung_indices) and sung_indices:
        ratios_ok = True
        for sec_idx, blk_lines in zip(sung_indices, nonempty_blocks):
            blk_units = sum(max(1, len(UNIT.findall(ln))) for ln in blk_lines)
            ratio = blk_units / max(1, sec_list[sec_idx]["note_count"])
            if ratio < 0.35 or ratio > 2.5:
                ratios_ok = False
                break
        if ratios_ok:
            for sec_idx, blk_lines in zip(sung_indices, nonempty_blocks):
                result[sec_idx] = list(blk_lines)
            return result

    # Case 3: Section boundaries differ (e.g. user split a 64-note SheetSage2 Verse into
    # [Verse 1] + [Pre-Chorus], or Song has extra interludes/guitar solo) -> distribute by vocal notes
    return _distribute_lines_by_notes(flat_lines, sec_list)


def _assign_lrc_to_sections(
    timed: list[tuple[float, str]],
    timeline: TargetScoreTimeline,
    sec_list: list[dict],
) -> tuple[list[list[str]], list[str], list[tuple[str, int]], list[float], list[bool]]:
    """Place LRC timed lines onto target ABC's vocal notes and assign sections."""
    notes = timeline.vocal.notes
    result: list[list[str]] = [[] for _ in range(len(sec_list))]
    if not notes:
        flat = [text for _, text in timed]
        return _distribute_lines_by_notes(flat, sec_list), flat, [], [], []

    onsets = [timeline.seconds(n[0]) for n in notes]
    ends = [timeline.seconds(n[0] + n[2]) for n in notes]
    phrases = [on for k, on in enumerate(onsets) if k == 0 or on - ends[k - 1] >= 0.25]

    # Align LRC timestamps to first vocal phrase onset if shifted
    def fit_shift(shift: float) -> float:
        total = 0.0
        for t, _ in timed:
            x = t + shift
            near = min((abs(x - p) for p in phrases), default=0.4)
            total += max(0.0, 1.0 - near / 0.4)
        return total

    best_shift = max(range(-400, 401), key=lambda d: (fit_shift(d / 20.0), -abs(d))) / 20.0

    placed_lines: list[str] = []
    lyric_units: list[tuple[str, int]] = []
    unit_times: list[float] = []
    reliable: list[bool] = []

    for k, (t, text) in enumerate(timed):
        words = UNIT.findall(text)
        if not words:
            continue
        start = t + best_shift
        following = (timed[k + 1][0] + best_shift) if k + 1 < len(timed) else (ends[-1] + 1.0)
        end = min(following - 0.1, start + 1.0 * len(words) + 1.0)
        span = [on for on in onsets if start - 0.4 <= on <= end]
        at = (
            [span[j * len(span) // len(words)] for j in range(len(words))]
            if len(span) >= len(words)
            else [start + max(0.1, end - start) * j / max(1, len(words) - 1) for j in range(len(words))]
        )
        li = len(placed_lines)
        for j, (u, a) in enumerate(zip(words, at)):
            lyric_units.append((u.lower(), li))
            unit_times.append(a)
            reliable.append(j == 0)
        placed_lines.append(text)

    for li, line in enumerate(placed_lines):
        last_t = max(unit_times[i] for i, (_, l_idx) in enumerate(lyric_units) if l_idx == li) - 0.5
        sec_idx = next(
            (idx for idx, s in enumerate(sec_list) if s["t0"] <= last_t < s["t1"]),
            len(sec_list) - 1,
        )
        result[sec_idx].append(line)

    return result, placed_lines, lyric_units, unit_times, reliable


def held_tails(
    lines: list[str],
    lyric: list[tuple[str, int]],
    times: list[float],
    reliable: list[bool],
    timeline: TargetScoreTimeline,
) -> list[Fraction]:
    """Monotone syllable->note DP; ties line-final split same-pitch notes for Chinese vocals."""
    notes = timeline.vocal.notes
    if not notes or not lyric or len(notes) > 1500 or len(lyric) > 1500:
        return []
    on = [timeline.seconds(n[0]) for n in notes]
    gap = [True] + [
        notes[j][0] - (notes[j - 1][0] + notes[j - 1][2]) >= Fraction(1, 2)
        for j in range(1, len(notes))
    ]
    first: list[bool] = []
    for line in lines:
        n_u = len(UNIT.findall(line))
        if n_u > 0:
            first.extend([True] + [False] * (n_u - 1))
    n, m, r_max, inf = len(lyric), len(notes), 6, float("inf")
    if len(first) != n:
        return []

    def solve(delta: float):
        dp = [[inf] * (m + 1) for _ in range(n + 1)]
        back = [[None] * (m + 1) for _ in range(n + 1)]
        dp[0][0] = 0.0
        for i in range(n):
            t = times[i] + delta
            wt = 0.5 if reliable[i] else 0.08
            for j in range(m + 1):
                if dp[i][j] == inf:
                    continue
                if j and dp[i][j] + 3.0 < dp[i + 1][j]:
                    dp[i + 1][j], back[i + 1][j] = dp[i][j] + 3.0, (j, 0)
                if j == m:
                    continue
                cost = dp[i][j] + wt * abs(t - on[j]) + (
                    (0.0 if gap[j] else 0.8) if first[i] else (2.5 if gap[j] else 0.0)
                )
                for k in range(j + 1, min(m, j + r_max) + 1):
                    if k > j + 1:
                        if gap[k - 1]:
                            break
                        cost += 0.4 if notes[k - 1][1] == notes[k - 2][1] else 1.0
                    if cost < dp[i + 1][k]:
                        dp[i + 1][k], back[i + 1][k] = cost, (j, k - j)
        return dp[n][m], back

    cost, delta = min((solve(d / 20.0)[0], d / 20.0) for d in (-8, -4, 0, 4, 8))
    if cost == inf:
        return []
    _, back = solve(delta)
    i, j, runs = n, m, []
    while i > 0:
        pj, ln = back[i][j]
        runs.append((pj, ln))
        i, j = i - 1, pj
    runs.reverse()

    pos, ties = 0, []
    for line in lines:
        k = len(UNIT.findall(line))
        if not k:
            continue
        rr = runs[pos : pos + k]
        pos += k
        j0 = rr[0][0]
        j1 = max(a + b for a, b in rr)
        span = notes[j0:j1]
        if len(span) <= k:
            continue
        for x in range(len(span) - 1, max(0, len(span) - 3), -1):
            a, b = span[x - 1], span[x]
            if a[1] == b[1] and a[0] + a[2] == b[0]:
                ties.append(b[0])
                break
    return ties


def tie_notes(text: str, onsets: list[Fraction]) -> str:
    """Insert '-' after the Vocal note token ending where each onset in `onsets` begins."""
    if not onsets:
        return text
    score = parse_abc(text)
    notes = score.voices["Vocal"].notes
    by_start = {n[0]: n for n in notes}
    by_end = {n[0] + n[2]: n for n in notes}
    lines = text.splitlines()
    meter = meter_value(lines[2][2:])
    unit = Fraction(1, int(lines[3].split("/")[1]))
    tokens = []
    voice = None
    t = Fraction(0)
    for i, line in enumerate(lines):
        if i < 8 or line.startswith("% "):
            continue
        if line.startswith("V: "):
            voice = line[3:].strip()
            continue
        if line.startswith("M:"):
            if voice == "Vocal":
                meter = meter_value(line[2:])
            continue
        if line.startswith("K:") or voice != "Vocal":
            continue
        length, pos = Fraction(4 * meter[0], meter[1]), 0
        for bar in line[:-1].split("|"):
            start, pos = pos, pos + len(bar) + 1
            rest = re.fullmatch(r"\s*Z([0-9]+)?\s*", bar)
            if rest:
                t += length * int(rest.group(1) or "1")
                continue
            off, c = Fraction(0), 0
            while c < len(bar):
                if bar[c].isspace():
                    c += 1
                    continue
                mt = TOKEN.match(bar, c)
                c = mt.end()
                if mt.group("note") is None:
                    continue
                if mt.group("note") != "z":
                    tokens.append((i, start + mt.end("duration"), t + off, bool(mt.group("tie"))))
                off += int(mt.group("duration") or "1") * unit * 4
            t += length

    starts = [x[2] for x in tokens]
    edits = []
    for q in onsets:
        if q not in starts:
            continue
        k = starts.index(q)
        if k == 0:
            continue
        line_i, end, first_q, has_tie = tokens[k - 1]
        before = by_end.get(q)
        if before is not None and before[0] <= first_q and before[1] == by_start[q][1] and not has_tie:
            edits.append((line_i, end))

    for line_i, end in sorted(edits, reverse=True):
        lines[line_i] = lines[line_i][:end] + "-" + lines[line_i][end:]
    tied = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    parse_abc(tied)
    return tied


def build_composite_lyrics_and_ties(
    composite_abc: str,
    target_abc: str,
    boundary_quarters: Fraction,
    ref_lyrics: list[str],
    user_lyrics: str,
) -> tuple[str, str, str]:
    """Build section-aligned composite `[Section]` lyrics and apply Chinese held-tail ties.

    Returns: `(final_composite_abc, formatted_composite_lyrics, detected_language)`.
    """
    timeline = TargetScoreTimeline(target_abc)
    sec_list = timeline.sections()

    timed_lrc = parse_lrc(user_lyrics)
    tagged_blocks = parse_tagged_blocks(user_lyrics) if len(timed_lrc) < 4 else None

    ties: list[Fraction] = []
    if len(timed_lrc) >= 4:
        target_blocks, flat_lines, lyric_u, u_times, u_rel = _assign_lrc_to_sections(
            timed_lrc, timeline, sec_list
        )
        lang = detect_language(flat_lines)
        if lang == "zh" and lyric_u:
            ties = held_tails(flat_lines, lyric_u, u_times, u_rel, timeline)
    elif tagged_blocks is not None:
        target_blocks = _assign_tagged_blocks_to_sections(tagged_blocks, sec_list)
        flat_lines = [ln for blk in target_blocks for ln in blk]
        lang = detect_language(flat_lines)
    else:
        plain_lines = [
            re.sub(r"\s+", " ", ln).strip()
            for ln in (user_lyrics or "").splitlines()
            if UNIT.search(ln) and not SECTION_HEADER_RE.match(ln) and not BRACKET_LINE_RE.match(ln)
        ]
        target_blocks = _distribute_lines_by_notes(plain_lines, sec_list)
        flat_lines = plain_lines
        lang = detect_language(flat_lines)

    # Also apply Chinese held-tail line-end note ties for non-LRC lyrics using section timelines
    if not ties and lang == "zh" and flat_lines:
        syn_lines: list[str] = []
        syn_units: list[tuple[str, int]] = []
        syn_times: list[float] = []
        syn_rel: list[bool] = []
        for s_info, blk in zip(sec_list, target_blocks):
            if not blk or s_info["note_count"] <= 0:
                continue
            sec_notes = [nt for nt in timeline.vocal.notes if s_info["q0"] <= nt[0] < s_info["q1"]]
            if not sec_notes:
                continue
            t_start = timeline.seconds(sec_notes[0][0])
            t_end = timeline.seconds(sec_notes[-1][0] + sec_notes[-1][2])
            blk_units_list = [UNIT.findall(ln) for ln in blk]
            n_sec_u = sum(len(u) for u in blk_units_list)
            if n_sec_u <= 0:
                continue
            u_idx = 0
            for ln, words in zip(blk, blk_units_list):
                if not words:
                    continue
                li = len(syn_lines)
                syn_lines.append(ln)
                for w in words:
                    frac = u_idx / max(1, n_sec_u - 1)
                    syn_units.append((w.lower(), li))
                    syn_times.append(t_start + frac * max(0.1, t_end - t_start))
                    syn_rel.append(False)
                    u_idx += 1
        if syn_units:
            ties = held_tails(syn_lines, syn_units, syn_times, syn_rel, timeline)

    # Apply Chinese held-tail note ties shifted by boundary_quarters if computed
    final_abc = (
        tie_notes(composite_abc, [q + boundary_quarters for q in ties])
        if ties
        else composite_abc
    )

    # Verify composite section labels: [ref sections (verse, optional interlude)] + [target sections]
    all_labels = [ln[2:].strip() for ln in final_abc.splitlines() if ln.startswith("% ")]
    target_labels = [s["label"] for s in sec_list]
    ref_section_count = len(all_labels) - len(target_labels)
    if ref_section_count < 1 or all_labels[ref_section_count:] != target_labels:
        raise ValueError(f"Composite section label mismatch: {all_labels} vs {target_labels}")

    composite_blocks: list[list[str]] = [[] for _ in all_labels]
    composite_blocks[0] = [ln.strip() for ln in ref_lyrics if ln.strip()]
    last_nonempty_target = max((idx for idx, blk in enumerate(target_blocks) if blk), default=-1)
    empty_vocal_sections: set[int] = set()
    for idx, blk in enumerate(target_blocks):
        composite_blocks[ref_section_count + idx] = list(blk)
        # ONLY silence trailing post-song sections (e.g. guitar solo/outro mis-transcribed onto V: Vocal).
        # NEVER silence `% intro` or earlier sections, which often hold pickup notes (anacrusis) for Line 1!
        if not blk and idx > last_nonempty_target and (
            sec_list[idx]["note_count"] > 0
            or sec_list[idx]["label"].lower() not in INSTRUMENTAL_LABELS
        ):
            empty_vocal_sections.add(ref_section_count + idx)

    if empty_vocal_sections:
        final_abc = silence_vocal_in_sections(final_abc, empty_vocal_sections)
        all_labels = [ln[2:].strip() for ln in final_abc.splitlines() if ln.startswith("% ")]

    formatted_lyrics = (
        "\n\n".join(
            f"[{label.title()}]" + "".join(f"\n{ln}" for ln in blk)
            for label, blk in zip(all_labels, composite_blocks)
        )
        + "\n"
    )
    return final_abc, formatted_lyrics, lang


def build_target_only_lyrics_and_ties(
    target_abc: str,
    user_lyrics: str,
) -> tuple[str, str, str]:
    """Build section-aligned `[Section]` lyrics + Chinese held-tail ties without a voice reference prefix.

    Used when 0 timbre clips are connected (pure `style`-driven YuE2 generation).
    """
    timeline = TargetScoreTimeline(target_abc)
    sec_list = timeline.sections()

    timed_lrc = parse_lrc(user_lyrics)
    tagged_blocks = parse_tagged_blocks(user_lyrics) if len(timed_lrc) < 4 else None

    ties: list[Fraction] = []
    if len(timed_lrc) >= 4:
        target_blocks, flat_lines, lyric_u, u_times, u_rel = _assign_lrc_to_sections(
            timed_lrc, timeline, sec_list
        )
        lang = detect_language(flat_lines)
        if lang == "zh" and lyric_u:
            ties = held_tails(flat_lines, lyric_u, u_times, u_rel, timeline)
    elif tagged_blocks is not None:
        target_blocks = _assign_tagged_blocks_to_sections(tagged_blocks, sec_list)
        flat_lines = [ln for blk in target_blocks for ln in blk]
        lang = detect_language(flat_lines)
    else:
        plain_lines = [
            re.sub(r"\s+", " ", ln).strip()
            for ln in (user_lyrics or "").splitlines()
            if UNIT.search(ln) and not SECTION_HEADER_RE.match(ln) and not BRACKET_LINE_RE.match(ln)
        ]
        target_blocks = _distribute_lines_by_notes(plain_lines, sec_list)
        flat_lines = plain_lines
        lang = detect_language(flat_lines)

    if not ties and lang == "zh" and flat_lines:
        syn_lines: list[str] = []
        syn_units: list[tuple[str, int]] = []
        syn_times: list[float] = []
        syn_rel: list[bool] = []
        for s_info, blk in zip(sec_list, target_blocks):
            if not blk or s_info["note_count"] <= 0:
                continue
            sec_notes = [nt for nt in timeline.vocal.notes if s_info["q0"] <= nt[0] < s_info["q1"]]
            if not sec_notes:
                continue
            t_start = timeline.seconds(sec_notes[0][0])
            t_end = timeline.seconds(sec_notes[-1][0] + sec_notes[-1][2])
            blk_units_list = [UNIT.findall(ln) for ln in blk]
            n_sec_u = sum(len(u) for u in blk_units_list)
            if n_sec_u <= 0:
                continue
            u_idx = 0
            for ln, words in zip(blk, blk_units_list):
                if not words:
                    continue
                li = len(syn_lines)
                syn_lines.append(ln)
                for w in words:
                    frac = u_idx / max(1, n_sec_u - 1)
                    syn_units.append((w.lower(), li))
                    syn_times.append(t_start + frac * max(0.1, t_end - t_start))
                    syn_rel.append(False)
                    u_idx += 1
        if syn_units:
            ties = held_tails(syn_lines, syn_units, syn_times, syn_rel, timeline)

    final_abc = tie_notes(target_abc, ties) if ties else target_abc
    last_nonempty_target = max((idx for idx, blk in enumerate(target_blocks) if blk), default=-1)
    empty_sections = {
        idx
        for idx, blk in enumerate(target_blocks)
        if not blk
        and idx > last_nonempty_target
        and (sec_list[idx]["note_count"] > 0 or sec_list[idx]["label"].lower() not in INSTRUMENTAL_LABELS)
    }
    if empty_sections:
        final_abc = silence_vocal_in_sections(final_abc, empty_sections)

    all_labels = [ln[2:].strip() for ln in final_abc.splitlines() if ln.startswith("% ")]
    formatted_lyrics = (
        "\n\n".join(
            f"[{label.title()}]" + "".join(f"\n{ln}" for ln in blk)
            for label, blk in zip(all_labels, target_blocks)
        )
        + "\n"
    )
    return final_abc, formatted_lyrics, lang

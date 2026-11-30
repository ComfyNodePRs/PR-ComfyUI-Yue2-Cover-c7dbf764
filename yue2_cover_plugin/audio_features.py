"""Mix acoustic features (HPSS drum share, brightness, onset density) & smart multi-clip reference selection.

Adapted from Ornn8/yue2-cover/yue2_cover/features.py and plan.py (Apache-2.0).
When 2 or more singer timbre clips are connected, selects the clip whose tempo and percussive
backing density (`drums`) best match the target song.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from scipy.signal import resample_poly

logger = logging.getLogger("ComfyUI-Yue2-Cover")

RATE = 22050
N_FFT = 1024
HOP = 256
MAX_STRETCH = 1.18
READINGS = (("direct", 1.0), ("half-time", 2.0), ("double-time", 0.5))


def measure_audio_features(wav_np: np.ndarray, sample_rate: int) -> dict:
    """Measure HPSS drum share and spectral mix features from float32 `[N, C]` or `[N]` audio."""
    import librosa

    mono = wav_np.mean(axis=1).astype(np.float32) if wav_np.ndim == 2 else wav_np.astype(np.float32)
    if sample_rate != RATE:
        g = math.gcd(int(sample_rate), RATE)
        mono = resample_poly(mono, RATE // g, int(sample_rate) // g).astype(np.float32)

    if len(mono) < N_FFT:
        return {"seconds": round(len(mono) / RATE, 2), "drums": 0.25, "centroid_hz": 1000.0, "onsets_per_s": 0.0}

    mag = np.abs(librosa.stft(mono, n_fft=N_FFT, hop_length=HOP))
    power = mag ** 2
    freqs = librosa.fft_frequencies(sr=RATE, n_fft=N_FFT)
    energy = power.sum(axis=0) + 1e-12
    active = 10.0 * np.log10(energy) > 10.0 * np.log10(energy.max()) - 50.0
    if not active.any():
        active[:] = True
    mag_a = mag[:, active]
    pow_a = power[:, active]

    harm, perc = librosa.decompose.hpss(mag)
    drums = float((perc ** 2).sum() / ((harm ** 2).sum() + (perc ** 2).sum() + 1e-12))
    cent = (freqs[:, None] * mag_a).sum(axis=0) / (mag_a.sum(axis=0) + 1e-12)
    onsets = librosa.onset.onset_detect(y=mono, sr=RATE, hop_length=HOP, units="time")
    seconds = len(mono) / RATE
    return {
        "seconds": round(seconds, 2),
        "drums": round(drums, 4),
        "hf4k_db": round(float(10.0 * np.log10(max(pow_a[freqs >= 4000].sum() / (pow_a.sum() + 1e-12), 1e-12))), 2),
        "centroid_hz": round(float(np.median(cent)), 1),
        "low150_db": round(float(10.0 * np.log10(max(pow_a[freqs < 150].sum() / (pow_a.sum() + 1e-12), 1e-12))), 2),
        "onsets_per_s": round(len(onsets) / max(seconds, 1e-6), 2),
    }


def select_best_reference(
    candidates: list[dict],
    target_bpm: int,
    target_drums: float | None = None,
) -> tuple[dict, dict]:
    """Choose the best timbre reference from 1+ analyzed clips using tempo closeness & HPSS drum share.

    Priority matches Ornn8/yue2-cover:
    1. Clips whose direct tempo fits within `MAX_STRETCH` (1.18x);
    2. Else clips whose half-time or double-time tempo fits within `MAX_STRETCH`;
    3. Else clamped minimum log-stretch across all clips.
    Within the winning tier, minimizes `abs(log(target_bpm / eff_bpm)) + 0.35 * abs(clip_drums - target_drums)`.
    """
    if not candidates:
        raise ValueError("select_best_reference requires at least one candidate.")
    if len(candidates) == 1:
        return candidates[0], {"chosen_index": 0, "tier": "single", "candidates": 1}

    log_limit = math.log(MAX_STRETCH)

    def score_candidate(idx: int, ref: dict, factor: float) -> tuple[float, float, float]:
        eff_bpm = max(1.0, float(ref["true_bpm"]) * factor)
        tempo_dist = abs(math.log(target_bpm / eff_bpm))
        drum_dist = 0.0
        if target_drums is not None and "drums" in ref:
            drum_dist = abs(float(ref["drums"]) - float(target_drums))
        # Blend tempo stretch (primary) and drum backing similarity (secondary)
        return (tempo_dist + 0.35 * drum_dist, tempo_dist, drum_dist)

    # Tier 1: direct reading within MAX_STRETCH
    direct_ok = [
        (score_candidate(i, c, 1.0), i, c, "direct")
        for i, c in enumerate(candidates)
        if abs(math.log(target_bpm / max(1.0, float(c["true_bpm"])))) <= log_limit
    ]
    if direct_ok:
        best = min(direct_ok, key=lambda item: item[0])
        chosen_idx, chosen, tier = best[1], best[2], best[3]
    else:
        # Tier 2: half-time / double-time within MAX_STRETCH
        scaled_ok = []
        for i, c in enumerate(candidates):
            for name, factor in READINGS[1:]:
                if abs(math.log(target_bpm / max(1.0, float(c["true_bpm"]) * factor))) <= log_limit:
                    scaled_ok.append((score_candidate(i, c, factor), i, c, name))
        if scaled_ok:
            best = min(scaled_ok, key=lambda item: item[0])
            chosen_idx, chosen, tier = best[1], best[2], best[3]
        else:
            # Tier 3: clamped fallback
            all_opts = [
                (score_candidate(i, c, factor), i, c, f"{name}+clamped")
                for i, c in enumerate(candidates)
                for name, factor in READINGS
            ]
            best = min(all_opts, key=lambda item: item[0])
            chosen_idx, chosen, tier = best[1], best[2], best[3]

    report = {
        "chosen_index": chosen_idx,
        "tier": tier,
        "candidates": len(candidates),
        "chosen_bpm": chosen.get("true_bpm"),
        "chosen_drums": chosen.get("drums"),
        "target_bpm": target_bpm,
        "target_drums": target_drums,
    }
    logger.info(
        "Smart timbre selector picked clip #%d of %d (tier=%s, ref_bpm=%.1f vs target_bpm=%d, ref_drums=%s vs target_drums=%s).",
        chosen_idx + 1,
        len(candidates),
        tier,
        float(chosen.get("true_bpm", 0.0)),
        target_bpm,
        chosen.get("drums"),
        target_drums,
    )
    return chosen, report

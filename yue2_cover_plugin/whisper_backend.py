"""Unified HuggingFace Transformers Whisper backend using standard `ComfyUI/models/whisper/` directories.

Defaults to `ComfyUI/models/whisper/whisper-large-v3-turbo` (standard HuggingFace `openai/whisper-large-v3-turbo`
safetensors format) so weights are shared seamlessly with all other ComfyUI Whisper nodes without requiring
a duplicate `.pt` checkpoint.
"""

from __future__ import annotations

import logging
from math import gcd
import os
from pathlib import Path
import re

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

from .downloader import get_checkpoints_dir

logger = logging.getLogger("ComfyUI-Yue2-Cover")

DEFAULT_WHISPER_REPO = "openai/whisper-large-v3-turbo"
DEFAULT_WHISPER_DIRNAME = "whisper-large-v3-turbo"
ZH_PROMPT = "以下是一首中文歌曲的歌词。"

_MODEL_PRIORITY = (
    "large-v3-turbo",
    "turbo",
    "large-v3",
    "large-v2",
    "large",
    "medium",
    "small",
    "base",
    "tiny",
)


def get_whisper_models_dir(checkpoints_dir: str | Path | None = None) -> Path:
    """Resolve `<ComfyUI>/models/whisper` directory."""
    try:
        import folder_paths
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            p = Path(models_dir) / "whisper"
            p.mkdir(parents=True, exist_ok=True)
            return p
    except Exception:
        pass
    ckpt_dir = get_checkpoints_dir(checkpoints_dir)
    p = ckpt_dir.parent / "whisper"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _is_valid_hf_whisper_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not (path / "config.json").is_file():
        return False
    return (
        (path / "model.safetensors").is_file()
        or (path / "model.safetensors.index.json").is_file()
        or (path / "pytorch_model.bin").is_file()
    )


def resolve_hf_whisper_dir(checkpoints_dir: str | Path | None = None, auto_download: bool = True) -> Path:
    """Find an existing HuggingFace Whisper directory under `ComfyUI/models/whisper/` or download `whisper-large-v3-turbo`."""
    override = os.environ.get("YUE2_COVER_WHISPER", "").strip()
    if override:
        ov_path = Path(override)
        if _is_valid_hf_whisper_dir(ov_path):
            return ov_path

    whisper_root = get_whisper_models_dir(checkpoints_dir)
    preferred = whisper_root / DEFAULT_WHISPER_DIRNAME
    if _is_valid_hf_whisper_dir(preferred):
        return preferred

    # Reuse any other HuggingFace Whisper model already placed under ComfyUI/models/whisper/
    existing = [d for d in sorted(whisper_root.iterdir()) if _is_valid_hf_whisper_dir(d)]
    if existing:
        def _rank(d: Path) -> int:
            low = d.name.lower()
            for idx, key in enumerate(_MODEL_PRIORITY):
                if key in low:
                    return idx
            return len(_MODEL_PRIORITY)

        chosen = min(existing, key=_rank)
        logger.info("Reusing existing HuggingFace Whisper model: %s", chosen)
        return chosen

    if not auto_download:
        raise FileNotFoundError(f"No HuggingFace Whisper model found in {whisper_root}")

    logger.info("Downloading %s into %s ...", DEFAULT_WHISPER_REPO, preferred)
    from huggingface_hub import snapshot_download

    preferred.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=DEFAULT_WHISPER_REPO,
        local_dir=str(preferred),
        allow_patterns=["*.json", "*.txt", "*.safetensors"],
    )
    if not _is_valid_hf_whisper_dir(preferred):
        raise RuntimeError(f"Downloaded Whisper directory is incomplete: {preferred}")
    return preferred


def load_audio_16k_mono(wav_path: str | Path) -> np.ndarray:
    wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1).astype(np.float32)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32)
    return mono


def _detect_language_hf(model, processor, audio_16k: np.ndarray, device: torch.device, dtype: torch.dtype, start_sec: float = 0.0) -> str:
    s0 = max(0, int(start_sec * 16000))
    clip = audio_16k[s0 : s0 + 30 * 16000]
    if len(clip) < 1600:
        clip = audio_16k[: 30 * 16000]
    inputs = processor(clip, sampling_rate=16000, return_tensors="pt")
    feats = inputs.input_features.to(device=device, dtype=dtype)
    try:
        lang_ids = model.detect_language(feats)
        tok = processor.tokenizer.decode([int(lang_ids[0])]).strip()
        m = re.search(r"<\|([a-z]{2,3})\|>", tok)
        if m:
            return m.group(1)
    except Exception:
        pass
    return "zh"


def _chunks_to_segments(chunks: list[dict], offset_sec: float = 0.0, word_level: bool = False) -> list[dict]:
    if not chunks:
        return []
    if not word_level:
        segs = []
        for ch in chunks:
            txt = (ch.get("text") or "").strip()
            ts = ch.get("timestamp") or (0.0, 0.0)
            s = float(ts[0] or 0.0) + offset_sec
            e = float(ts[1] if ts[1] is not None else s + 0.5) + offset_sec
            if txt:
                segs.append({"start": round(s, 3), "end": round(e, 3), "text": txt, "words": [{"w": txt, "s": round(s, 3), "e": round(e, 3)}]})
        return segs

    # Group word chunks into sentence/phrase segments separated by >=0.8s pauses or punctuation
    segs: list[dict] = []
    cur_words: list[dict] = []
    cur_text: list[str] = []
    for ch in chunks:
        wtxt = (ch.get("text") or "")
        if not wtxt.strip():
            continue
        ts = ch.get("timestamp") or (0.0, 0.0)
        ws = float(ts[0] or 0.0) + offset_sec
        we = float(ts[1] if ts[1] is not None else ws + 0.2) + offset_sec
        if cur_words and (ws - cur_words[-1]["e"] >= 0.8 or len(cur_words) >= 24):
            segs.append({
                "start": round(cur_words[0]["s"], 3),
                "end": round(cur_words[-1]["e"], 3),
                "text": "".join(cur_text).strip(),
                "words": list(cur_words),
            })
            cur_words.clear()
            cur_text.clear()
        cur_words.append({"w": wtxt, "s": round(ws, 3), "e": round(we, 3)})
        cur_text.append(wtxt)
        if re.search(r"[，。,.!?！？]\s*$", wtxt):
            segs.append({
                "start": round(cur_words[0]["s"], 3),
                "end": round(cur_words[-1]["e"], 3),
                "text": "".join(cur_text).strip(),
                "words": list(cur_words),
            })
            cur_words.clear()
            cur_text.clear()
    if cur_words:
        segs.append({
            "start": round(cur_words[0]["s"], 3),
            "end": round(cur_words[-1]["e"], 3),
            "text": "".join(cur_text).strip(),
            "words": list(cur_words),
        })
    return segs


@torch.inference_mode()
def transcribe_audio_hf(
    wav_path: str | Path,
    language_hint: str = "",
    checkpoints_dir: str | Path | None = None,
    word_timestamps: bool = False,
    clip_spans: list[list[float]] | None = None,
    detect_window_start: float = 0.0,
) -> tuple[str, list[dict]]:
    """Transcribe audio with HuggingFace Transformers Whisper from `ComfyUI/models/whisper/`."""
    import comfy.model_management
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    model_dir = resolve_hf_whisper_dir(checkpoints_dir=checkpoints_dir, auto_download=True)
    dev = comfy.model_management.get_torch_device()
    is_cuda = dev.type == "cuda"
    if is_cuda:
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
    dtype = torch.float16 if is_cuda else torch.float32

    logger.info("Loading HuggingFace Whisper from %s (%s) ...", model_dir, dev)
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(model_dir),
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(dev)
    model.eval()

    try:
        audio_16k = load_audio_16k_mono(wav_path)
        lang = (
            language_hint
            if language_hint in ("zh", "en", "ja", "ko")
            else _detect_language_hf(model, processor, audio_16k, dev, dtype, start_sec=detect_window_start)
        )

        asr_pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            batch_size=1,
            dtype=dtype,
            device=dev,
        )

        gen_kwargs: dict = {
            "language": lang,
            "task": "transcribe",
            "temperature": 0.0,
            "condition_on_prev_tokens": False,
        }
        if lang == "zh":
            try:
                gen_kwargs["prompt_ids"] = processor.get_prompt_ids(ZH_PROMPT, return_tensors="pt").to(dev)
            except Exception:
                pass

        ts_mode = "word" if word_timestamps else True
        all_segments: list[dict] = []
        if clip_spans:
            for a, b in clip_spans:
                s0 = max(0, int(a * 16000))
                s1 = min(len(audio_16k), int(b * 16000))
                if s1 - s0 < 1600:
                    continue
                out = asr_pipe(audio_16k[s0:s1], return_timestamps=ts_mode, generate_kwargs=gen_kwargs)
                all_segments.extend(_chunks_to_segments(out.get("chunks") or [], offset_sec=a, word_level=word_timestamps))
        else:
            out = asr_pipe(audio_16k, return_timestamps=ts_mode, generate_kwargs=gen_kwargs)
            all_segments = _chunks_to_segments(out.get("chunks") or [], offset_sec=0.0, word_level=word_timestamps)

        return lang, all_segments
    finally:
        del model
        del processor
        if is_cuda:
            torch.cuda.empty_cache()

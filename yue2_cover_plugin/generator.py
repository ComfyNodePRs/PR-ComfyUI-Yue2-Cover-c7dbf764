"""Native ComfyUI Forced-Prefix YuE2 AR + Joint-v9 NAR LoRA + Seam-Trimmed Audio Synthesis.

Executes Ornn8/yue2-cover's `prefix_sampling.py` + `run_cover.py` + `nar.py` + `trim_seam`
natively on ComfyUI's built-in `YuE2TEModel`, `YuE2` Flow model, `KSampler`, and `AudioOobleckVAE`.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import secrets

import numpy as np
import torch

from .downloader import ensure_model, resolve_yue2_checkpoint

logger = logging.getLogger("ComfyUI-Yue2-Cover")

# Seam trimming constants from Ornn8/yue2-cover/yue2_cover/job.py
SEAM_WINDOW = 15.0
SEAM_QUIET_DB = -60.0
SEAM_QUIET_SECONDS = 0.4
SEAM_FADE = 0.03

_CACHED_CHECKPOINT = {"path": None, "bundle": None}
_CACHED_LORA_SD = {"path": None, "sd": None}


def load_yue2_bundle(ckpt_name: str, checkpoints_dir: str | Path | None = None):
    """Load and cache `(model, clip, vae)` from `ComfyUI/models/checkpoints`."""
    import comfy.sd
    import folder_paths

    ckpt_path = resolve_yue2_checkpoint(ckpt_name, checkpoints_dir)
    if _CACHED_CHECKPOINT["path"] == str(ckpt_path) and _CACHED_CHECKPOINT["bundle"] is not None:
        return _CACHED_CHECKPOINT["bundle"]

    logger.info("Loading YuE2 checkpoint: %s ...", ckpt_path)
    out = comfy.sd.load_checkpoint_guess_config(
        str(ckpt_path),
        output_vae=True,
        output_clip=True,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
    )
    bundle = (out[0], out[1], out[2])
    _CACHED_CHECKPOINT["path"] = str(ckpt_path)
    _CACHED_CHECKPOINT["bundle"] = bundle
    return bundle


def apply_nar_v9_lora(model, checkpoints_dir: str | Path | None = None, strength: float = 1.0):
    """Apply `nar_lora_joint_v9_comfyui.safetensors` non-destructively to YuE2's NAR `MODEL`."""
    import comfy.model_management
    import comfy.sd
    import comfy.utils

    if comfy.model_management.get_torch_device().type == "cpu":
        # Pre-dequantize ConvRot INT8 Linear layers once to BF16 on CPU to avoid per-step requantization
        import comfy.quant_ops as qops
        with torch.inference_mode():
            deq_count = 0
            for m in model.model.diffusion_model.modules():
                w = getattr(m, "weight", None)
                if "Linear" in type(m).__name__ and isinstance(w, qops.QuantizedTensor):
                    m.weight = torch.nn.Parameter(w.dequantize().to(torch.bfloat16), requires_grad=False)
                    m.layout_type = None
                    deq_count += 1
            model.model.manual_cast_dtype = torch.bfloat16
            if deq_count:
                logger.info("Pre-dequantized %d YuE2 NAR Linear layers to CPU BF16.", deq_count)

    if strength == 0.0:
        return model

    lora_path = ensure_model("nar_lora_v9_comfyui", checkpoints_dir)
    if _CACHED_LORA_SD["path"] != str(lora_path) or _CACHED_LORA_SD["sd"] is None:
        _CACHED_LORA_SD["sd"] = comfy.utils.load_torch_file(str(lora_path), safe_load=True)
        _CACHED_LORA_SD["path"] = str(lora_path)

    model_lora, _ = comfy.sd.load_lora_for_models(
        model, None, _CACHED_LORA_SD["sd"], strength_model=strength, strength_clip=0.0
    )
    return model_lora


def seam_start(audio: np.ndarray, rate: int) -> int | None:
    """Find frame index after any dead-air stretch (>=0.4s below -60 dB) in first 15s after prefix cut."""
    frame = int(rate * 0.05)
    if frame <= 0 or len(audio) < frame * 2:
        return None
    frames = min(len(audio), int(SEAM_WINDOW * rate)) // frame
    run = 0
    start = None
    for i in range(frames):
        part = audio[i * frame : (i + 1) * frame]
        rms = max(1e-6, float(np.sqrt(np.mean(part ** 2))))
        if 20.0 * np.log10(rms) < SEAM_QUIET_DB:
            run += 1
            continue
        if run * 0.05 >= SEAM_QUIET_SECONDS:
            start = i
        run = 0
    return None if start is None else max(0, start * frame - frame)


def cut_prefix_and_trim_seam(
    audio_dict: dict,
    reference_seconds: float,
    enable_trim_seam: bool = True,
) -> tuple[dict, float]:
    """Slice off the voice-prompt prefix at `reference_seconds` and trim leading dead air."""
    waveform = audio_dict["waveform"]  # [B, C, N]
    sr = int(audio_dict["sample_rate"])
    cut_samples = min(waveform.shape[-1] - 1, max(0, round(reference_seconds * sr)))
    sliced = waveform[..., cut_samples:]  # [B, C, N_song]

    trimmed_sec = 0.0
    if enable_trim_seam and sliced.shape[-1] > int(sr * 0.5):
        arr = sliced[0].detach().float().cpu().numpy().T  # [N_song, C]
        begin = seam_start(arr, sr)
        if begin is not None and begin < len(arr) - int(sr * 0.5):
            kept = arr[begin:].copy()
            fade = min(len(kept), int(SEAM_FADE * sr))
            if fade > 1:
                kept[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
            sliced = torch.from_numpy(kept.T)[None].to(dtype=waveform.dtype)
            trimmed_sec = begin / sr

    return {"waveform": sliced.cpu(), "sample_rate": sr}, trimmed_sec


@torch.inference_mode()
def _sample_semantic_after_forced_prefix(
    te_model,
    prefix: list[int],
    forced: list[int],
    seed: int,
    remaining_tokens: int,
    dtype: torch.dtype,
    negative: list[int] | None = None,
    cfg_scale: float = 1.0,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 100,
    repetition_penalty: float = 1.2,
    penalty_window: int = 50,
    min_new_tokens: int = 0,
) -> tuple[list[int], bool]:
    """Sample new semantic tokens from `YuE2TEModel` with `forced` prefilled into both KV caches."""
    import comfy.model_management
    import comfy.model_prefetch
    import comfy.utils
    from comfy.text_encoders.llama import FixedKV, rope_matrix
    from comfy.text_encoders.yue2 import EOD, MUSIC_END, distribution

    pos_prefill = list(prefix) + list(forced)
    neg_prefill = (list(negative) + list(forced)) if (cfg_scale != 1.0 and negative is not None) else None
    prefixes = [pos_prefill] if cfg_scale == 1.0 else [pos_prefill, neg_prefill]
    prefix_length = max(map(len, prefixes))
    if prefix_length + remaining_tokens > te_model.config.max_position_embeddings:
        raise ValueError("Composite prompt + forced voice prefix + song budget exceeds 24,576 token context.")

    device = te_model.execution_device
    rng_device = device if torch.device(device).type != "mps" else "cpu"
    generator = torch.Generator(device=rng_device).manual_seed(int(seed) & 0x7FFFFFFF)

    logits, cache, mask = te_model._prefill(prefixes, prefix_length + remaining_tokens, dtype)
    fixed_kv = isinstance(cache[0], FixedKV)
    positions = torch.tensor([[len(p)] for p in prefixes], device=device, dtype=torch.long)
    decode_buffers = (
        torch.empty((len(prefixes), 1, te_model.config.hidden_size), device=device, dtype=dtype),
        rope_matrix(te_model.model.compute_freqs_cis(positions, device)),
    )

    new_history: list[int] = []
    progress = comfy.utils.ProgressBar(remaining_tokens)

    # Pre-seed the repetition penalty window with the tail of `forced` exactly as prefix_sampling.py does
    recent = torch.full((1, penalty_window), EOD, device=device, dtype=torch.long)
    tail = forced[-penalty_window:]
    if tail:
        recent[0, : len(tail)] = torch.tensor(tail, device=device, dtype=torch.long)
    recent_offset = len(tail)

    tokens_buf = torch.empty((remaining_tokens,), device=device, dtype=torch.long)
    step_index = torch.zeros((), device=device, dtype=torch.long)

    def head():
        guided = logits if cfg_scale == 1.0 else logits[1:] + cfg_scale * (logits[:1] - logits[1:])
        scores = distribution(
            guided,
            recent,
            step,
            "semantic",
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            min_tokens=min_new_tokens,
            legacy_off=False,
        )
        if temperature == 0:
            next_id = scores.argmax(-1, keepdim=True)
        else:
            probabilities = scores.softmax(-1).to(rng_device)
            next_id = torch.multinomial(probabilities, 1, generator=generator).to(device)
        tokens_buf.index_copy_(0, step_index.view(1), next_id.view(1))
        recent.scatter_(1, ((step_index + recent_offset) % penalty_window).view(1, 1), next_id)
        step_index.add_(1)
        decode_buffers[0].copy_(te_model.model.embed_tokens(next_id.expand(len(prefixes), 1), out_dtype=dtype))

    try:
        for step in comfy.utils.model_trange(remaining_tokens, desc="YuE2 voice-cover AR sampling", unit="token"):
            comfy.model_management.throw_exception_if_processing_interrupted()
            if fixed_kv:
                comfy.model_prefetch.malloc_graph_begin(device)
            head_queue = comfy.model_prefetch.make_prefetch_queue(
                [te_model.model.embed_tokens],
                device,
                {"prefetch_dynamic_vbars": te_model.model.prefetch_dynamic_vbars},
            )
            comfy.model_prefetch.prefetch_queue_pop(
                head_queue,
                device,
                te_model.model.embed_tokens,
                dtype,
                core=head,
                enable_graph=(step >= min_new_tokens),
                generator=generator,
                malloc_scope="head",
            )
            comfy.model_prefetch.prefetch_queue_pop(head_queue, device, None, malloc_scope="head")
            progress.update_absolute(step + 1)
            output = te_model.model(
                None,
                embeds=decode_buffers[0],
                past_key_values=cache,
                dtype=dtype,
                position_ids=positions,
                attention_mask=mask[:, : prefix_length + step + 1] if mask is not None and not fixed_kv else None,
                decode_buffers=decode_buffers,
            )
            logits.copy_(te_model.model.lm_head(output[0][:, -1]))
            cache = output[2]
            del output
            if fixed_kv:
                comfy.model_prefetch.malloc_graph_end()
            positions.add_(1)
            if (step + 1) % 16 == 0 or step + 1 == remaining_tokens:
                for tok in tokens_buf[len(new_history) : step + 1].tolist():
                    if tok == MUSIC_END:
                        return new_history, False
                    new_history.append(tok)
    finally:
        comfy.model_prefetch.cleanup_prefetch_queues()

    return new_history, True


@torch.inference_mode()
def generate_voice_cover_conditioning(
    clip,
    style: str,
    composite_lyrics: str,
    composite_abc: str,
    cot_mode: str,
    semantic_prefix_codes: np.ndarray,
    target_seconds: float,
    composite_seconds: float,
    seed: int,
    max_retries: int = 3,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 100,
    repetition_penalty: float = 1.2,
    cfg_scale: float = 1.0,
) -> tuple[list, float, dict]:
    """Run Forced-Prefix AR with Ornn8/yue2-cover's multi-seed early-stop retry and return ComfyUI CONDITIONING."""
    import comfy.model_management
    from comfy.text_encoders.yue2 import ABC_END, ABC_START, CODEC_OFFSET, FRAMES_PER_SECOND, MUSIC_START

    forced = [int(c) + CODEC_OFFSET for c in semantic_prefix_codes.tolist()]
    requested_total_frames = max(
        len(forced) + 25,
        math.ceil(composite_seconds * FRAMES_PER_SECOND * 1.12),
    )

    tokens = clip.tokenize(
        style,
        lyrics=composite_lyrics,
        cot=cot_mode,
        seed=seed,
        abc=composite_abc,
        max_tokens=requested_total_frames,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        cfg_scale=cfg_scale,
    )

    clip.cond_stage_model.reset_clip_options()
    clip.load_model(tokens)
    device = clip.patcher.load_device
    clip.cond_stage_model.set_clip_options({"execution_device": device})
    te_model = clip.cond_stage_model
    if torch.device(device).type == "cpu":
        # On CPU, pre-dequantize ConvRot INT8 Linear layers once to BF16 (33x faster AR token generation)
        import comfy.quant_ops as qops
        deq_count = 0
        for m in te_model.modules():
            w = getattr(m, "weight", None)
            if "Linear" in type(m).__name__ and isinstance(w, qops.QuantizedTensor):
                m.weight = torch.nn.Parameter(w.dequantize().to(torch.bfloat16), requires_grad=False)
                m.layout_type = None
                deq_count += 1
        if deq_count:
            logger.info("Pre-dequantized %d YuE2 AR Linear layers to CPU BF16.", deq_count)
        dtype = torch.bfloat16
    else:
        dtype = torch.bfloat16 if comfy.model_management.should_use_bf16(device) else torch.float32

    abc_ids = tokens["abc_ids"]
    prefix = tokens["prefix"] + abc_ids + [ABC_END, MUSIC_START]
    negative = tokens["negative"] + [ABC_START] + abc_ids + [ABC_END, MUSIC_START]

    context_limit = te_model.config.max_position_embeddings
    max_total_tokens = min(requested_total_frames, context_limit - max(len(prefix), len(negative)) - 4)
    remaining_tokens = max_total_tokens - len(forced)
    if remaining_tokens < 25:
        raise ValueError(
            "Composite prompt + voice reference leaves fewer than 1s of context for target song; "
            "use a shorter voice reference clip or shorter score."
        )

    min_song_seconds = min(target_seconds * 0.5, max(2.0, min(10.0, target_seconds * 0.8)))
    min_new_frames = min(remaining_tokens - 1, max(1, math.ceil(min_song_seconds * FRAMES_PER_SECOND)))

    # Build deterministic seed schedule from user seed + fresh retries
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    seeds = [int(seed) & 0x7FFFFFFF] + [
        int(rng.integers(1, 2**31 - 1)) for _ in range(max(0, int(max_retries) - 1))
    ]

    early_stops = []
    chosen_new_tokens: list[int] | None = None
    chosen_truncated = False
    chosen_seed = seeds[0]

    with comfy.model_management.cuda_device_context(device):
        for attempt_idx, cur_seed in enumerate(seeds):
            is_last_fallback = (attempt_idx == len(seeds) - 1 and len(early_stops) > 0)
            # Follow Ornn8/yue2-cover on normal attempts; on final retry after early stops, guard MUSIC_END up to min_new_frames
            guard_min = min_new_frames if is_last_fallback else 0
            new_tokens, truncated = _sample_semantic_after_forced_prefix(
                te_model=te_model,
                prefix=prefix,
                forced=forced,
                seed=cur_seed,
                remaining_tokens=remaining_tokens,
                dtype=dtype,
                negative=negative,
                cfg_scale=cfg_scale,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                penalty_window=50,
                min_new_tokens=guard_min,
            )
            if not truncated and len(new_tokens) < min_new_frames and attempt_idx < len(seeds) - 1:
                early_stops.append({
                    "attempt": attempt_idx + 1,
                    "seed": cur_seed,
                    "new_frames": len(new_tokens),
                    "new_seconds": round(len(new_tokens) / FRAMES_PER_SECOND, 2),
                })
                logger.warning(
                    "YuE2 early stop after voice prefix (seed=%d, %.2fs < %.2fs); retrying with fresh seed ...",
                    cur_seed,
                    len(new_tokens) / FRAMES_PER_SECOND,
                    min_new_frames / FRAMES_PER_SECOND,
                )
                continue
            chosen_new_tokens = new_tokens
            chosen_truncated = truncated
            chosen_seed = cur_seed
            break

        assert chosen_new_tokens is not None
        full_semantic = forced + chosen_new_tokens
        cond_tensor, chunks = te_model._acoustic_conditioning(prefix, full_semantic, dtype)

    meta = {
        "yue2_chunks": chunks,
        "yue2_abc_ids": abc_ids,
        "yue2_frames": len(full_semantic),
        "yue2_truncated": chosen_truncated,
        "pooled_output": None,
    }
    conditioning = [[cond_tensor, meta]]
    total_seconds = len(full_semantic) / FRAMES_PER_SECOND
    receipt = {
        "chosen_seed": chosen_seed,
        "forced_frames": len(forced),
        "new_frames": len(chosen_new_tokens),
        "total_frames": len(full_semantic),
        "early_stops": early_stops,
    }
    return conditioning, total_seconds, receipt


@torch.inference_mode()
def generate_style_only_conditioning(
    clip,
    style: str,
    target_lyrics: str,
    target_abc: str,
    cot_mode: str,
    target_seconds: float,
    seed: int,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 100,
    repetition_penalty: float = 1.2,
    cfg_scale: float = 1.0,
) -> tuple[list, float, dict]:
    """Run standard YuE2 AR conditioning without a forced voice prefix (pure `style`-driven mode)."""
    from comfy.text_encoders.yue2 import FRAMES_PER_SECOND

    requested_frames = max(50, math.ceil(target_seconds * FRAMES_PER_SECOND * 1.12))
    tokens = clip.tokenize(
        style,
        lyrics=target_lyrics,
        cot=cot_mode,
        seed=int(seed) & 0x7FFFFFFF,
        abc=target_abc,
        max_tokens=requested_frames,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        cfg_scale=cfg_scale,
    )
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    meta = conditioning[0][1]
    total_frames = int(meta.get("yue2_frames", requested_frames))
    total_seconds = total_frames / FRAMES_PER_SECOND
    receipt = {
        "chosen_seed": int(seed) & 0x7FFFFFFF,
        "forced_frames": 0,
        "new_frames": total_frames,
        "total_frames": total_frames,
        "early_stops": [],
    }
    return conditioning, total_seconds, receipt


def synthesize_audio_from_conditioning(
    model,
    vae,
    conditioning: list,
    total_seconds: float,
    seed: int,
    steps: int = 32,
    cfg: float = 1.0,
    sampler_name: str = "dpm_2",
    scheduler: str = "sgm_uniform",
    checkpoints_dir: str | Path | None = None,
    apply_v9_nar_lora: bool = True,
) -> dict:
    """Apply Joint-v9 NAR LoRA, run ComfyUI flow-matching KSampler, and decode via YuE2 Audio VAE."""
    import comfy.model_management
    from comfy.text_encoders.yue2 import FRAMES_PER_SECOND
    from comfy_extras.nodes_audio import vae_decode_audio
    import nodes

    nar_model = apply_nar_v9_lora(model, checkpoints_dir=checkpoints_dir) if apply_v9_nar_lora else model

    # Zeroed negative conditioning matching official Music Cover (YuE2) workflow
    negative = []
    for t in conditioning:
        d = t[1].copy()
        negative.append([torch.zeros_like(t[0]), d])

    frames = max(1, round(total_seconds * FRAMES_PER_SECOND))
    latent_tensor = torch.zeros(
        (1, 64, frames),
        device=comfy.model_management.intermediate_device(),
        dtype=comfy.model_management.intermediate_dtype(),
    )
    latent = {"samples": latent_tensor, "type": "audio", "downscale_ratio_temporal": 1920}

    sampled = nodes.common_ksampler(
        model=nar_model,
        seed=int(seed) & 0xFFFFFFFFFFFFFFFF,
        steps=int(steps),
        cfg=float(cfg),
        sampler_name=sampler_name,
        scheduler=scheduler,
        positive=conditioning,
        negative=negative,
        latent=latent,
        denoise=1.0,
    )[0]

    return vae_decode_audio(vae, sampled)

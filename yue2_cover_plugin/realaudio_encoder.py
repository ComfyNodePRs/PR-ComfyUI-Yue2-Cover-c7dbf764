"""Encode aligned singer reference audio into raw YuE2 semantic codec tokens [0, 32768).

Uses MERT-v2-FullSong layer-20 features (25 Hz, per-track instance-normalized) +
the community Joint-v9 Transformer tokenizer head (`tokenizer_head_joint_v9.safetensors`),
following Ornn8/yue2-cover/yue2_cover/encode_impl.py verbatim while supporting both
CUDA GPUs and ComfyUI CPU mode seamlessly without requiring `trust_remote_code`.
"""

from __future__ import annotations

from math import gcd
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 32768
WIN = 512
D = 512
L = 8
H = 8


class JointV9TokenizerHead(nn.Module):
    """Exact 8-layer TransformerEncoder head from Mothersuperior realaudio-tokenizer-v4."""

    def __init__(self, din: int = 1024):
        super().__init__()
        self.inp = nn.Linear(din, D)
        self.pos = nn.Parameter(torch.zeros(1, WIN, D))
        layer = nn.TransformerEncoderLayer(
            D, H, 4 * D, dropout=0.1, batch_first=True, norm_first=True, activation="gelu"
        )
        self.enc = nn.TransformerEncoder(layer, L)
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(self.enc(self.inp(x) + self.pos[:, : x.shape[1]])))


def instnorm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-5)


@torch.inference_mode()
def predict_codes(head: JointV9TokenizerHead, x: np.ndarray, device: torch.device) -> np.ndarray:
    """Sliding 512-frame window prediction with 256-frame stride and interior overlap trimming."""
    t_len = len(x)
    out = np.zeros(t_len, dtype=np.int64)
    starts = list(range(0, max(1, t_len - WIN + 1), WIN // 2))
    if starts[-1] + WIN < t_len:
        starts.append(max(0, t_len - WIN))

    use_autocast = device.type == "cuda"
    for s0 in starts:
        xw = x[s0 : s0 + WIN]
        n = len(xw)
        if n < WIN:
            xw = np.pad(xw, ((0, WIN - n), (0, 0)))
        tensor_in = torch.from_numpy(xw[None]).to(device=device, dtype=torch.float32)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
            pred = head(tensor_in)[0, :n].float().argmax(dim=-1).cpu().numpy()
        lo = s0 + (0 if s0 == 0 else WIN // 4)
        hi = s0 + n - (0 if s0 + n >= t_len else WIN // 4)
        out[lo:hi] = pred[lo - s0 : hi - s0]
    return out.astype(np.int32)


def validate_codes(codes: np.ndarray, expected_frames: int) -> None:
    if (
        codes.ndim != 1
        or codes.dtype != np.int32
        or len(codes) != expected_frames
        or not len(codes)
        or int(codes.min()) < 0
        or int(codes.max()) >= VOCAB
    ):
        raise ValueError(
            f"Invalid semantic prefix codes: shape={codes.shape}, dtype={codes.dtype}, expected={expected_frames}"
        )


def _load_mert_l20_model(mert_safetensors: Path, device: torch.device, dtype: torch.dtype):
    """Load MERT-v2-FullSong up to layer 20 (21 Conformer blocks) using ComfyUI's native MERT2."""
    import comfy.ops
    import comfy.utils
    from comfy.audio_encoders.mert2 import MERT2

    sd = comfy.utils.load_torch_file(str(mert_safetensors), safe_load=True)
    # Only layers 0..20 are needed for hidden_states[20]
    filtered_sd = {
        k: v for k, v in sd.items()
        if not any(k.startswith(f"layers.{idx}.") for idx in (21, 22, 23))
    }
    del sd
    mert = MERT2(layers=21, device="cpu", dtype=dtype, operations=comfy.ops.manual_cast)
    # Keep MelFrontend buffers in float32 exactly as upstream MERT2MelFrontend._apply does
    mert.load_state_dict(filtered_sd, strict=False)
    for buf_name, buf in mert.feature_extractor.named_buffers():
        buf.data = buf.data.float()
    mert.eval()
    mert.to(device)
    for buf_name, buf in mert.feature_extractor.named_buffers():
        buf.data = buf.data.to(device=device, dtype=torch.float32)
    return mert


@torch.inference_mode()
def extract_mert_l20_features(
    mono24: np.ndarray,
    expected_frames: int,
    mert_safetensors: Path,
    device: torch.device,
) -> np.ndarray:
    """Extract MERT-v2-FullSong layer-20 representations resampled to exact 25 Hz frames."""
    import comfy.model_management
    from comfy.ldm.modules.attention import attention_pytorch, optimized_attention_for_device
    import gc

    if device.type == "cuda":
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()

    chunk_samples = 24000 * 30
    chunks = [mono24[s : s + chunk_samples] for s in range(0, len(mono24), chunk_samples)]
    chunks = [c for c in chunks if len(c) >= 24000]
    if not chunks:
        raise ValueError("Reference audio must be at least 1.0 second long.")
    full = [c for c in chunks if len(c) == chunk_samples]
    tail = [c for c in chunks if len(c) < chunk_samples]

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    # Keep weights in float32 and run Conformer blocks under bf16 autocast to match upstream m-a-p/MERT-v2-FullSong exactly
    mert = _load_mert_l20_model(mert_safetensors, device=device, dtype=torch.float32)
    try:
        feats = []
        attention = attention_pytorch if device.type == "cpu" else optimized_attention_for_device(device)
        for group in ([full] if full else []) + [[c] for c in tail]:
            wav = torch.from_numpy(np.stack(group, axis=0)).to(device=device, dtype=torch.float32)
            # MelFrontend runs in FP32 without autocast
            mel = mert.feature_extractor(wav)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                x = mert.subsampling_module(mel)
                positions = mert.position_embeddings(x)
                for layer in mert.layers:
                    x = layer(x, positions, attention)
            feats.append(x.float().reshape(-1, 1024).cpu())
    finally:
        del mert
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    h_cat = torch.cat(feats, dim=0).float()
    interp = F.interpolate(h_cat.T[None], size=expected_frames, mode="linear", align_corners=False)[0].T
    features = interp.half().float().numpy()
    if features.shape != (expected_frames, 1024) or not np.isfinite(features).all():
        raise ValueError(f"Invalid MERT L20 features shape={features.shape}")
    return features


@torch.inference_mode()
def encode_audio_to_semantic_tokens(
    audio_48k: np.ndarray,
    sample_rate: int,
    expected_frames: int,
    mert_safetensors: Path,
    head_safetensors: Path,
    device: torch.device,
) -> np.ndarray:
    """Full real-audio -> raw int32 YuE2 semantic codec tokens pipeline."""
    import comfy.utils

    if audio_48k.ndim == 1:
        mono = audio_48k.astype(np.float32)
    else:
        # [samples, channels]
        mono = audio_48k.mean(axis=-1).astype(np.float32)

    factor = gcd(int(sample_rate), 24000)
    mono24 = (
        mono
        if sample_rate == 24000
        else resample_poly(mono, 24000 // factor, int(sample_rate) // factor).astype(np.float32)
    )
    frames = int(round(len(mono24) / 24000 * 25))
    if frames != expected_frames:
        raise ValueError(f"Aligned reference frame count {frames} != expected {expected_frames}")
    remainder = len(mono24) % (24000 * 30)
    if 0 < remainder < 24000 and len(mono24) > 24000 * 30:
        raise ValueError("Reference duration falls in (30n, 30n+1)s MERT tail window.")

    features = extract_mert_l20_features(mono24, expected_frames, mert_safetensors, device=device)

    head_sd = comfy.utils.load_torch_file(str(head_safetensors), safe_load=True)
    head = JointV9TokenizerHead(1024)
    head.load_state_dict(head_sd, strict=True)
    head.to(device=device).eval()
    try:
        codes = predict_codes(head, instnorm(features), device=device)
    finally:
        del head
        if device.type == "cuda":
            torch.cuda.empty_cache()

    validate_codes(codes, expected_frames)
    return codes

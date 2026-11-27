"""Automatic model manager & downloader targeting ComfyUI/models/checkpoints by default.

All required weights for voice-preserving YuE2 covers default to downloading into
ComfyUI's `checkpoints` directory (`<ComfyUI>/models/checkpoints`), while also
checking `<ComfyUI>/models/audio_encoders` and `<ComfyUI>/models/loras` if the user
already placed official YuE2 / SheetSage2 models there.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import shutil
import socket
import subprocess
import urllib.request

logger = logging.getLogger("ComfyUI-Yue2-Cover")

# Pinned model registry (URLs, target paths relative to ComfyUI/models/checkpoints, expected SHA256 where pinned)
MODEL_SPECS = {
    "yue2_int8": {
        "filename": "yue2_3b_int8_convrot.safetensors",
        "subdir": "",
        "url": "https://huggingface.co/Comfy-Org/YuE2/resolve/main/checkpoints/yue2_3b_int8_convrot.safetensors",
        "sha256": None,
        "description": "YuE2 3B INT8-ConvRot checkpoint (AR + NAR + VAE)",
    },
    "yue2_bf16": {
        "filename": "yue2_3b_bf16.safetensors",
        "subdir": "",
        "url": "https://huggingface.co/Comfy-Org/YuE2/resolve/main/checkpoints/yue2_3b_bf16.safetensors",
        "sha256": None,
        "description": "YuE2 3B BF16 checkpoint (AR + NAR + VAE)",
    },
    "sheetsage2": {
        "filename": "sheetsage2_bf16.safetensors",
        "subdir": "",
        "url": "https://huggingface.co/Comfy-Org/YuE2/resolve/main/audio_encoders/sheetsage2_bf16.safetensors",
        "sha256": None,
        "description": "SheetSage2 BF16 audio-to-ABC transcriber",
    },
    "mert_v2": {
        "filename": "mert_v2_fullsong.safetensors",
        "subdir": "yue2_cover",
        "url": "https://huggingface.co/m-a-p/MERT-v2-FullSong/resolve/d8ba1c745e733b3908ce6ad16ebeb17ac7600a42/model.safetensors",
        "sha256": "e6dd2ab187d6dd62b6521cd7d8f932e237acf0c5757745a7232082e28391350d",
        "description": "MERT-v2-FullSong audio backbone for voice semantic encoding",
    },
    "tokenizer_head_v9": {
        "filename": "tokenizer_head_joint_v9.safetensors",
        "subdir": "yue2_cover",
        "url": "https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4/resolve/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/tokenizer_head_joint_v9.safetensors",
        "sha256": "06440f25605c6c12c4e517ef033d7b70b8d9e961b3b06aa3848b1f8028fd7eb8",
        "description": "YuE2 Joint-v9 Real-Audio Semantic Tokenizer Head",
    },
    "nar_lora_v9_comfyui": {
        "filename": "nar_lora_joint_v9_comfyui.safetensors",
        "subdir": "yue2_cover",
        "url": "https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4/resolve/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/nar_lora_joint_v9_comfyui.safetensors",
        "sha256": None,
        "description": "YuE2 Joint-v9 NAR LoRA (ComfyUI native layout)",
    },
}


def get_checkpoints_dir(override_dir: str | Path | None = None) -> Path:
    """Resolve ComfyUI's primary checkpoints folder (`<ComfyUI>/models/checkpoints`)."""
    if override_dir:
        p = Path(override_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    env_dir = os.environ.get("YUE2_COVER_CHECKPOINTS_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    try:
        import folder_paths
        paths = folder_paths.get_folder_paths("checkpoints")
        if paths:
            p = Path(paths[0])
            p.mkdir(parents=True, exist_ok=True)
            return p
    except Exception:
        pass
    fallback = Path("/app/comfyui/models/checkpoints")
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def get_whisper_cache_dir(override_dir: str | Path | None = None) -> Path:
    """Store Whisper weights inside ComfyUI/models/checkpoints/yue2_cover as well."""
    d = get_checkpoints_dir(override_dir) / "yue2_cover"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _resolve_hf_mirror(url: str) -> str:
    endpoint = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if endpoint and url.startswith("https://huggingface.co/"):
        return endpoint + url[len("https://huggingface.co"):]
    return url


def _download_with_curl(url: str, dest_part: Path) -> bool:
    """Use curl with IPv4 fallback and resume support if curl is installed."""
    curl_bin = shutil.which("curl")
    if not curl_bin:
        return False
    cmd = [
        curl_bin, "-4", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
        "-C", "-", "-o", str(dest_part), url,
    ]
    proc = subprocess.run(cmd, check=False)
    return proc.returncode == 0 and dest_part.exists() and dest_part.stat().st_size > 0


def _download_with_requests_ipv4(url: str, dest_part: Path) -> None:
    """Pure-Python streaming download with IPv4 fallback and ComfyUI progress bar."""
    import requests
    import urllib3.util.connection as urllib3_conn

    orig_allowed_gai = urllib3_conn.allowed_gai_family
    try:
        # Prefer IPv4 when containers lack IPv6 egress routes
        urllib3_conn.allowed_gai_family = lambda: socket.AF_INET
        existing = dest_part.stat().st_size if dest_part.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        with requests.get(url, stream=True, headers=headers, timeout=60, allow_redirects=True) as resp:
            if resp.status_code == 416:
                return
            if existing > 0 and resp.status_code == 200:
                existing = 0
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length", 0)) + existing
            mode = "ab" if existing > 0 else "wb"
            pbar = None
            try:
                import comfy.utils
                if total > 0:
                    pbar = comfy.utils.ProgressBar(100)
            except Exception:
                pbar = None
            written = existing
            last_pct = -1
            with dest_part.open(mode) as f:
                for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    written += len(chunk)
                    if pbar is not None and total > 0:
                        pct = min(100, int(written * 100 / total))
                        if pct > last_pct:
                            pbar.update_absolute(pct)
                            last_pct = pct
    finally:
        urllib3_conn.allowed_gai_family = orig_allowed_gai


def download_file(url: str, dest: Path, expected_sha256: str | None = None, description: str = "") -> Path:
    """Download `url` atomically to `dest`, verifying `expected_sha256` if set."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_sha256 is None or sha256_file(dest) == expected_sha256:
            return dest
        logger.warning("SHA256 mismatch on existing %s; re-downloading.", dest)
        dest.unlink(missing_ok=True)

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    resolved_url = _resolve_hf_mirror(url)
    logger.info("Downloading %s -> %s ...", description or dest.name, dest)

    try:
        _download_with_requests_ipv4(resolved_url, part)
    except Exception as exc:
        logger.warning("Python HTTP download hit %s; falling back to curl -4 ...", exc)
        if not _download_with_curl(resolved_url, part):
            raise RuntimeError(f"Failed to download {resolved_url} -> {dest}: {exc}") from exc

    if expected_sha256 is not None:
        actual = sha256_file(part)
        if actual != expected_sha256:
            part.unlink(missing_ok=True)
            raise ValueError(f"SHA256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}")

    os.replace(part, dest)
    logger.info("Downloaded %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


def ensure_model(key: str, checkpoints_dir: str | Path | None = None) -> Path:
    """Locate or auto-download a registered model into `ComfyUI/models/checkpoints`."""
    spec = MODEL_SPECS[key]
    ckpt_root = get_checkpoints_dir(checkpoints_dir)
    target_dir = ckpt_root / spec["subdir"] if spec["subdir"] else ckpt_root
    target_path = target_dir / spec["filename"]

    # Also check alternate standard ComfyUI folders if already placed there by the user
    candidates = [target_path, ckpt_root / spec["filename"]]
    try:
        import folder_paths
        for folder_type in ("checkpoints", "audio_encoders", "loras"):
            try:
                found = folder_paths.get_full_path(folder_type, spec["filename"])
                if found:
                    candidates.insert(0, Path(found))
            except Exception:
                pass
    except Exception:
        pass

    for cand in candidates:
        if cand.exists() and cand.stat().st_size > 0:
            if spec["sha256"] is None or sha256_file(cand) == spec["sha256"]:
                # For SheetSage2, if downloaded in checkpoints/, link into audio_encoders/ for official node convenience
                if key == "sheetsage2":
                    _link_sheetsage_for_official_node(cand)
                return cand

    out = download_file(spec["url"], target_path, expected_sha256=spec["sha256"], description=spec["description"])
    if key == "sheetsage2":
        _link_sheetsage_for_official_node(out)
    return out


def _link_sheetsage_for_official_node(sheetsage_path: Path) -> None:
    """Create a convenience symlink in models/audio_encoders so official Load Audio Encoder sees it too."""
    try:
        import folder_paths
        ae_dirs = folder_paths.get_folder_paths("audio_encoders")
        if ae_dirs:
            link_path = Path(ae_dirs[0]) / sheetsage_path.name
            if not link_path.exists():
                link_path.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(sheetsage_path.resolve(), link_path)
    except Exception:
        pass


def resolve_yue2_checkpoint(ckpt_name: str, checkpoints_dir: str | Path | None = None) -> Path:
    """Resolve an existing YuE2 checkpoint or auto-download the default one to ComfyUI/models/checkpoints."""
    ckpt_root = get_checkpoints_dir(checkpoints_dir)
    clean_name = (ckpt_name or "").replace(" (auto-download)", "").strip()
    if not clean_name or clean_name == "auto":
        clean_name = MODEL_SPECS["yue2_int8"]["filename"]

    # Check folder_paths first
    try:
        import folder_paths
        found = folder_paths.get_full_path("checkpoints", clean_name)
        if found and Path(found).exists():
            return Path(found)
    except Exception:
        pass

    direct = ckpt_root / clean_name
    if direct.exists() and direct.stat().st_size > 0:
        return direct

    if clean_name == MODEL_SPECS["yue2_bf16"]["filename"]:
        return ensure_model("yue2_bf16", ckpt_root)
    if clean_name == MODEL_SPECS["yue2_int8"]["filename"]:
        return ensure_model("yue2_int8", ckpt_root)

    raise FileNotFoundError(f"YuE2 checkpoint {clean_name!r} not found in {ckpt_root}")

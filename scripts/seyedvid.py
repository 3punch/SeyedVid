#!/usr/bin/env python3
"""SeyedVid: 24/7 CPU video worker for GitHub Actions.

Pipeline:
  GitHub Issue (label `video`)
    -> Wan 2.1 T2V 1.3B (4-step distilled GGUF, lightx2v) via stable-diffusion.cpp
       (requests use Wan-safe chunks by default; the worker persists them across runs)
    -> MusicGen soundtrack WAV (optional, SEYED_AUDIO=1) via torch + transformers
    -> AVI + WAV -> ffmpeg -> MP4
    -> GitHub Release asset + issue comment

Subcommands:
  models         download sd-cli + model files into .seyedvid/
  audio-setup    install the MusicGen venv and download the audio model
  generate       run one prompt -> MP4
  bench          measure a real clip timing on this runner and write a summary
  worker         24/7 queue worker (GitHub Issues queue + self-chaining workflow)
  dispatch-next  queue the next worker run via workflow_dispatch
  telegram       check the Telegram bot and queue new messages once
  backoff        sleep before a failed job hands over to the queued next run

Only the Python standard library, curl, unzip and ffmpeg are required. Audio needs
torch and transformers in a private venv under .seyedvid/audio/venv (installed on demand).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = Path(os.environ.get("SEYED_CACHE_DIR", ROOT / ".seyedvid"))
SDCPP_DIR = CACHE_DIR / "sd-cpp"
MODELS_DIR = CACHE_DIR / "models"
OUT_DIR = Path(os.environ.get("SEYED_OUT_DIR", ROOT / "out"))
AUDIO_DIR = CACHE_DIR / "audio"
AUDIO_VENV = AUDIO_DIR / "venv"
AUDIO_HF_HOME = AUDIO_DIR / "hf"
AUDIO_SCRIPT = ROOT / "scripts" / "seyedvid_audio.py"
DEFAULT_AUDIO_MODEL = "facebook/musicgen-small"
# Wan 2.1 is most reliable at 81 frames (about 5 seconds at 16 fps). Longer
# requests are stitched from safe chunks by default; see split_video_frames().
WAN_MAX_FRAMES = 81
# SeyedVid is a long-video worker: requests are raised to at least ten minutes
# unless a caller explicitly lowers SEYED_MIN_SECONDS for a benchmark.
MIN_SECONDS_DEFAULT = 600.0
MAX_SECONDS_DEFAULT = 600.0
DEFAULT_SECONDS_DEFAULT = MIN_SECONDS_DEFAULT
RESUMABLE_VERSION = 1

API_BASE = "https://api.github.com"
UPLOADS_BASE = "https://uploads.github.com"
REPO = os.environ.get("GITHUB_REPOSITORY", "")
TOKEN = os.environ.get("GITHUB_TOKEN", "")
WORKFLOW_FILE = os.environ.get("SEYED_WORKFLOW_FILE", "video-worker.yml")

DEFAULT_PROMPT = (
    "A red fox runs across a snowy meadow, camera tracks alongside, "
    "soft morning light, cinematic, highly detailed"
)

# Wan 2.1 T2V 1.3B, 4-step distilled and converted to ComfyUI/GGUF by the community
# from lightx2v/Wan2.1-T2V-1.3B-Distill-Models. The tensor names are identical to
# the calcuis/wan-1.3b-gguf file that stable-diffusion.cpp documents for Wan 2.1 1.3B.
MODELS = {
    "wan": {
        "url": "https://huggingface.co/anonymous1436778242134213535654/Wan2.1-T2V-1.3B-Distill-Comfy/resolve/main/GGUF/wan2.1-t2v-1.3b-4step-distill-Q8_0.gguf",
        "filename": "wan2.1-t2v-1.3b-4step-distill-Q8_0.gguf",
        "size": 1535768800,
    },
    "t5": {
        "url": "https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q5_K_M.gguf",
        "filename": "umt5-xxl-encoder-Q5_K_M.gguf",
        "size": 4145878880,
    },
    "vae": {
        "url": "https://huggingface.co/off-grid-ai/Video-Companions-GGUF/resolve/main/wan_2.1_vae.safetensors",
        "filename": "wan_2.1_vae.safetensors",
        "size": 253815318,
    },
    "tae": {
        "url": "https://github.com/madebyollin/taehv/raw/main/safetensors/taew2_1.safetensors",
        "filename": "taew2_1.safetensors",
        "size": 22642902,
    },
}

LABELS = {
    "video": ("5319e7", "Prompt queue for the SeyedVid video worker"),
    "processing": ("fbca04", "The worker is generating this video now"),
    "done": ("0e8a16", "Video generated"),
    "failed": ("d93f3f", "Generation failed; remove 'failed', add 'video' to retry"),
    "telegram": ("0088cc", "Request came from the Telegram bot"),
}

TIMING_RE = re.compile(r"([A-Za-z0-9_ .-]+?)\s+completed(?:, taking|\s+in)\s+([0-9.]+)s")


def log(msg: str) -> None:
    print(f"[seyedvid] {msg}", flush=True)


def quiet_call(fn, *args, **kwargs):
    """Run a cleanup/publishing helper without letting network errors kill the worker."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - best effort cleanup
        log(f"warning: {getattr(fn, '__name__', fn)} failed: {exc!r}")
        return None


# --------------------------------------------------------------------------- #
# HTTP (GitHub API + downloads)
# --------------------------------------------------------------------------- #

def _gh(method, path, *, data=None, raw=None, content_type=None, accept=None,
        pass_statuses=(200, 201, 204), timeout=60):
    url = path if path.startswith("http") else API_BASE + path
    headers = {
        "Accept": accept or "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "seyedvid-worker",
    }
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"
    body = raw
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif raw is not None:
        headers["Content-Type"] = content_type or "application/octet-stream"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, payload = resp.status, resp.read()
    except urllib.error.HTTPError as err:
        status, payload = err.code, err.read()
    except urllib.error.URLError as err:
        raise RuntimeError(f"request failed: {method} {url}: {err}") from err
    if status not in pass_statuses:
        raise RuntimeError(f"GitHub API {method} {url} -> HTTP {status}: {payload[:400]!r}")
    return status, payload


def _gh_json(method, path, **kwargs):
    _, payload = _gh(method, path, **kwargs)
    if not payload:
        return None
    return json.loads(payload)


def _download(url: str, dest: Path, size: int | None = None) -> Path:
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    log(f"downloading {dest.name}" + (f" ({size / 1e9:.2f} GB)" if size else ""))
    for attempt in (1, 2):
        cmd = [
            "curl", "-L", "--fail", "--silent", "--show-error",
            "--retry", "5", "--retry-delay", "5", "-C", "-",
            "-o", str(part), url,
        ]
        res = subprocess.run(cmd)
        if res.returncode == 0 and part.exists():
            break
        part.unlink(missing_ok=True)
        if attempt == 2:
            raise RuntimeError(f"download failed: {url}")
    actual = part.stat().st_size
    if size is not None and actual != size:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"size mismatch for {dest.name}: got {actual}, expected {size}")
    part.replace(dest)
    return dest


def ensure_sdcpp() -> Path:
    """Return the sd-cli binary path, downloading the latest Linux CPU release if needed."""
    existing = sorted(SDCPP_DIR.rglob("sd-cli"))
    if existing:
        return existing[0]
    SDCPP_DIR.mkdir(parents=True, exist_ok=True)
    tag = os.environ.get("SEYED_SDCPP_TAG", "").strip()
    if tag:
        api = f"/repos/leejet/stable-diffusion.cpp/releases/tags/{tag}"
    else:
        api = "/repos/leejet/stable-diffusion.cpp/releases/latest"
    data = _gh_json("GET", api, pass_statuses=(200,))
    asset = None
    for candidate in data.get("assets", []):
        name = candidate["name"]
        if ("bin-Linux" in name and name.endswith("x86_64.zip")
                and not any(skip in name.lower() for skip in ("rocm", "vulkan", "cuda"))):
            asset = candidate
            break
    if asset is None:
        names = ", ".join(a["name"] for a in data.get("assets", []))
        raise RuntimeError(f"no Linux CPU asset in sd.cpp release {data.get('tag_name')}: {names}")
    zip_path = CACHE_DIR / "sd-cpp.zip"
    _download(asset["browser_download_url"], zip_path, asset.get("size"))
    log(f"extracting {asset['name']}")
    subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(SDCPP_DIR)], check=True)
    zip_path.unlink(missing_ok=True)
    found = sorted(SDCPP_DIR.rglob("sd-cli"))
    if not found:
        raise RuntimeError("sd-cli not found in the release archive")
    cli = found[0]
    cli.chmod(cli.stat().st_mode | 0o111)
    log(f"sd.cpp ready: {cli}")
    return cli


def ensure_models() -> dict[str, Path]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, spec in MODELS.items():
        paths[key] = _download(spec["url"], MODELS_DIR / spec["filename"], spec["size"])
    return paths


# --------------------------------------------------------------------------- #
# Generation (stable-diffusion.cpp + ffmpeg)
# --------------------------------------------------------------------------- #

class GenerationTimeout(RuntimeError):
    pass


def parse_timings(log_text: str) -> dict[str, float]:
    timings: dict[str, float] = {}
    for match in TIMING_RE.finditer(log_text):
        name = " ".join(match.group(1).split())
        # Log lines look like "[INFO ] stable-diffusion.cpp:123 - sampling completed, ...".
        name = name.rsplit(" - ", 1)[-1].strip()
        timings[name] = float(match.group(2))
    return timings


def env_str(name: str, default: str) -> str:
    """Read an env var, treating an empty value as unset (workflow inputs on push)."""
    value = os.environ.get(name, "").strip()
    return value or default


_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def normalize_digits(text: str) -> str:
    """Convert Persian/Arabic-Indic digits to ASCII digits."""
    return (text or "").translate(_DIGITS)


def seconds_to_frames(seconds: float, fps: int = 16) -> int:
    """Nearest 4n+1 frame count for a duration (Wan needs 4n+1 frames)."""
    return max(5, 4 * int(round(float(seconds) * fps / 4)) + 1)


def long_video_chunks_enabled() -> bool:
    """Whether requests above one Wan window should be generated as chunks."""
    return env_str("SEYED_CHUNK_LONG", "1").lower() in ("1", "true", "yes", "on")


def resumable_long_enabled() -> bool:
    """Whether the worker should persist long-video chunks between Actions runs."""
    return env_str("SEYED_RESUMABLE_LONG", "1").lower() in ("1", "true", "yes", "on")


def should_resume_long(cfg: dict) -> bool:
    return (
        int(cfg.get("frames", 0)) > WAN_MAX_FRAMES
        and long_video_chunks_enabled()
        and resumable_long_enabled()
    )


def split_video_frames(frames: int, max_frames: int = WAN_MAX_FRAMES) -> tuple[list[int], int]:
    """Split a Wan frame count into valid, independent generation windows.

    Wan requires ``4n+1`` frames.  If the requested video needs more than
    ``max_frames``, each chunk is kept in that safe range and the small number
    of extra frames produced by the chunk boundaries is trimmed during the
    final ffmpeg encode.  The second return value is that trim count.

    For example, 161 frames becomes ``[81, 81]`` with one frame trimmed, while
    129 frames becomes ``[65, 65]`` with one frame trimmed.
    """
    frames = int(frames)
    max_frames = int(max_frames)
    if frames < 5 or (frames - 1) % 4:
        raise ValueError(f"frames must be 4n+1 with a minimum of 5, got {frames}")
    if max_frames < 5 or (max_frames - 1) % 4:
        raise ValueError(f"max_frames must be 4n+1 with a minimum of 5, got {max_frames}")
    if frames <= max_frames:
        return [frames], 0

    # Write every chunk as 4*k+1.  The requested frame count is 4*n+1;
    # distributing n latent units over the chunks makes their sum exceed the
    # requested count by exactly (number_of_chunks - 1) frames.
    latent_units = (frames - 1) // 4
    max_units = (max_frames - 1) // 4
    count = (latent_units + max_units - 1) // max_units
    base, extra = divmod(latent_units, count)
    if base < 1 or base > max_units:
        raise ValueError(f"cannot split {frames} frames into chunks of at most {max_frames}")
    units = [base + (1 if index < extra else 0) for index in range(count)]
    if any(unit < 1 or unit > max_units for unit in units):
        raise ValueError(f"cannot split {frames} frames into chunks of at most {max_frames}")
    chunks = [4 * unit + 1 for unit in units]
    return chunks, sum(chunks) - frames


def min_seconds() -> float:
    """Minimum accepted duration; the worker defaults to ten minutes."""
    return float(env_str("SEYED_MIN_SECONDS", str(MIN_SECONDS_DEFAULT)))


def max_seconds() -> float:
    return float(env_str("SEYED_MAX_SECONDS", str(MAX_SECONDS_DEFAULT)))


def duration_bounds() -> tuple[float, float]:
    bottom, top = min_seconds(), max_seconds()
    if bottom < 1:
        raise ValueError("SEYED_MIN_SECONDS must be at least 1 second")
    if bottom > top:
        raise ValueError("SEYED_MIN_SECONDS cannot exceed SEYED_MAX_SECONDS")
    return bottom, top


def default_seconds() -> float:
    """Default to ten minutes, bounded by the configured duration range."""
    bottom, top = duration_bounds()
    return min(top, max(DEFAULT_SECONDS_DEFAULT, bottom))


def clamp_seconds(seconds: float) -> tuple[float, str | None]:
    """Clamp a request to the configured long-video duration range."""
    value = float(seconds)
    bottom, top = duration_bounds()
    if value < bottom:
        return bottom, f"مدت به {bottom:g} ثانیه محدود شد (کمینه)."
    if value > top:
        return top, f"مدت به {top:g} ثانیه محدود شد (بیشینه)."
    return value, None


def enforce_duration_bounds(cfg: dict) -> dict:
    """Clamp frame-based settings to the configured duration range.

    This is used at user-facing configuration boundaries. The low-level
    single-window generator remains available for Wan chunk workers and benches.
    """
    bottom, top = duration_bounds()
    fps = int(cfg["fps"])
    minimum_frames = seconds_to_frames(bottom, fps)
    maximum_frames = seconds_to_frames(top, fps)
    frames = int(cfg["frames"])
    note = None
    if frames < minimum_frames:
        frames = minimum_frames
        note = f"مدت به {bottom:g} ثانیه محدود شد (کمینه)."
    elif frames > maximum_frames:
        frames = maximum_frames
        note = f"مدت به {top:g} ثانیه محدود شد (بیشینه)."
    if note:
        existing = cfg.get("seconds_note")
        cfg["seconds_note"] = f"{existing} {note}" if existing and existing != note else note
    cfg["frames"] = frames
    cfg["seconds"] = round((frames - 1) / fps, 2)
    return cfg


def audio_enabled() -> bool:
    return env_str("SEYED_AUDIO", "0").lower() in ("1", "true", "yes", "on")


def audio_model_name() -> str:
    return env_str("SEYED_AUDIO_MODEL", DEFAULT_AUDIO_MODEL)


def audio_minutes() -> float:
    return float(env_str("SEYED_AUDIO_MINUTES", "10"))


def estimate_clip_minutes(frames: int, base_minutes: float, with_audio: bool) -> float:
    """Clip time grows with the frame count; 49 frames is the measured base."""
    minutes = base_minutes * frames / 49.0
    if with_audio:
        minutes += audio_minutes()
    return minutes


def settings_from_env() -> dict:
    decoder = env_str("SEYED_DECODER", "tae").lower()
    if decoder not in ("tae", "vae"):
        raise ValueError(f"SEYED_DECODER must be tae or vae, not {decoder!r}")
    fps = int(env_str("SEYED_FPS", "16"))
    raw_seconds = env_str("SEYED_SECONDS", "")
    raw_frames = env_str("SEYED_FRAMES", "")
    seconds_note = None
    if raw_seconds:
        seconds, seconds_note = clamp_seconds(float(raw_seconds))
        frames = seconds_to_frames(seconds, fps)
    elif raw_frames:
        frames = int(raw_frames)
    else:
        seconds, seconds_note = clamp_seconds(default_seconds())
        frames = seconds_to_frames(seconds, fps)
    if frames < 5 or (frames - 1) % 4 != 0:
        raise ValueError(f"frames must be 4n+1 with a minimum of 5, got {frames}")
    cfg = {
        "prompt": env_str("SEYED_PROMPT", DEFAULT_PROMPT),
        "seed": int(env_str("SEYED_SEED", "42")),
        "frames": frames,
        "seconds": round((frames - 1) / fps, 2),
        "steps": int(env_str("SEYED_STEPS", "4")),
        "width": int(env_str("SEYED_WIDTH", "832")),
        "height": int(env_str("SEYED_HEIGHT", "480")),
        "fps": fps,
        "decoder": decoder,
        "audio": audio_enabled(),
        "seconds_note": seconds_note,
    }
    return enforce_duration_bounds(cfg)


def _merge_generation_args(cfg: dict, args) -> dict:
    """Overlay CLI arguments on env settings; --seconds wins over --frames."""
    for key in ("prompt", "seed", "frames", "steps", "width", "height", "fps", "decoder"):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    seconds = getattr(args, "seconds", None)
    if seconds is not None:
        clamped, seconds_note = clamp_seconds(seconds)
        cfg["frames"] = seconds_to_frames(clamped, cfg["fps"])
        cfg["seconds_note"] = seconds_note
    cfg["seconds"] = round((cfg["frames"] - 1) / cfg["fps"], 2)
    return enforce_duration_bounds(cfg)


def build_command(sd_cli: Path, paths: dict[str, Path], cfg: dict, avi: Path) -> list[str]:
    cmd = [
        str(sd_cli), "-M", "vid_gen",
        "--diffusion-model", str(paths["wan"]),
        "--t5xxl", str(paths["t5"]),
        "-p", cfg["prompt"],
        "--cfg-scale", "1.0",
        "--steps", str(cfg["steps"]),
        "--sampling-method", "euler",
        "--scheduler", "simple",
        "--flow-shift", "7.0",
        "-W", str(cfg["width"]),
        "-H", str(cfg["height"]),
        "--video-frames", str(cfg["frames"]),
        "--fps", str(cfg["fps"]),
        "--seed", str(cfg["seed"]),
        "--rng", "cpu",
        "-o", str(avi),
        "-v",
    ]
    if cfg["decoder"] == "tae":
        cmd += ["--taesd", str(paths["tae"])]
    else:
        cmd += ["--vae", str(paths["vae"]), "--vae-tiling"]
    extra = os.environ.get("SEYED_EXTRA_ARGS", "").strip()
    if extra:
        cmd += shlex.split(extra)
    return cmd


def _audio_python() -> Path:
    return AUDIO_VENV / "bin" / "python"


def audio_prompt(prompt: str) -> str:
    prefix = env_str("SEYED_AUDIO_PROMPT_PREFIX", "Ambient soundtrack and sound effects for this scene:")
    return f"{prefix} {prompt}"


def _audio_env() -> dict:
    env = os.environ.copy()
    env["HF_HOME"] = str(AUDIO_HF_HOME)
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))
    return env


def _audio_model_cached(model: str) -> bool:
    return (AUDIO_HF_HOME / "hub" / ("models--" + model.replace("/", "--"))).exists()


def _run_audio(args: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(_audio_python()), str(AUDIO_SCRIPT), *args],
        capture_output=True, text=True, env=_audio_env(), timeout=timeout,
    )


def ensure_audio_env() -> None:
    """Create or repair the private venv with CPU torch and transformers."""
    py = _audio_python()
    if py.exists():
        probe = subprocess.run([str(py), "-c", "import torch, transformers"], capture_output=True)
        if probe.returncode == 0:
            return
        log("audio venv is incomplete; rebuilding")
        shutil.rmtree(AUDIO_VENV, ignore_errors=True)
    log("installing audio venv (torch CPU + transformers)")
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "venv", str(AUDIO_VENV)], check=True)
    pip = str(AUDIO_VENV / "bin" / "pip")
    base = [pip, "install", "-q", "--disable-pip-version-check", "--no-input"]
    subprocess.run(base + ["--index-url", "https://download.pytorch.org/whl/cpu", "torch"], check=True)
    subprocess.run(base + ["transformers"], check=True)


def ensure_audio_ready() -> None:
    """Make the venv and the audio model available. Raises on failure."""
    ensure_audio_env()
    model = audio_model_name()
    if _audio_model_cached(model):
        return
    AUDIO_HF_HOME.mkdir(parents=True, exist_ok=True)
    res = _run_audio(["prepare", "--model", model])
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()[-600:]
        raise RuntimeError(f"audio model download failed: {detail}")
    log("audio model ready")


def synthesize_audio(
    prompt: str, seconds: float, output_wav: Path, seed: int | None = None,
    timeout: float | None = 1200,
) -> dict:
    """Generate a soundtrack WAV for the clip (MusicGen). Raises on failure.

    ``timeout`` is configurable because a multi-minute soundtrack can need more
    (or less) time than the default.  A timeout is still an audio
    failure; the caller can retain the video chunks and retry later.
    """
    if not _audio_python().exists() or not _audio_model_cached(audio_model_name()):
        ensure_audio_ready()
    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    # A little extra so the ffmpeg fade-out lands inside the audio.  Do not
    # cap this at 16 seconds: long-video requests need a matching soundtrack.
    gen_seconds = max(float(seconds) + 0.5, 1.0)
    started = time.time()
    res = _run_audio(
        [
            "generate", "--model", audio_model_name(), "--prompt", audio_prompt(prompt),
            "--seconds", f"{gen_seconds:.2f}", "--output", str(out), "--seed", str(seed or 0),
        ],
        timeout=timeout,
    )
    if res.returncode != 0 or not out.exists():
        detail = (res.stderr or res.stdout or "").strip()[-600:]
        raise RuntimeError(f"audio generation failed: {detail}")
    log(f"audio ready in {time.time() - started:.1f}s: {out.name} ({out.stat().st_size / 1e6:.2f} MB)")
    return {"path": str(out), "seconds": round(time.time() - started, 1), "bytes": out.stat().st_size}


def _write_silent_wav(output_wav: Path, seconds: float, sample_rate: int = 44100) -> None:
    """Write a PCM silence track when a requested soundtrack is unavailable."""
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    total_frames = max(1, int(round(float(seconds) * sample_rate)))
    with wave.open(str(output_wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        remaining = total_frames
        while remaining:
            count = min(remaining, sample_rate)
            handle.writeframes(b"\x00\x00" * count)
            remaining -= count


def _silent_audio_result(output_wav: Path, seconds: float) -> dict:
    _write_silent_wav(output_wav, seconds)
    return {
        "path": str(output_wav),
        "seconds": 0.0,
        "bytes": Path(output_wav).stat().st_size,
        "silent": True,
    }


def _run_single_generation(*, output_mp4: Path, timeout: float | None = None, **cfg) -> dict:
    """Generate one Wan-sized clip. Returns a result dict with ok=True/False.

    Raises GenerationTimeout when the wall-clock timeout expires.
    """
    paths = ensure_models()
    sd_cli = ensure_sdcpp()
    output_mp4 = Path(output_mp4)
    avi = output_mp4.with_suffix(".avi")
    log_path = output_mp4.with_suffix(".log")
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    avi.unlink(missing_ok=True)
    output_mp4.unlink(missing_ok=True)

    cmd = build_command(sd_cli, paths, cfg, avi)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(sd_cli.parent) + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )
    env.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))

    result = {
        "ok": False,
        "timed_out": False,
        "returncode": None,
        "wall_seconds": None,
        "timings": {},
        "seed": cfg.get("seed"),
        "frames": cfg.get("frames"),
        "steps": cfg.get("steps"),
        "width": cfg.get("width"),
        "height": cfg.get("height"),
        "fps": cfg.get("fps"),
        "decoder": cfg.get("decoder"),
        "audio": None,
        "audio_error": None,
        "log_path": str(log_path),
        "mp4_path": None,
        "mp4_bytes": None,
        "command": cmd,
    }

    started = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log_file:
        log_file.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n\n")
        log_file.flush()
        proc = subprocess.Popen(
            cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            result["timed_out"] = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    wall = time.time() - started
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    result["wall_seconds"] = round(wall, 1)
    result["returncode"] = proc.returncode
    result["timings"] = parse_timings(log_text)

    if result["timed_out"]:
        raise GenerationTimeout(f"generation exceeded {timeout:.0f}s")
    if proc.returncode != 0 or not avi.exists():
        result["log_tail"] = "\n".join(log_text.splitlines()[-30:])
        return result

    # The long-video driver keeps the raw AVI so it can join all chunks and do
    # only one final H.264 encode instead of encoding every chunk twice.
    if cfg.get("_keep_avi"):
        result.update({"ok": True, "avi_path": str(avi)})
        return result

    wav = output_mp4.with_suffix(".wav")
    if cfg.get("audio"):
        try:
            result["audio"] = synthesize_audio(
                cfg["prompt"], cfg["frames"] / cfg["fps"], wav, seed=cfg.get("seed")
            )
        except Exception as exc:  # noqa: BLE001 - a silent clip is better than no clip
            result["audio_error"] = f"{type(exc).__name__}: {exc}"
            log(f"audio failed, encoding a silent clip: {exc!r}")

    encode_cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(avi)]
    if result["audio"] and wav.exists():
        duration = cfg["frames"] / cfg["fps"]
        fade_start = max(0.0, duration - 0.5)
        encode_cmd += [
            "-i", str(wav),
            "-filter_complex", f"[1:a]afade=t=out:st={fade_start:.2f}:d=0.5,apad[a]",
            "-map", "0:v", "-map", "[a]",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
        ]
    encode_cmd += [
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-frames:v", str(cfg["frames"]),
        "-shortest", "-movflags", "+faststart", str(output_mp4),
    ]
    encode = subprocess.run(encode_cmd, capture_output=True, text=True)
    if encode.returncode != 0 or not output_mp4.exists():
        result["log_tail"] = (encode.stderr or "")[-2000:]
        return result
    avi.unlink(missing_ok=True)
    wav.unlink(missing_ok=True)
    result.update({
        "ok": True,
        "mp4_path": str(output_mp4),
        "mp4_bytes": output_mp4.stat().st_size,
    })
    return result


def _encode_chunked_video(
    part_paths: list[Path], output_mp4: Path, wav: Path, cfg: dict,
    result: dict, output_frames: int, timeout: float | None = None,
) -> subprocess.CompletedProcess:
    """Join generated video chunks and optionally mux one full-length soundtrack."""
    encode_cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for part in part_paths:
        encode_cmd += ["-i", str(part)]

    filters: list[str] = []
    if len(part_paths) == 1:
        video_map = "0:v"
    else:
        for index in range(len(part_paths)):
            filters.append(f"[{index}:v]setpts=PTS-STARTPTS[v{index}]")
        inputs = "".join(f"[v{index}]" for index in range(len(part_paths)))
        filters.append(
            f"{inputs}concat=n={len(part_paths)}:v=1:a=0,"
            f"trim=end_frame={output_frames},setpts=PTS-STARTPTS[v]"
        )
        video_map = "[v]"

    has_audio = bool(result.get("audio") and wav.exists())
    if has_audio:
        audio_index = len(part_paths)
        encode_cmd += ["-i", str(wav)]
        duration = cfg["frames"] / cfg["fps"]
        fade_start = max(0.0, duration - 0.5)
        filters.append(
            f"[{audio_index}:a]afade=t=out:st={fade_start:.2f}:d=0.5,apad[a]"
        )
    if filters:
        encode_cmd += ["-filter_complex", ";".join(filters)]
    encode_cmd += ["-map", video_map]
    if has_audio:
        encode_cmd += [
            "-map", "[a]", "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
        ]
    encode_cmd += [
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-frames:v", str(output_frames),
        "-shortest", "-movflags", "+faststart", str(output_mp4),
    ]
    if timeout is None:
        return subprocess.run(encode_cmd, capture_output=True, text=True)
    return subprocess.run(encode_cmd, capture_output=True, text=True, timeout=timeout)


def _encode_resumable_video(
    part_paths: list[Path], output_mp4: Path, cfg: dict, output_frames: int,
    audio_path: Path | None = None, timeout: float | None = None,
) -> subprocess.CompletedProcess:
    """Join video-only chunks and mux one optional full-length soundtrack.

    Persisting video without audio keeps each expensive Wan chunk independent
    of MusicGen.  The soundtrack is generated once after all chunks are ready,
    just as it is for the non-resumable long-video path.
    """
    wav = Path(audio_path) if audio_path is not None else output_mp4.with_suffix(".no-audio.wav")
    audio = {"path": str(wav)} if audio_path is not None and wav.exists() else None
    kwargs = {"timeout": timeout} if timeout is not None else {}
    return _encode_chunked_video(
        part_paths, output_mp4, wav, cfg, {"audio": audio}, output_frames, **kwargs
    )


def _write_chunked_log(path: Path, result: dict) -> None:
    """Keep a useful log beside a stitched output, including failed chunks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", errors="replace") as handle:
        handle.write(
            f"long video: {result.get('frames')} frames, "
            f"chunks: {[chunk.get('frames') for chunk in result.get('chunks', [])]}\n"
        )
        for chunk in result.get("chunks", []):
            handle.write(
                f"\nchunk {chunk.get('index')}: seed={chunk.get('seed')} "
                f"frames={chunk.get('frames')} wall={chunk.get('wall_seconds')}s\n"
            )
            handle.write(f"log: {chunk.get('log_path')}\n")
        if result.get("log_tail"):
            handle.write("\n" + result["log_tail"] + "\n")


def run_chunked_generation(*, output_mp4: Path, timeout: float | None = None, **cfg) -> dict:
    """Generate a long video as safe Wan chunks and join them with ffmpeg.

    Each chunk stays at or below 81 frames, avoiding the repeated/glitchy output
    that can happen when a T2V Wan model is asked for a very long single window.
    The chunks are independent generations, so this is a multi-shot stitch rather
    than a guarantee of one continuous camera move.
    """
    output_mp4 = Path(output_mp4)
    frames = int(cfg["frames"])
    chunks, trim_frames = split_video_frames(frames)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    output_mp4.unlink(missing_ok=True)
    part_paths = [
        output_mp4.with_name(f"{output_mp4.stem}.part-{index + 1}.avi")
        for index in range(len(chunks))
    ]
    for part in part_paths:
        part.unlink(missing_ok=True)

    result = {
        "ok": False,
        "timed_out": False,
        "returncode": None,
        "wall_seconds": None,
        "timings": {},
        "seed": cfg.get("seed"),
        "frames": frames,
        "steps": cfg.get("steps"),
        "width": cfg.get("width"),
        "height": cfg.get("height"),
        "fps": cfg.get("fps"),
        "decoder": cfg.get("decoder"),
        "audio": None,
        "audio_error": None,
        "log_path": str(output_mp4.with_suffix(".log")),
        "mp4_path": None,
        "mp4_bytes": None,
        "command": [],
        "chunks": [],
        "trim_frames": trim_frames,
    }
    started = time.monotonic()
    deadline = started + timeout if timeout is not None else None
    base_seed = int(cfg.get("seed") or 0)
    log(
        f"long video: {frames} frames -> {len(chunks)} Wan chunk(s) "
        f"{chunks}, trim {trim_frames} frame(s)"
    )

    for index, (chunk_frames, part) in enumerate(zip(chunks, part_paths)):
        remaining = deadline - time.monotonic() if deadline is not None else None
        if remaining is not None and remaining <= 0:
            result["timed_out"] = True
            _write_chunked_log(Path(result["log_path"]), result)
            raise GenerationTimeout(f"generation exceeded {timeout:.0f}s")
        chunk_cfg = dict(cfg)
        chunk_cfg.update({
            "frames": chunk_frames,
            "seconds": round(chunk_frames / cfg["fps"], 2),
            "seed": base_seed + index,
            "audio": False,
            "_keep_avi": True,
        })
        log(
            f"long video chunk {index + 1}/{len(chunks)}: "
            f"{chunk_frames} frames, seed {chunk_cfg['seed']}"
        )
        try:
            chunk_result = _run_single_generation(
                output_mp4=part, timeout=remaining, **chunk_cfg
            )
        except GenerationTimeout:
            result["timed_out"] = True
            result["wall_seconds"] = round(time.monotonic() - started, 1)
            _write_chunked_log(Path(result["log_path"]), result)
            raise
        chunk_info = {
            "index": index + 1,
            "frames": chunk_frames,
            "seed": chunk_cfg["seed"],
            "wall_seconds": chunk_result.get("wall_seconds"),
            "timings": chunk_result.get("timings") or {},
            "log_path": chunk_result.get("log_path"),
        }
        result["chunks"].append(chunk_info)
        result["command"].append(chunk_result.get("command"))
        for name, seconds in (chunk_result.get("timings") or {}).items():
            result["timings"][name] = result["timings"].get(name, 0.0) + seconds
        result["wall_seconds"] = round(time.monotonic() - started, 1)
        if not chunk_result.get("ok"):
            result["returncode"] = chunk_result.get("returncode")
            result["log_tail"] = chunk_result.get("log_tail") or (
                f"chunk {index + 1} failed with code {chunk_result.get('returncode')}"
            )
            result["failed_chunk"] = index + 1
            _write_chunked_log(Path(result["log_path"]), result)
            return result

    wav = output_mp4.with_suffix(".wav")
    if cfg.get("audio"):
        audio_timeout = 1200.0
        if deadline is not None:
            audio_timeout = max(1.0, deadline - time.monotonic())
        try:
            audio_kwargs = {"seed": cfg.get("seed")}
            if deadline is not None:
                audio_kwargs["timeout"] = audio_timeout
            result["audio"] = synthesize_audio(
                cfg["prompt"], frames / cfg["fps"], wav, **audio_kwargs
            )
        except Exception as exc:  # noqa: BLE001 - a silent clip is better than no clip
            result["audio_error"] = f"{type(exc).__name__}: {exc}"
            log(f"audio failed, encoding a silent stitched clip: {exc!r}")

    encode = _encode_chunked_video(part_paths, output_mp4, wav, cfg, result, frames)
    if encode.returncode != 0 or not output_mp4.exists():
        result["returncode"] = encode.returncode
        result["log_tail"] = (encode.stderr or "")[-2000:]
        _write_chunked_log(Path(result["log_path"]), result)
        return result

    for part in part_paths:
        part.unlink(missing_ok=True)
    wav.unlink(missing_ok=True)
    result.update({
        "ok": True,
        "returncode": 0,
        "mp4_path": str(output_mp4),
        "mp4_bytes": output_mp4.stat().st_size,
    })
    _write_chunked_log(Path(result["log_path"]), result)
    return result


def run_generation(*, output_mp4: Path, timeout: float | None = None, **cfg) -> dict:
    """Generate one video, stitching long requests when chunking is enabled."""
    if int(cfg.get("frames", 0)) > WAN_MAX_FRAMES and long_video_chunks_enabled():
        return run_chunked_generation(output_mp4=output_mp4, timeout=timeout, **cfg)
    return _run_single_generation(output_mp4=output_mp4, timeout=timeout, **cfg)


# --------------------------------------------------------------------------- #
# Bench
# --------------------------------------------------------------------------- #

def runner_info() -> dict:
    info: dict = {"cpu_count": os.cpu_count()}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            mem[key.strip()] = int(rest.strip().split()[0]) * 1024
        info["ram_total_gb"] = round(mem.get("MemTotal", 0) / 1e9, 1)
        info["ram_available_gb"] = round(mem.get("MemAvailable", 0) / 1e9, 1)
    except (OSError, ValueError):
        pass
    usage = shutil.disk_usage(Path.cwd())
    info["disk_total_gb"] = round(usage.total / 1e9, 1)
    info["disk_free_gb"] = round(usage.free / 1e9, 1)
    return info


def _fmt_seconds(value) -> str:
    if value is None:
        return "-"
    value = float(value)
    if value >= 3600:
        return f"{value:.0f} s ({value / 3600:.2f} h)"
    return f"{value:.1f} s"


def bench_markdown(info: dict, cfg: dict, result: dict, prep_seconds: float, total_seconds: float) -> str:
    lines = [
        "## Wan 2.1 T2V 1.3B bench (stable-diffusion.cpp, CPU)",
        "",
        "| item | value |",
        "| --- | --- |",
        f"| CPU | {info.get('cpu_model', '?')} ({info.get('cpu_count')} threads) |",
        f"| RAM | {info.get('ram_total_gb', '?')} GB total, {info.get('ram_available_gb', '?')} GB free before start |",
        f"| Disk | {info.get('disk_total_gb', '?')} GB total, {info.get('disk_free_gb', '?')} GB free before start |",
        f"| Model prep | {_fmt_seconds(prep_seconds)} |",
        f"| Result | {'OK' if result.get('ok') else 'FAILED'} |",
        f"| Settings | {cfg['width']}x{cfg['height']}, {cfg['frames']} frames @ {cfg['fps']} fps ({cfg.get('seconds', '?')} s), {cfg['steps']} steps, cfg 1, euler/simple, flow-shift 7, decoder `{cfg['decoder']}`, audio `{'on' if cfg.get('audio') else 'off'}`, seed `{cfg['seed']}` |",
        f"| Total wall (sd.cpp + ffmpeg) | {_fmt_seconds(result.get('wall_seconds'))} |",
    ]
    if result.get("chunks"):
        lines.append(
            f"| Long-video chunks | {', '.join(str(chunk['frames']) for chunk in result['chunks'])} "
            f"(trim {result.get('trim_frames', 0)} frame(s)) |"
        )
    timings = result.get("timings") or {}
    for name, seconds in timings.items():
        lines.append(f"| sd.cpp: {name} | {_fmt_seconds(seconds)} |")
    if result.get("audio"):
        lines.append(f"| Audio (MusicGen) | {_fmt_seconds(result['audio'].get('seconds'))} |")
    if result.get("audio_error"):
        lines.append(f"| Audio | FAILED: {str(result['audio_error'])[:200]} |")
    if result.get("mp4_bytes"):
        lines.append(f"| MP4 size | {result['mp4_bytes'] / 1e6:.2f} MB |")
    lines.append(f"| Job wall so far | {_fmt_seconds(total_seconds)} |")
    if not result.get("ok"):
        lines += ["", "Last log lines:", "", "````text", (result.get("log_tail") or "")[-2000:], "````"]
    lines += [
        "",
        f"Prompt: `{cfg['prompt']}`",
        "",
        "Set `SEYED_ESTIMATED_CLIP_MINUTES` in `.github/workflows/video-worker.yml` to roughly "
        "twice the sampling wall time above.",
    ]
    return "\n".join(lines) + "\n"


def cmd_models(_args) -> int:
    started = time.time()
    ensure_sdcpp()
    paths = ensure_models()
    for key, path in paths.items():
        log(f"{key}: {path} ({path.stat().st_size / 1e9:.2f} GB)")
    log(f"all models ready in {time.time() - started:.1f}s")
    return 0


def cmd_audio_setup(_args) -> int:
    ensure_audio_ready()
    log("audio setup complete")
    return 0


def cmd_generate(args) -> int:
    cfg = _merge_generation_args(settings_from_env(), args)
    output = Path(args.output) if args.output else OUT_DIR / f"clip-seed{cfg['seed']}.mp4"
    result = run_generation(output_mp4=output, timeout=args.timeout, **cfg)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def cmd_bench(args) -> int:
    """Run the bench and make any early crash visible in the job summary and artifact."""
    try:
        return _run_bench(args)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 - report every startup failure on the runner
        text = traceback.format_exc()
        print(text, file=sys.stderr)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "bench-error.txt").write_text(text, encoding="utf-8")
        step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if step_summary:
            with open(step_summary, "a", encoding="utf-8") as handle:
                handle.write(
                    "## Wan 2.1 bench failed before generating\n\n````text\n"
                    + text[-3000:]
                    + "\n````\n"
                )
        return 1


def _run_bench(args) -> int:
    started = time.time()
    cfg = _merge_generation_args(settings_from_env(), args)
    if cfg["decoder"] not in ("tae", "vae"):
        raise SystemExit(f"decoder must be tae or vae, not {cfg['decoder']!r}")
    if cfg["frames"] < 5 or (cfg["frames"] - 1) % 4 != 0:
        raise SystemExit(f"frames must be 4n+1, got {cfg['frames']}")
    info = runner_info()
    log(f"runner: {json.dumps(info)}")
    log(f"settings: {json.dumps(cfg)}")
    prep_started = time.time()
    ensure_sdcpp()
    ensure_models()
    prep_seconds = time.time() - prep_started
    log(f"models ready in {prep_seconds:.1f}s")

    timeout = float(env_str("SEYED_BENCH_TIMEOUT_SEC", "19800"))
    output = OUT_DIR / f"bench-seed{cfg['seed']}.mp4"
    result = run_generation(output_mp4=output, timeout=timeout, **cfg)
    total_seconds = time.time() - started

    out_json = OUT_DIR / "bench-result.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "runner": info, "settings": cfg, "result": result,
        "prep_seconds": round(prep_seconds, 1), "total_seconds": round(total_seconds, 1),
    }, indent=2))

    summary = bench_markdown(info, cfg, result, prep_seconds, total_seconds)
    print(summary)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as handle:
            handle.write(summary)
    log(f"bench finished in {total_seconds:.1f}s, ok={result['ok']}")
    return 0 if result["ok"] else 1


# --------------------------------------------------------------------------- #
# Worker: GitHub Issues queue + self-chaining workflow
# --------------------------------------------------------------------------- #

def dispatch_next(branch: str | None = None) -> None:
    if not REPO:
        raise RuntimeError("GITHUB_REPOSITORY is not set")
    branch = (branch or os.environ.get("CHAIN_BRANCH", "")).strip()
    if not branch:
        branch = _gh_json("GET", f"/repos/{REPO}")["default_branch"]
    _gh(
        "POST",
        f"/repos/{REPO}/actions/workflows/{WORKFLOW_FILE}/dispatches",
        data={"ref": branch},
        pass_statuses=(204,),
    )
    log(f"queued next run: {WORKFLOW_FILE} @ {branch}")


def ensure_labels() -> None:
    existing = {label["name"] for label in _gh_json("GET", f"/repos/{REPO}/labels?per_page=100")}
    for name, (color, description) in LABELS.items():
        if name not in existing:
            _gh(
                "POST", f"/repos/{REPO}/labels",
                data={"name": name, "color": color, "description": description},
                pass_statuses=(201, 422),
            )


def list_open_issues() -> list[dict]:
    return _gh_json("GET", f"/repos/{REPO}/issues?state=open&sort=created&direction=asc&per_page=100")


def issue_labels(issue: dict) -> set[str]:
    return {label["name"] for label in issue.get("labels", [])}


def is_queue_issue(issue: dict) -> bool:
    if "pull_request" in issue:
        return False
    labels = issue_labels(issue)
    if labels & {"done", "failed", "processing"}:
        return False
    title = (issue.get("title") or "").strip().lower()
    return "video" in labels or title.startswith("/video") or title.startswith("[video]")


def add_labels(number: int, names: list[str]) -> None:
    _gh("POST", f"/repos/{REPO}/issues/{number}/labels", data={"labels": names}, pass_statuses=(200, 201))


def remove_label(number: int, name: str) -> None:
    _gh(
        "DELETE",
        f"/repos/{REPO}/issues/{number}/labels/{urllib.parse.quote(name)}",
        pass_statuses=(200, 204, 404),
    )


def close_issue(number: int) -> None:
    _gh(
        "PATCH", f"/repos/{REPO}/issues/{number}",
        data={"state": "closed", "state_reason": "completed"},
    )


def post_comment(number: int, body: str) -> int:
    ids = _gh_json("POST", f"/repos/{REPO}/issues/{number}/comments", data={"body": body}, pass_statuses=(201,))
    return int(ids["id"])


def edit_comment(comment_id: int, body: str) -> None:
    _gh("PATCH", f"/repos/{REPO}/issues/comments/{comment_id}", data={"body": body})


def ensure_release() -> dict:
    status, payload = _gh(
        "GET", f"/repos/{REPO}/releases/tags/videos", pass_statuses=(200, 404)
    )
    if status == 200:
        return json.loads(payload)
    for release in _gh_json("GET", f"/repos/{REPO}/releases?per_page=100"):
        tag = release.get("tag_name") or ""
        if tag == "videos" or tag.startswith("videos-"):
            return release
    status, payload = _gh(
        "POST", f"/repos/{REPO}/releases",
        data={
            "tag_name": "videos",
            "name": "SeyedVid outputs",
            "body": "Videos generated by the 24/7 worker (Wan 2.1 T2V 1.3B, CPU).",
            "draft": False,
            "prerelease": False,
        },
        pass_statuses=(201, 422),
    )
    if status == 201:
        return json.loads(payload)
    tag = f"videos-{int(time.time())}"
    return _gh_json(
        "POST", f"/repos/{REPO}/releases",
        data={
            "tag_name": tag,
            "name": "SeyedVid outputs",
            "body": "Videos generated by the 24/7 worker (Wan 2.1 T2V 1.3B, CPU).",
            "draft": False,
            "prerelease": False,
        },
        pass_statuses=(201,),
    )


def list_release_assets(release_id: int) -> list[dict]:
    """List all release assets, including long-video chunk sets."""
    assets: list[dict] = []
    page = 1
    while True:
        batch = _gh_json(
            "GET", f"/repos/{REPO}/releases/{release_id}/assets?per_page=100&page={page}"
        )
        if not batch:
            break
        assets.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return assets


def download_release_asset(asset: dict, destination: Path) -> Path:
    """Download a release asset through the authenticated GitHub API."""
    url = asset.get("url") or asset.get("browser_download_url")
    if not url:
        raise RuntimeError("release asset has no download URL")
    _, payload = _gh(
        "GET", url, accept="application/octet-stream", pass_statuses=(200,), timeout=300
    )
    if not payload:
        raise RuntimeError(f"empty release asset: {asset.get('name', url)}")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    part.write_bytes(payload)
    part.replace(destination)
    return destination


def upload_release_asset(release: dict, name: str, path: Path, *, replace: bool = True) -> str:
    release_id = release["id"]
    # Resumable chunks and a newly generated soundtrack have deterministic new
    # names; skipping the list avoids quadratic API usage for long chunk sets.
    assets = list_release_assets(release_id) if replace else []
    for asset in assets:
        if asset.get("name") == name:
            _gh("DELETE", f"/repos/{REPO}/releases/assets/{asset['id']}", pass_statuses=(204, 404))
    query = urllib.parse.urlencode({"name": name})
    path = Path(path)
    content_type = "audio/wav" if path.suffix.lower() == ".wav" else "video/mp4"
    _, payload = _gh(
        "POST",
        f"{UPLOADS_BASE}/repos/{REPO}/releases/{release_id}/assets?{query}",
        raw=path.read_bytes(),
        content_type=content_type,
        pass_statuses=(200, 201),
        timeout=300,
    )
    return json.loads(payload)["browser_download_url"]


def strip_html_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text or "", flags=re.S)


def _sections_from_body(body: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in body.splitlines():
        match = re.match(r"^###\s+(.*?)\s*$", line)
        if match:
            current = match.group(1).strip().lower()
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)
    return {key: "\n".join(value).strip() for key, value in sections.items()}


def _section(sections: dict[str, str], *names: str) -> str:
    """Find a form section; GitHub headings carry the label, e.g. 'Seed (optional)'."""
    for key, value in sections.items():
        head = key.split("(")[0].split(":")[0].strip()
        if head in names:
            return value
    return ""


def _parse_seconds(text: str) -> float | None:
    normalized = normalize_digits(text or "")
    minutes = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:min|mins|minute|minutes|دقیقه)", normalized, re.I
    )
    if minutes:
        value = float(minutes.group(1)) * 60.0
    else:
        match = re.search(r"\d+(?:\.\d+)?", normalized)
        if not match:
            return None
        value = float(match.group(0))
    return value if value > 0 else None


def parse_issue(issue: dict) -> tuple[str, int, float | None]:
    """Extract (prompt, seed, seconds) from an issue-form body, a plain body, or the title.

    seconds is None when the issue does not ask for a specific duration.
    """
    body = strip_html_comments(issue.get("body") or "")
    sections = _sections_from_body(body)

    prompt = _section(sections, "prompt").strip()
    if not prompt and not sections:
        prompt = body.strip()
    if not prompt:
        title = (issue.get("title") or "").strip()
        prompt = re.sub(r"^(\[video\]|/video)\s*", "", title, flags=re.I).strip()
    if not prompt:
        raise ValueError("issue has an empty prompt")

    seed = None
    raw_seed = normalize_digits(_section(sections, "seed")).strip()
    if raw_seed.isdigit():
        seed = int(raw_seed)
    if seed is None:
        seed = int(issue["number"])

    seconds = _parse_seconds(_section(sections, "seconds", "duration", "length", "مدت", "زمان"))
    return prompt, seed, seconds


def config_for_issue(issue: dict, base_cfg: dict | None = None) -> tuple[dict, str, int]:
    """Build generation settings from an issue without mutating the base config."""
    cfg = dict(base_cfg) if base_cfg is not None else settings_from_env()
    prompt, seed, seconds = parse_issue(issue)
    cfg["prompt"] = prompt
    cfg["seed"] = seed
    cfg["seconds_note"] = None
    if seconds is not None:
        value, cfg["seconds_note"] = clamp_seconds(seconds)
        cfg["frames"] = seconds_to_frames(value, cfg["fps"])
    cfg["seconds"] = round((cfg["frames"] - 1) / cfg["fps"], 2)
    return enforce_duration_bounds(cfg), prompt, seed


def long_fingerprint(cfg: dict) -> str:
    """Identify the image render so edited requests cannot reuse old chunks.

    Audio is intentionally excluded: image chunks are video-only and a soundtrack
    can be added or retried without regenerating them.
    """
    payload = {
        key: cfg.get(key)
        for key in (
            "prompt", "seed", "frames", "fps", "width", "height", "steps",
            "decoder",
        )
    }
    payload["resumable_version"] = RESUMABLE_VERSION
    payload["wan_max_frames"] = WAN_MAX_FRAMES
    payload["extra_args"] = env_str("SEYED_EXTRA_ARGS", "")
    payload["sdcpp_tag"] = env_str("SEYED_SDCPP_TAG", "")
    payload["model_urls"] = {key: MODELS[key]["url"] for key in MODELS}
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def long_chunk_name(number: int, fingerprint: str, index: int) -> str:
    return f"issue-{number}-{fingerprint}-chunk-{index + 1:04d}.mp4"


def long_audio_asset_name(number: int, fingerprint: str, *, silent: bool = False) -> str:
    """Name of the optional full-length soundtrack persisted with a long render."""
    audio_key = hashlib.sha256(
        f"{audio_model_name()}|{audio_prompt('')}".encode("utf-8")
    ).hexdigest()[:8]
    kind = "silent-" if silent else ""
    return f"issue-{number}-{fingerprint}-soundtrack-{kind}{audio_key}.wav"


def _prompt_block(prompt: str) -> str:
    return f"<details><summary>پرامپت</summary>\n\n{prompt}\n\n</details>"


def _audio_line(cfg: dict, result: dict | None = None) -> str:
    if not cfg.get("audio"):
        return "بی‌صدا"
    if result is not None and result.get("audio_silent"):
        return "ندارد (ساخت صدا خطا داد؛ سکوت اضافه شد)"
    if result is not None and result.get("audio"):
        audio_seconds = result["audio"].get("seconds", 0)
        detail = f"، {audio_seconds:.0f} ثانیه" if audio_seconds else ""
        return f"دارد (MusicGen{detail})"
    if result is not None and result.get("audio_error"):
        return "ندارد (ساخت صدا خطا داد)"
    return "دارد (MusicGen)"


def _settings_line(cfg: dict, result: dict | None = None) -> str:
    return (
        f"{cfg['width']}×{cfg['height']} · {cfg['seconds']:g} ثانیه ({cfg['frames']} فریم) · "
        f"{cfg['fps']}fps · {cfg['steps']} استپ · صدا: {_audio_line(cfg, result)} · "
        f"seed `{cfg['seed']}` · دیکودر `{cfg['decoder']}`"
    )


def start_comment(prompt: str, cfg: dict) -> str:
    lines = ["🎬 **در حال ساخت ویدیو**", "", f"- تنظیمات: {_settings_line(cfg)}"]
    if cfg.get("seconds_note"):
        lines.append(f"- {cfg['seconds_note']}")
    lines += ["- این کامنت بعد از پایان کار به‌روز می‌شود.", "", _prompt_block(prompt)]
    return "\n".join(lines)


def long_progress_comment(
    prompt: str, cfg: dict, completed: int, total: int, note: str | None = None
) -> str:
    lines = [
        "🎬 **ویدیوی چنددقیقه‌ای در حال ساخت**",
        "",
        f"- پیشرفت: {completed}/{total} قطعه",
        f"- تنظیمات: {_settings_line(cfg)}",
    ]
    if note:
        lines.append(f"- {note}")
    lines += [
        "- هر قطعه در release ذخیره می‌شود و جاب بعدی از همانجا ادامه می‌دهد.",
        "", _prompt_block(prompt),
    ]
    return "\n".join(lines)


def success_comment(prompt: str, cfg: dict, result: dict, url: str) -> str:
    timings = result.get("timings") or {}
    sampling = next((v for k, v in timings.items() if "sampling" in k.lower()), None)
    decode = next((v for k, v in timings.items() if "decode" in k.lower()), None)
    time_label = "مونتاژ نهایی" if result.get("resumable") else "کل"
    parts = [f"{time_label}: {result['wall_seconds']:.0f} ثانیه"]
    if sampling is not None:
        parts.append(f"نمونه‌سازی: {sampling:.0f}s")
    if decode is not None:
        parts.append(f"دیکود: {decode:.0f}s")
    size = result.get("mp4_bytes")
    return (
        "✅ **ویدیو آماده شد**\n\n"
        f"[دانلود ویدیو (MP4)]({url})\n\n"
        f"- زمان: {' · '.join(parts)}\n"
        f"- تنظیمات: {_settings_line(cfg, result)}\n"
        + (f"- حجم: {size / 1e6:.2f} MB\n" if size else "")
        + "\n" + _prompt_block(prompt)
    )


def timeout_comment(prompt: str, cfg: dict) -> str:
    return (
        "⏰ **مهلت این جاب تمام شد.**\n\n"
        "این درخواست باز می‌ماند و در جاب ۶ ساعته‌ی بعدی دوباره شروع می‌شود.\n"
        f"- تنظیمات: {_settings_line(cfg)}\n\n" + _prompt_block(prompt)
    )


def failure_comment(prompt: str, cfg: dict, detail: str) -> str:
    tail = (detail or "")[-2000:]
    return (
        "❌ **ساخت ویدیو خطا داد.**\n\n"
        "برای تلاش دوباره، لیبل `failed` را بردار و لیبل `video` را اضافه کن.\n"
        f"- تنظیمات: {_settings_line(cfg)}\n\n"
        + _prompt_block(prompt)
        + "\n\n<details><summary>خطا</summary>\n\n````text\n" + tail + "\n````\n\n</details>"
    )


# --------------------------------------------------------------------------- #
# Telegram bot (prompt intake + video delivery)
# --------------------------------------------------------------------------- #

TG_MARKER_RE = re.compile(r"<!--\s*tg:(-?\d+):(\d+)\s*-->")
# Duration suffixes at the end of a Telegram message. Minutes are converted to seconds.
TG_SECONDS_RE = re.compile(
    r"(?:^|\s)(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds|ثانیه)\s*[.!]?\s*$", re.I
)
TG_MINUTES_RE = re.compile(
    r"(?:^|\s)(\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes|دقیقه)\s*[.!]?\s*$", re.I
)

WELCOME_TEXT = (
    "سلام! 👋\n"
    "پرامپت ویدیو را به‌صورت یک پیام متنی بفرست (انگلیسی بهترین نتیجه را می‌دهد).\n"
    "ویدیوی طولانی با صدا (موسیقی و افکت متناسب با صحنه) ساخته می‌شود و همین‌جا برایت فرستاده می‌شود؛ اگر صدا خطا بدهد، بدون صدا تحویل می‌شود.\n"
    "مدت پیش‌فرض {default_seconds} ثانیه و کمینه {min_seconds} ثانیه است. برای مدت دیگر، آخر پیام بنویس «600s» یا «10 minutes» ({min_seconds} تا {max_seconds} ثانیه).\n"
    "ویدیوهای چنددقیقه‌ای قطعه‌قطعه در چند جاب ساخته و ذخیره می‌شوند تا از دست نروند.\n"
    "ساخت هر ویدیو ممکن است از چند دقیقه تا چند روز طول بکشد؛ درخواست‌ها به ترتیب در صف می‌مانند.\n"
    "chat id: {chat_id}"
)


def telegram_enabled() -> bool:
    return bool(env_str("TELEGRAM_BOT_TOKEN", ""))


def telegram_origin(issue: dict) -> tuple[int, int] | None:
    """Return (chat_id, message_id) if the issue came from Telegram."""
    match = TG_MARKER_RE.search(issue.get("body") or "")
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _tg_api(method: str, data: dict | None = None, *, raw: bytes | None = None,
            content_type: str | None = None, timeout: float = 30):
    token = env_str("TELEGRAM_BOT_TOKEN", "")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set")
    body = raw
    headers = {"User-Agent": "seyedvid-bot"}
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif raw is not None:
        headers["Content-Type"] = content_type or "application/octet-stream"
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/{method}", data=body or b"", headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"telegram {method} HTTP {err.code}: {detail}") from None
    except urllib.error.URLError as err:
        raise RuntimeError(f"telegram {method} network error: {err.reason}") from None
    except (ValueError, TimeoutError) as err:
        raise RuntimeError(f"telegram {method} bad response: {err}") from None
    if not payload.get("ok"):
        raise RuntimeError(f"telegram {method} failed: {payload.get('description')}")
    return payload.get("result")


def telegram_get_updates(offset: int | None = None, wait: float = 0) -> list[dict]:
    """Fetch updates. wait > 0 long-polls on Telegram's side for that many seconds."""
    wait = max(0.0, float(wait))
    data: dict = {"timeout": int(wait), "limit": 100, "allowed_updates": ["message"]}
    if offset is not None:
        data["offset"] = offset
    return _tg_api("getUpdates", data, timeout=max(25.0, wait + 10.0)) or []


def telegram_send_message(chat_id: int | str, text: str, reply_to: int | None = None) -> None:
    data: dict = {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
    if reply_to:
        data["reply_to_message_id"] = reply_to
    _tg_api("sendMessage", data)


def _telegram_upload_video(chat_id: int | str, mp4_path: Path, caption: str,
                           reply_to: int | None = None) -> None:
    boundary = "----seyedvid" + os.urandom(8).hex()
    chunks: list[bytes] = []

    def field(name: str, value: str) -> None:
        chunks.append(
            (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").encode("utf-8")
        )

    field("chat_id", str(chat_id))
    field("caption", caption[:1024])
    field("supports_streaming", "true")
    if reply_to:
        field("reply_to_message_id", str(reply_to))
    chunks.append(
        (f"--{boundary}\r\nContent-Disposition: form-data; name=\"video\"; filename=\"{mp4_path.name}\"\r\n"
         "Content-Type: video/mp4\r\n\r\n").encode("utf-8")
    )
    chunks.append(mp4_path.read_bytes())
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    _tg_api(
        "sendVideo",
        raw=b"".join(chunks),
        content_type=f"multipart/form-data; boundary={boundary}",
        timeout=180,
    )


def telegram_send_video(chat_id: int | str, mp4_path: Path, caption: str,
                        url: str | None = None, reply_to: int | None = None) -> None:
    """Send the clip: by release URL when small, else upload the file, else send the link."""
    size = mp4_path.stat().st_size if mp4_path and mp4_path.exists() else 0
    if url and size <= 20 * 1024 * 1024:
        data: dict = {"chat_id": chat_id, "video": url, "caption": caption[:1024], "supports_streaming": True}
        if reply_to:
            data["reply_to_message_id"] = reply_to
        try:
            _tg_api("sendVideo", data, timeout=60)
            return
        except Exception as exc:  # noqa: BLE001 - fall back to uploading the file
            log(f"telegram sendVideo by URL failed ({exc}); uploading the file instead")
    if size and size <= 50 * 1024 * 1024:
        try:
            _telegram_upload_video(chat_id, mp4_path, caption, reply_to=reply_to)
            return
        except Exception as exc:  # noqa: BLE001 - a large render can exceed Telegram's upload window
            log(f"telegram video upload failed ({exc!r}); sending the release link instead")
    text = caption
    if url and url not in text:
        text += "\n" + url
    telegram_send_message(chat_id, text, reply_to=reply_to)


def telegram_caption(cfg: dict, url: str | None = None) -> str:
    text = (
        "🎬 ویدیو آماده شد\n"
        f"{cfg['width']}×{cfg['height']} · {cfg['frames']} فریم · seed {cfg['seed']}\n"
        f"پرامپت: {cfg['prompt'][:600]}"
    )
    if url:
        text += f"\nلینک: {url}"
    return text if len(text) <= 1024 else text[:1020] + "…"


def telegram_notify_success(origin, number: int, cfg: dict, result: dict, mp4: Path, url: str) -> None:
    if not origin or not telegram_enabled():
        return
    chat_id, message_id = origin
    quiet_call(telegram_send_video, chat_id, mp4, telegram_caption(cfg, url), url, reply_to=message_id)
    log(f"telegram: video for issue #{number} sent to chat {chat_id}")


def telegram_notify_failure(origin, number: int) -> None:
    if not origin or not telegram_enabled():
        return
    chat_id, message_id = origin
    text = (
        f"❌ ساخت ویدیو #{number} خطا داد.\n"
        "می‌توانی پرامپت را دوباره بفرستی تا دوباره در صف قرار بگیرد.\n"
        f"جزئیات: https://github.com/{REPO}/issues/{number}"
    )
    quiet_call(telegram_send_message, chat_id, text, reply_to=message_id)


def _telegram_seen_keys() -> set[tuple[int, int]]:
    keys: set[tuple[int, int]] = set()
    try:
        issues = _gh_json(
            "GET",
            f"/repos/{REPO}/issues?state=all&labels=telegram&sort=created&direction=desc&per_page=100",
        )
    except Exception as exc:  # noqa: BLE001
        log(f"warning: could not list telegram issues: {exc!r}")
        return keys
    for issue in issues or []:
        origin = telegram_origin(issue)
        if origin:
            keys.add(origin)
    return keys


def poll_telegram(wait: float = 0) -> int:
    """Turn new Telegram messages into queued issues. Returns the number queued."""
    if not telegram_enabled():
        return 0
    updates = telegram_get_updates(wait=wait)
    if not updates:
        return 0
    seen = _telegram_seen_keys()
    allowed = {part.strip() for part in env_str("TELEGRAM_ALLOWED_CHAT_IDS", "").split(",") if part.strip()}
    created = 0
    for update in updates:
        message = update.get("message") or {}
        chat_id = (message.get("chat") or {}).get("id")
        message_id = message.get("message_id")
        if chat_id is None or message_id is None:
            continue
        key = (int(chat_id), int(message_id))
        if key in seen:
            continue
        text = normalize_digits((message.get("text") or "").strip())
        if allowed and str(chat_id) not in allowed:
            quiet_call(telegram_send_message, chat_id,
                       f"⛔️ این ربات برای این چت فعال نیست. chat id: {chat_id}", reply_to=message_id)
            continue
        if text.startswith("/"):
            head = text.split()[0].split("@")[0].lower()
            if head in ("/start", "/help"):
                quiet_call(
                    telegram_send_message, chat_id,
                    WELCOME_TEXT.format(
                        chat_id=chat_id,
                        default_seconds=f"{default_seconds():g}",
                        min_seconds=f"{min_seconds():g}",
                        max_seconds=f"{max_seconds():g}",
                    ),
                    reply_to=message_id,
                )
            elif head == "/id":
                quiet_call(telegram_send_message, chat_id, f"chat id: {chat_id}", reply_to=message_id)
            continue
        seconds: float | None = None
        seconds_note: str | None = None
        match = TG_MINUTES_RE.search(text)
        if match:
            seconds, seconds_note = clamp_seconds(float(match.group(1)) * 60.0)
            text = text[:match.start()].strip(" ,،.-")
        else:
            match = TG_SECONDS_RE.search(text)
            if match:
                seconds, seconds_note = clamp_seconds(float(match.group(1)))
                text = text[:match.start()].strip(" ,،.-")
        if len(text) < 3:
            quiet_call(telegram_send_message, chat_id,
                       "پرامپت خیلی کوتاه است. پرامپت ویدیو را کامل‌تر بنویس.", reply_to=message_id)
            continue
        if len(text) > 2000:
            text = text[:2000]
        flat = " ".join(text.split())
        title = "[video] " + (flat[:60] + ("…" if len(flat) > 60 else ""))
        body = f"### Prompt\n\n{text}\n"
        if seconds is not None:
            body += f"\n### Seconds\n\n{seconds:g}\n"
        body += f"\n<!-- tg:{chat_id}:{message_id} -->\n"
        try:
            issue = _gh_json(
                "POST", f"/repos/{REPO}/issues",
                data={"title": title, "body": body, "labels": ["video", "telegram"]},
                pass_statuses=(201,),
            )
        except Exception as exc:  # noqa: BLE001
            log(f"telegram: could not create issue for chat {chat_id}: {exc!r}")
            quiet_call(telegram_send_message, chat_id,
                       "❌ ثبت پرامپت در صف ناموفق بود. کمی بعد دوباره بفرست.", reply_to=message_id)
            continue
        seen.add(key)
        created += 1
        number = issue.get("number")
        log(f"telegram: queued prompt from chat {chat_id} as issue #{number}")
        confirm = f"✅ پرامپت ثبت شد (#{number})."
        if seconds is not None:
            confirm += f" مدت: {seconds:g} ثانیه."
        if seconds_note:
            confirm += f" {seconds_note}"
        confirm += " ویدیو بعد از ساخت همین‌جا فرستاده می‌شود."
        quiet_call(telegram_send_message, chat_id, confirm, reply_to=message_id)
    # Confirm the processed updates so Telegram drops them (no state kept between jobs).
    last_update_id = max(int(update.get("update_id", 0)) for update in updates)
    quiet_call(telegram_get_updates, last_update_id + 1)
    return created


TELEGRAM_LONG_POLL_SECONDS = 25


def _telegram_loop(stop_event: threading.Event, wake_event: threading.Event) -> None:
    """Background poller: queue and confirm Telegram prompts even while a clip renders."""
    while not stop_event.is_set():
        try:
            created = poll_telegram(wait=TELEGRAM_LONG_POLL_SECONDS)
        except Exception as exc:  # noqa: BLE001 - keep polling after network/API errors
            log(f"warning: telegram poll failed: {exc!r}")
            stop_event.wait(5.0)
            continue
        if created:
            wake_event.set()
        else:
            stop_event.wait(0.2)
    log("telegram poller stopped")


def cmd_telegram(_args) -> int:
    if not telegram_enabled():
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set")
    if not REPO or not TOKEN:
        raise SystemExit("GITHUB_REPOSITORY and GITHUB_TOKEN are required")
    me = _tg_api("getMe")
    log(f"telegram bot: @{me.get('username')}")
    ensure_labels()
    created = poll_telegram()
    log(f"telegram: {created} new prompt(s) queued")
    return 0


def next_issue() -> dict | None:
    for issue in list_open_issues():
        if is_queue_issue(issue):
            return issue
    return None


def _resumable_fail(
    number: int, comment_id: int | None, prompt: str, cfg: dict, origin, detail: str
) -> None:
    body = failure_comment(prompt, cfg, detail)
    if comment_id is None:
        quiet_call(post_comment, number, body)
    else:
        quiet_call(edit_comment, comment_id, body)
    quiet_call(add_labels, number, ["failed"])
    quiet_call(remove_label, number, "processing")
    quiet_call(remove_label, number, "video")
    telegram_notify_failure(origin, number)


def _finalize_resumable(
    issue: dict, cfg: dict, prompt: str, seed: int, origin, comment_id: int,
    release: dict, asset_by_name: dict[str, dict], chunks: list[int], fingerprint: str,
    deadline: float,
) -> bool:
    """Download persisted chunks, finish audio, and publish the final MP4.

    Returning ``True`` means that the issue should remain queued for another
    worker run.  Completed chunk and soundtrack assets are deliberately kept.
    """
    number = int(issue["number"])
    part_dir = OUT_DIR / f"long-{number}-{fingerprint}"
    part_dir.mkdir(parents=True, exist_ok=True)

    def defer(note: str, *, handoff: bool = True) -> bool:
        quiet_call(
            edit_comment, comment_id,
            long_progress_comment(prompt, cfg, len(chunks), len(chunks), note=note),
        )
        if handoff:
            quiet_call(remove_label, number, "processing")
        # With handoff=False the processing label stays on the issue, so the
        # current worker can move on to other requests; the next run resets it.
        return handoff

    if deadline - time.time() < 60:
        return defer("زمان کافی برای مونتاژ نهایی نیست؛ در جاب بعدی ادامه می‌دهیم.", handoff=False)

    part_paths: list[Path] = []
    try:
        for index in range(len(chunks)):
            if deadline - time.time() < 60:
                return defer("زمان کافی برای دانلود قطعات نیست؛ در جاب بعدی ادامه می‌دهیم.", handoff=False)
            name = long_chunk_name(number, fingerprint, index)
            asset = asset_by_name.get(name)
            if asset is None:
                raise RuntimeError(f"missing chunk asset: {name}")
            destination = part_dir / f"chunk-{index + 1:04d}.mp4"
            download_release_asset(asset, destination)
            part_paths.append(destination)
    except Exception as exc:  # noqa: BLE001 - a later run can retry the download
        return defer(f"دانلود قطعات ناموفق بود ({exc}); در جاب بعدی دوباره تلاش می‌شود.")

    output_mp4 = OUT_DIR / f"issue-{number}-seed-{seed}.mp4"
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    output_mp4.unlink(missing_ok=True)
    result = {
        "ok": False,
        "wall_seconds": 0.0,
        "timings": {},
        "audio": None,
        "audio_error": None,
        "mp4_bytes": None,
        "resumable": True,
        "frames": int(cfg["frames"]),
        "chunks": [{"index": i + 1, "frames": frame_count}
                   for i, frame_count in enumerate(chunks)],
    }
    started = time.monotonic()
    audio_path: Path | None = None

    if cfg.get("audio"):
        audio_name = long_audio_asset_name(number, fingerprint)
        silent_name = long_audio_asset_name(number, fingerprint, silent=True)
        audio_asset = asset_by_name.get(audio_name)
        silent_asset = asset_by_name.get(silent_name)
        wav = part_dir / "soundtrack.wav"
        if audio_asset is not None or silent_asset is not None:
            # A saved silent asset is a deliberate fallback, not a reason to
            # start another expensive MusicGen job on the next worker run.
            asset = audio_asset if audio_asset is not None else silent_asset
            try:
                download_release_asset(asset, wav)
                audio_path = wav
                result["audio"] = {
                    "path": str(wav), "seconds": 0.0, "bytes": wav.stat().st_size,
                }
                if audio_asset is None:
                    result["audio_silent"] = True
                    result["audio_error"] = "audio unavailable; saved silent fallback"
            except Exception as exc:  # noqa: BLE001 - retry the asset download next run
                return defer(f"دانلود صدا ناموفق بود ({exc}); در جاب بعدی دوباره تلاش می‌شود.")
        else:
            # Leave time for the final encode and upload.  If this run cannot
            # finish MusicGen, the video chunks remain safely in the release.
            reserve = 480.0
            remaining = deadline - time.time()
            if remaining < reserve + 60:
                return defer("زمان کافی برای ساخت صدای کامل نیست؛ قطعات تصویر محفوظ‌اند.", handoff=False)
            try:
                audio_result = synthesize_audio(
                    prompt, int(cfg["frames"]) / cfg["fps"], wav, seed=seed,
                    timeout=max(1.0, remaining - reserve),
                )
            except Exception as exc:  # noqa: BLE001 - deliver a silent video if audio is unavailable
                # MusicGen can exceed the job budget for a multi-minute clip.
                # Persist silence as well, so a later run finalizes instead of
                # retrying the same impossible soundtrack forever.
                result["audio_error"] = f"{type(exc).__name__}: {exc}"
                result["audio_silent"] = True
                log(f"long-video audio failed, using silence: {exc!r}")
                result["audio"] = _silent_audio_result(
                    wav, int(cfg["frames"]) / cfg["fps"]
                )
                audio_path = wav
                try:
                    upload_release_asset(release, silent_name, wav, replace=False)
                except Exception as upload_exc:  # noqa: BLE001 - retry persistence next run
                    return defer(f"ذخیره جایگزین سکوت ناموفق بود ({upload_exc}); در جاب بعدی دوباره تلاش می‌شود.")
            else:
                try:
                    upload_release_asset(release, audio_name, wav, replace=False)
                except Exception as exc:  # noqa: BLE001 - retry audio persistence next run
                    return defer(f"ذخیره صدای کامل ناموفق بود ({exc}); در جاب بعدی دوباره تلاش می‌شود.")
                audio_path = wav
                result["audio"] = audio_result

    encode_timeout = deadline - time.time() - 60
    if encode_timeout <= 0:
        return defer("زمان کافی برای انکود نهایی نیست؛ در جاب بعدی ادامه می‌دهیم.", handoff=False)
    try:
        encode = _encode_resumable_video(
            part_paths, output_mp4, cfg, int(cfg["frames"]),
            audio_path=audio_path, timeout=encode_timeout,
        )
    except subprocess.TimeoutExpired:
        return defer("انکود نهایی بیشتر از مهلت این جاب طول کشید؛ در جاب بعدی دوباره تلاش می‌شود.")
    if encode.returncode != 0 or not output_mp4.exists():
        raise RuntimeError((encode.stderr or "ffmpeg could not join the chunks")[-2000:])
    result.update({
        "ok": True,
        "wall_seconds": round(time.monotonic() - started, 1),
        "mp4_path": str(output_mp4),
        "mp4_bytes": output_mp4.stat().st_size,
    })

    try:
        asset_url = upload_release_asset(release, output_mp4.name, output_mp4)
    except Exception as exc:  # noqa: BLE001 - keep the completed chunks for retry
        return defer(f"آپلود فایل نهایی ناموفق بود ({exc}); در جاب بعدی دوباره تلاش می‌شود.")

    quiet_call(edit_comment, comment_id, success_comment(prompt, cfg, result, asset_url))
    quiet_call(add_labels, number, ["done"])
    quiet_call(remove_label, number, "processing")
    quiet_call(close_issue, number)
    log(f"issue #{number}: multi-minute video done -> {asset_url}")
    telegram_notify_success(origin, number, cfg, result, output_mp4, asset_url)
    for part in part_paths:
        part.unlink(missing_ok=True)
    if audio_path is not None:
        audio_path.unlink(missing_ok=True)
    shutil.rmtree(part_dir, ignore_errors=True)
    return False


def process_resumable_issue(
    issue: dict, cfg: dict, prompt: str, seed: int, origin, deadline: float
) -> bool:
    """Generate and persist Wan-safe chunks for a multi-minute request.

    A worker run can complete as many chunks as its remaining budget allows.
    Each uploaded chunk is immediately durable, so a timeout or a new Actions
    run resumes at the first missing chunk instead of starting over.
    """
    number = int(issue["number"])
    comment_id: int | None = None
    try:
        add_labels(number, ["processing"])
        chunks, _ = split_video_frames(int(cfg["frames"]))
        fingerprint = long_fingerprint(cfg)
        release = ensure_release()
        assets = list_release_assets(release["id"])
        asset_by_name = {asset.get("name"): asset for asset in assets}
        completed = {
            index for index in range(len(chunks))
            if long_chunk_name(number, fingerprint, index) in asset_by_name
        }
        comment_id = post_comment(
            number, long_progress_comment(prompt, cfg, len(completed), len(chunks))
        )

        while True:
            if len(completed) == len(chunks):
                return _finalize_resumable(
                    issue, cfg, prompt, seed, origin, comment_id, release,
                    asset_by_name, chunks, fingerprint, deadline,
                )

            remaining = deadline - time.time()
            # Keep time for final encoding/upload.  Audio is generated once at
            # the end, not once per image chunk.
            reserve = 180.0 + (audio_minutes() * 60.0 if cfg.get("audio") else 0.0)
            if remaining < reserve + 60.0:
                quiet_call(
                    edit_comment, comment_id,
                    long_progress_comment(
                        prompt, cfg, len(completed), len(chunks),
                        note="زمان کافی برای قطعه بعدی نیست؛ در جاب بعدی ادامه می‌دهیم.",
                    ),
                )
                # Keep the processing label so this run can skip ahead to
                # other issues; the next worker run clears stale labels.
                return False

            index = next(i for i in range(len(chunks)) if i not in completed)
            chunk_frames = chunks[index]
            chunk_cfg = dict(cfg)
            chunk_cfg.update({
                "frames": chunk_frames,
                "seconds": round(chunk_frames / cfg["fps"], 2),
                "seed": seed + index,
                # The full-length soundtrack is made only after every chunk is
                # available; this avoids one MusicGen job per image chunk.
                "audio": False,
            })
            chunk_cfg.pop("_keep_avi", None)
            timeout = remaining - reserve
            chunk_path = OUT_DIR / long_chunk_name(number, fingerprint, index)
            chunk_path.parent.mkdir(parents=True, exist_ok=True)
            log(
                f"issue #{number}: resumable chunk {index + 1}/{len(chunks)} "
                f"({chunk_frames} frames), fingerprint {fingerprint}"
            )
            try:
                result = _run_single_generation(
                    output_mp4=chunk_path, timeout=timeout, **chunk_cfg
                )
            except GenerationTimeout as exc:
                quiet_call(
                    edit_comment, comment_id,
                    long_progress_comment(
                        prompt, cfg, len(completed), len(chunks),
                        note=f"مهلت قطعه تمام شد ({exc}); قطعات قبلی محفوظ‌اند و تلاش بعدی از همین قطعه است.",
                    ),
                )
                quiet_call(remove_label, number, "processing")
                return True
            if not result.get("ok"):
                raise RuntimeError(result.get("log_tail") or "chunk generation failed")

            asset_name = long_chunk_name(number, fingerprint, index)
            try:
                asset_url = upload_release_asset(release, asset_name, chunk_path, replace=False)
            except Exception as exc:  # noqa: BLE001 - the generated chunk can be retried
                quiet_call(
                    edit_comment, comment_id,
                    long_progress_comment(
                        prompt, cfg, len(completed), len(chunks),
                        note=f"آپلود قطعه ناموفق بود ({exc}); در جاب بعدی دوباره تلاش می‌شود.",
                    ),
                )
                quiet_call(remove_label, number, "processing")
                return True
            chunk_path.unlink(missing_ok=True)
            asset_by_name[asset_name] = {
                "name": asset_name, "browser_download_url": asset_url,
            }
            completed.add(index)
            quiet_call(
                edit_comment, comment_id,
                long_progress_comment(
                    prompt, cfg, len(completed), len(chunks),
                    note=f"قطعه {index + 1} ذخیره شد؛ ادامه یا مونتاژ نهایی در همین جاب/جاب بعدی انجام می‌شود.",
                ),
            )
    except Exception as exc:  # noqa: BLE001 - report failures while preserving completed chunks
        if comment_id is None:
            comment_id = quiet_call(post_comment, number, start_comment(prompt, cfg))
        _resumable_fail(
            number, comment_id, prompt, cfg, origin,
            f"{type(exc).__name__}: {exc}",
        )
        return False


def process_issue(issue: dict, deadline: float) -> bool:
    """Process one issue. Returns True when the worker should hand off to the next run."""
    number = int(issue["number"])
    try:
        cfg, prompt, seed = config_for_issue(issue)
    except (TypeError, ValueError) as exc:
        quiet_call(
            post_comment, number,
            f"❌ **درخواست نامعتبر:** {exc}\n\nپرامپت و مدت را بررسی کنید.",
        )
        quiet_call(add_labels, number, ["failed"])
        quiet_call(remove_label, number, "processing")
        quiet_call(remove_label, number, "video")
        return False
    origin = telegram_origin(issue)
    if should_resume_long(cfg):
        return process_resumable_issue(issue, cfg, prompt, seed, origin, deadline)

    add_labels(number, ["processing"])
    comment_id = post_comment(number, start_comment(prompt, cfg))
    remaining = deadline - time.time()
    reserve = 180.0 + (audio_minutes() * 60.0 if cfg.get("audio") else 0.0)
    timeout = max(60.0, remaining - reserve)
    output_mp4 = OUT_DIR / f"issue-{number}-seed-{seed}.mp4"
    log(
        f"issue #{number}: start (seed {seed}, {cfg['frames']}f / {cfg['seconds']:g}s, "
        f"audio {cfg['audio']}, timeout {timeout:.0f}s)"
    )
    started = time.time()

    try:
        result = run_generation(output_mp4=output_mp4, timeout=timeout, **cfg)
    except GenerationTimeout as exc:
        log(f"issue #{number}: {exc}; retry in the next run")
        quiet_call(edit_comment, comment_id, timeout_comment(prompt, cfg))
        quiet_call(remove_label, number, "processing")
        return True
    except Exception as exc:  # noqa: BLE001 - report any failure to the issue
        log(f"issue #{number}: error {exc!r}")
        quiet_call(edit_comment, comment_id, failure_comment(prompt, cfg, f"{type(exc).__name__}: {exc}"))
        quiet_call(add_labels, number, ["failed"])
        quiet_call(remove_label, number, "processing")
        quiet_call(remove_label, number, "video")
        telegram_notify_failure(origin, number)
        return False

    wall = time.time() - started
    if result.get("ok"):
        try:
            release = ensure_release()
            asset_url = upload_release_asset(release, output_mp4.name, output_mp4)
        except Exception as exc:  # noqa: BLE001
            log(f"issue #{number}: upload failed {exc!r}")
            quiet_call(edit_comment, comment_id, failure_comment(prompt, cfg, f"upload failed: {exc}"))
            quiet_call(add_labels, number, ["failed"])
            quiet_call(remove_label, number, "processing")
            quiet_call(remove_label, number, "video")
            telegram_notify_failure(origin, number)
            return False
        quiet_call(edit_comment, comment_id, success_comment(prompt, cfg, result, asset_url))
        quiet_call(add_labels, number, ["done"])
        quiet_call(remove_label, number, "processing")
        quiet_call(close_issue, number)
        log(f"issue #{number}: done in {wall:.0f}s -> {asset_url}")
        telegram_notify_success(origin, number, cfg, result, output_mp4, asset_url)
        return False

    detail = result.get("log_tail") or f"sd-cli exited with code {result.get('returncode')}"
    log(f"issue #{number}: generation failed rc={result.get('returncode')}")
    quiet_call(edit_comment, comment_id, failure_comment(prompt, cfg, detail))
    quiet_call(add_labels, number, ["failed"])
    quiet_call(remove_label, number, "processing")
    quiet_call(remove_label, number, "video")
    telegram_notify_failure(origin, number)
    return False


def cmd_worker(args) -> int:
    if not REPO:
        raise SystemExit("GITHUB_REPOSITORY is not set")
    if not TOKEN:
        raise SystemExit("GITHUB_TOKEN is not set")
    budget_min = float(env_str("SEYED_WORK_BUDGET_MINUTES", "340"))
    est_min = float(env_str("SEYED_ESTIMATED_CLIP_MINUTES", "95"))
    poll_s = float(env_str("SEYED_POLL_SECONDS", "60"))
    deadline = time.time() + budget_min * 60
    base_cfg = settings_from_env()

    if not args.no_chain:
        quiet_call(dispatch_next)
    ensure_labels()
    for issue in list_open_issues():
        if "processing" in issue_labels(issue):
            quiet_call(remove_label, int(issue["number"]), "processing")

    tg_on = telegram_enabled()
    stop_poller = threading.Event()
    wake = threading.Event()
    poller = None
    if tg_on:
        # Runs beside generation, so new prompts are queued and confirmed right away.
        poller = threading.Thread(
            target=_telegram_loop, args=(stop_poller, wake),
            name="telegram-poller", daemon=True,
        )
        poller.start()
    if base_cfg["audio"]:
        try:
            ensure_audio_ready()
        except Exception as exc:  # noqa: BLE001 - keep the queue running without sound
            log(f"warning: audio setup failed; videos will be silent this run: {exc!r}")
            os.environ["SEYED_AUDIO"] = "0"
            base_cfg["audio"] = False
    log(
        f"worker started: repo {REPO}, budget {budget_min:.0f} min, "
        f"base clip {est_min:.0f} min for 49 frames, audio {'on' if base_cfg['audio'] else 'off'}, "
        f"telegram {'on' if tg_on else 'off'}"
    )
    while True:
        remaining = deadline - time.time()
        if remaining < 60:
            log("work budget finished; leaving the rest for the next run")
            break
        issue = next_issue()
        if issue is None:
            wake.clear()
            issue = next_issue()
            if issue is None:
                wake.wait(min(poll_s, max(1.0, remaining)))
                continue
        try:
            issue_cfg, _, _ = config_for_issue(issue, base_cfg)
            if should_resume_long(issue_cfg):
                # Resumable requests make their own budget-aware decision and
                # keep a processing label while deferring, so they cannot block
                # other requests or prevent a nearly finished video finalizing.
                needed = 0.0
            else:
                needed = estimate_clip_minutes(
                    int(issue_cfg["frames"]), est_min, base_cfg["audio"]
                )
        except ValueError:
            needed = estimate_clip_minutes(int(base_cfg["frames"]), est_min, base_cfg["audio"])
        if remaining < needed * 60 + 180:
            log(
                f"not enough time for another clip ({remaining / 60:.0f} min left, "
                f"need ~{needed:.0f} + 3); stopping"
            )
            break
        if process_issue(issue, deadline):
            break

    if poller is not None:
        stop_poller.set()
        poller.join(timeout=3)
    if not args.no_chain:
        quiet_call(dispatch_next)
    log("worker stopped")
    return 0


def cmd_dispatch_next(args) -> int:
    dispatch_next(args.branch)
    return 0


FAILED_CONCLUSIONS = {"failure", "timed_out", "startup_failure"}


def consecutive_failure_streak() -> int:
    """Count completed failed worker runs that come right before this run."""
    current_run = os.environ.get("GITHUB_RUN_ID", "").strip()
    runs = _gh_json(
        "GET",
        f"/repos/{REPO}/actions/workflows/{WORKFLOW_FILE}/runs?per_page=30&exclude_pull_requests=true",
        pass_statuses=(200,),
    )
    streak = 0
    for run in runs.get("workflow_runs", []):
        if current_run and str(run.get("id")) == current_run:
            continue
        if run.get("status") != "completed":
            continue
        if run.get("conclusion") in FAILED_CONCLUSIONS:
            streak += 1
        else:
            break
    return streak


def compute_backoff(base: float, cap: float) -> tuple[int, float]:
    try:
        streak = consecutive_failure_streak()
    except Exception as exc:  # noqa: BLE001 - keep the failure path simple
        log(f"warning: could not read run history ({exc}); using base backoff")
        streak = 0
    delay = min(float(base) * (2 ** streak), float(cap))
    return streak, delay


def cmd_backoff(args) -> int:
    base = float(args.base or env_str("SEYED_BACKOFF_BASE_SECONDS", "600"))
    cap = float(args.cap or env_str("SEYED_BACKOFF_MAX_SECONDS", "7200"))
    streak, delay = compute_backoff(base, cap)
    log(
        f"backoff: {streak} previous failed run(s); "
        f"sleeping {delay:.0f}s before the next run starts"
    )
    if args.dry_run:
        return 0
    time.sleep(delay)
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _add_generation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--frames", type=int, default=None, help="4n+1 frames; values are clamped to the configured duration range")
    parser.add_argument("--seconds", type=float, default=None,
                        help=f"video length in seconds (minimum {min_seconds():g}, maximum {max_seconds():g}); overrides --frames")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--decoder", choices=["tae", "vae"], default=None)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="download sd-cli and model files")

    sub.add_parser("audio-setup", help="install the MusicGen venv and download the audio model")

    gen = sub.add_parser("generate", help="generate one long video")
    _add_generation_args(gen)
    gen.add_argument("--output", default=None)
    gen.add_argument("--timeout", type=float, default=None)

    bench = sub.add_parser("bench", help="measure one real benchmark clip on this runner")
    _add_generation_args(bench)

    worker = sub.add_parser("worker", help="run the 24/7 issue-queue worker")
    worker.add_argument("--no-chain", action="store_true", help="do not queue the next run")

    dispatch = sub.add_parser("dispatch-next", help="queue the next worker run")
    dispatch.add_argument("--branch", default=None)

    sub.add_parser("telegram", help="check the Telegram bot and queue new messages once")

    backoff = sub.add_parser("backoff", help="sleep before handing over to the next run")
    backoff.add_argument("--base", type=float, default=None, help="first delay in seconds (default 600)")
    backoff.add_argument("--cap", type=float, default=None, help="maximum delay in seconds (default 7200)")
    backoff.add_argument("--dry-run", action="store_true", help="print the delay and exit")

    args = parser.parse_args(argv)
    handlers = {
        "models": cmd_models,
        "audio-setup": cmd_audio_setup,
        "generate": cmd_generate,
        "bench": cmd_bench,
        "worker": cmd_worker,
        "dispatch-next": cmd_dispatch_next,
        "telegram": cmd_telegram,
        "backoff": cmd_backoff,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

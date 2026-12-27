#!/usr/bin/env python3
"""SeyedVid: 24/7 CPU video worker for GitHub Actions.

Pipeline:
  GitHub Issue (label `video`)
    -> Wan 2.1 T2V 1.3B (4-step distilled GGUF, lightx2v) via stable-diffusion.cpp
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
MAX_SECONDS_DEFAULT = 5.0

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

def _gh(method, path, *, data=None, raw=None, content_type=None,
        pass_statuses=(200, 201, 204), timeout=60):
    url = path if path.startswith("http") else API_BASE + path
    headers = {
        "Accept": "application/vnd.github+json",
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


def max_seconds() -> float:
    return float(env_str("SEYED_MAX_SECONDS", str(MAX_SECONDS_DEFAULT)))


def clamp_seconds(seconds: float) -> tuple[float, str | None]:
    """Limit a requested duration to 1..SEYED_MAX_SECONDS; return a note when clamped."""
    value = float(seconds)
    top = max_seconds()
    if value < 1:
        return 1.0, "مدت به ۱ ثانیه محدود شد (کمینه)."
    if value > top:
        return top, f"مدت به {top:g} ثانیه محدود شد (بیشینه)."
    return value, None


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
    if raw_seconds:
        seconds, _ = clamp_seconds(float(raw_seconds))
        frames = seconds_to_frames(seconds, fps)
    else:
        frames = int(env_str("SEYED_FRAMES", "49"))
    if frames < 5 or (frames - 1) % 4 != 0:
        raise ValueError(f"frames must be 4n+1 (33, 49, 65, 81), got {frames}")
    return {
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
    }


def _merge_generation_args(cfg: dict, args) -> dict:
    """Overlay CLI arguments on env settings; --seconds wins over --frames."""
    for key in ("prompt", "seed", "frames", "steps", "width", "height", "fps", "decoder"):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    seconds = getattr(args, "seconds", None)
    if seconds is not None:
        clamped, _ = clamp_seconds(seconds)
        cfg["frames"] = seconds_to_frames(clamped, cfg["fps"])
    cfg["seconds"] = round((cfg["frames"] - 1) / cfg["fps"], 2)
    return cfg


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


def synthesize_audio(prompt: str, seconds: float, output_wav: Path, seed: int | None = None) -> dict:
    """Generate a soundtrack WAV for the clip (MusicGen). Raises on failure."""
    if not _audio_python().exists() or not _audio_model_cached(audio_model_name()):
        ensure_audio_ready()
    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    # A little extra so the ffmpeg fade-out lands inside the audio.
    gen_seconds = min(max(float(seconds) + 0.5, 1.0), 16.0)
    started = time.time()
    res = _run_audio(
        [
            "generate", "--model", audio_model_name(), "--prompt", audio_prompt(prompt),
            "--seconds", f"{gen_seconds:.2f}", "--output", str(out), "--seed", str(seed or 0),
        ],
        timeout=1200,
    )
    if res.returncode != 0 or not out.exists():
        detail = (res.stderr or res.stdout or "").strip()[-600:]
        raise RuntimeError(f"audio generation failed: {detail}")
    log(f"audio ready in {time.time() - started:.1f}s: {out.name} ({out.stat().st_size / 1e6:.2f} MB)")
    return {"path": str(out), "seconds": round(time.time() - started, 1), "bytes": out.stat().st_size}


def run_generation(*, output_mp4: Path, timeout: float | None = None, **cfg) -> dict:
    """Generate one clip. Returns a result dict with ok=True/False.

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
        "-pix_fmt", "yuv420p", "-shortest", "-movflags", "+faststart", str(output_mp4),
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


def upload_release_asset(release: dict, name: str, path: Path) -> str:
    release_id = release["id"]
    assets = _gh_json("GET", f"/repos/{REPO}/releases/{release_id}/assets?per_page=100")
    for asset in assets:
        if asset.get("name") == name:
            _gh("DELETE", f"/repos/{REPO}/releases/assets/{asset['id']}", pass_statuses=(204, 404))
    query = urllib.parse.urlencode({"name": name})
    _, payload = _gh(
        "POST",
        f"{UPLOADS_BASE}/repos/{REPO}/releases/{release_id}/assets?{query}",
        raw=Path(path).read_bytes(),
        content_type="video/mp4",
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
    match = re.search(r"\d+(?:\.\d+)?", normalize_digits(text or ""))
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


def _prompt_block(prompt: str) -> str:
    return f"<details><summary>پرامپت</summary>\n\n{prompt}\n\n</details>"


def _audio_line(cfg: dict, result: dict | None = None) -> str:
    if not cfg.get("audio"):
        return "بی‌صدا"
    if result is not None and result.get("audio"):
        return f"دارد (MusicGen، {result['audio'].get('seconds', 0):.0f} ثانیه)"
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


def success_comment(prompt: str, cfg: dict, result: dict, url: str) -> str:
    timings = result.get("timings") or {}
    sampling = next((v for k, v in timings.items() if "sampling" in k.lower()), None)
    decode = next((v for k, v in timings.items() if "decode" in k.lower()), None)
    parts = [f"کل: {result['wall_seconds']:.0f} ثانیه"]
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
# Duration suffix at the end of a Telegram message: "5s", "5 seconds", "5 ثانیه".
TG_SECONDS_RE = re.compile(
    r"(?:^|\s)(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds|ثانیه)\s*[.!]?\s*$", re.I
)

WELCOME_TEXT = (
    "سلام! 👋\n"
    "پرامپت ویدیو را به‌صورت یک پیام متنی بفرست (انگلیسی بهترین نتیجه را می‌دهد).\n"
    "ویدیو با صدا (موسیقی و افکت متناسب با صحنه) ساخته می‌شود و همین‌جا برایت فرستاده می‌شود.\n"
    "مدت ویدیو پیش‌فرض ۳ ثانیه است. برای مدت دیگر، آخر پیام بنویس «5s» یا «5 ثانیه» (۱ تا ۵ ثانیه).\n"
    "ساخت هر ویدیو ممکن است از چند دقیقه تا چند ساعت طول بکشد؛ درخواست‌ها به ترتیب در صف می‌مانند.\n"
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
        _telegram_upload_video(chat_id, mp4_path, caption, reply_to=reply_to)
        return
    telegram_send_message(chat_id, caption + ("\n" + url if url else ""), reply_to=reply_to)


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
                quiet_call(telegram_send_message, chat_id, WELCOME_TEXT.format(chat_id=chat_id), reply_to=message_id)
            elif head == "/id":
                quiet_call(telegram_send_message, chat_id, f"chat id: {chat_id}", reply_to=message_id)
            continue
        seconds: float | None = None
        seconds_note: str | None = None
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


def process_issue(issue: dict, deadline: float) -> bool:
    """Process one issue. Returns True if it hit the job time budget (stop the loop)."""
    number = int(issue["number"])
    cfg = settings_from_env()
    prompt, seed, seconds = parse_issue(issue)
    cfg["prompt"] = prompt
    cfg["seed"] = seed
    cfg["seconds_note"] = None
    if seconds is not None:
        value, cfg["seconds_note"] = clamp_seconds(seconds)
        cfg["frames"] = seconds_to_frames(value, cfg["fps"])
    cfg["seconds"] = round((cfg["frames"] - 1) / cfg["fps"], 2)
    origin = telegram_origin(issue)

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
    budget_min = float(env_str("SEYED_WORK_BUDGET_MINUTES", "330"))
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
        need_frames = base_cfg["frames"]
        try:
            _, _, want_seconds = parse_issue(issue)
        except ValueError:
            want_seconds = None
        if want_seconds is not None:
            need_frames = seconds_to_frames(clamp_seconds(want_seconds)[0], base_cfg["fps"])
        needed = estimate_clip_minutes(need_frames, est_min, base_cfg["audio"])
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
    parser.add_argument("--frames", type=int, default=None, help="4n+1: 33, 49, 65, 81")
    parser.add_argument("--seconds", type=float, default=None,
                        help="clip length in seconds (1-5); overrides --frames")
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

    gen = sub.add_parser("generate", help="generate one clip")
    _add_generation_args(gen)
    gen.add_argument("--output", default=None)
    gen.add_argument("--timeout", type=float, default=None)

    bench = sub.add_parser("bench", help="measure one real clip on this runner")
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

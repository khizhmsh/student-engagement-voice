
import subprocess
import os
import platform
import shutil
from pathlib import Path

from seva.logging.logging_utils import get_logger


logger = get_logger(__name__)


def extract_audio(video_path: str, output_dir: str = "results/audio", skip_if_exists: bool = True) -> str:
    """
    Extract audio from video file using ffmpeg. Returns path to extracted wav file.
    """
    video_path = str(video_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    base = Path(video_path).stem
    audio_path = str(output_path / f"{base}.wav")
    if skip_if_exists and Path(audio_path).is_file():
        logger.info("Using cached audio: %s", audio_path)
        return audio_path
    ffmpeg_path = find_ffmpeg()
    cmd = [
        ffmpeg_path, "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path
    ]
    logger.info("Extracting audio: input=%s output=%s", video_path, audio_path)
    _run_ffmpeg(cmd)
    logger.info("Audio extracted: %s", audio_path)
    return audio_path

def convert_to_mp3(audio_path: str, output_dir: str = None, skip_if_exists: bool = True) -> str:
    """
    Convert audio file to mp3 format using ffmpeg. Returns path to mp3 file.
    """
    audio_path = str(audio_path)
    base = Path(audio_path).stem
    if output_dir is None:
        output_path = Path(audio_path).parent
    else:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    mp3_path = str(output_path / f"{base}.mp3")
    if skip_if_exists and Path(mp3_path).is_file():
        logger.info("Using cached mp3: %s", mp3_path)
        return mp3_path
    ffmpeg_path = find_ffmpeg()
    cmd = [
        ffmpeg_path, "-y", "-i", audio_path,
        "-codec:a", "libmp3lame", "-ar", "16000", "-ac", "1", mp3_path
    ]
    logger.info("Converting audio to mp3: input=%s output=%s", audio_path, mp3_path)
    _run_ffmpeg(cmd)
    logger.info("Audio converted to mp3: %s", mp3_path)
    return mp3_path

def find_ffmpeg() -> str:
    """
    Find ffmpeg binary in PATH or in local ./tools folder. Returns path to ffmpeg.
    """
    ffmpeg_name = "ffmpeg.exe" if platform.system() == "Windows" else "ffmpeg"
    ffmpeg_path = shutil.which(ffmpeg_name)
    if ffmpeg_path:
        return ffmpeg_path
    # Try local tools folder at project root
    local_ffmpeg = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools", ffmpeg_name)
    )
    if os.path.exists(local_ffmpeg):
        return local_ffmpeg
    raise FileNotFoundError(f"{ffmpeg_name} not found in PATH or in 'tools' folder.")


def _run_ffmpeg(cmd):
    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.CalledProcessError as exc:
        stderr = _compact_ffmpeg_stderr(exc.stderr or "")
        logger.error("ffmpeg failed with code %s", exc.returncode)
        if stderr:
            logger.error("ffmpeg stderr:\n%s", stderr)
        raise


def _compact_ffmpeg_stderr(stderr: str) -> str:
    noisy_prefixes = (
        "ffmpeg version",
        "built with",
        "configuration:",
        "libav",
        "libsw",
        "libpostproc",
    )
    lines = []
    for line in stderr.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(stripped.startswith(prefix) for prefix in noisy_prefixes):
            continue
        lines.append(stripped)
    return "\n".join(lines[-8:])

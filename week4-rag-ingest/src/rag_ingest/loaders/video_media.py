from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

from rag_ingest.naming import safe_segment


@dataclass(frozen=True)
class VideoProbe:
    duration: float
    width: int
    height: int
    fps: float
    video_codec: str
    audio_codec: str | None
    sample_rate: int | None
    channels: int | None


@dataclass(frozen=True)
class ExtractedFrame:
    timestamp: float
    path: str


@dataclass(frozen=True)
class KeyframeExtraction:
    frames: list[ExtractedFrame]
    candidate_count: int


def _run(args: list[str], *, tool_name: str) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            f"{tool_name} 执行失败 [{result.returncode}]: {message[-1200:]}"
        )
    return result


def _parse_fps(value: str) -> float:
    if not value:
        return 0.0
    fraction = Fraction(value)
    return float(fraction) if fraction else 0.0


def probe_video(path: Path) -> VideoProbe:
    """用 ffprobe 读取视频时长、画面和音频参数。"""
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            (
                "format=duration:"
                "stream=codec_type,codec_name,width,height,"
                "r_frame_rate,sample_rate,channels"
            ),
            "-of",
            "json",
            str(path),
        ],
        tool_name="ffprobe",
    )
    data = json.loads(result.stdout)

    streams = data.get("streams", [])
    video_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "video"),
        None,
    )
    if video_stream is None:
        raise ValueError("视频中没有视频流")

    audio_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "audio"),
        None,
    )

    return VideoProbe(
        duration=float(data.get("format", {}).get("duration") or 0.0),
        width=int(video_stream.get("width") or 0),
        height=int(video_stream.get("height") or 0),
        fps=_parse_fps(str(video_stream.get("r_frame_rate") or "0/1")),
        video_codec=str(video_stream.get("codec_name") or ""),
        audio_codec=(
            str(audio_stream.get("codec_name") or "")
            if audio_stream is not None
            else None
        ),
        sample_rate=(
            int(audio_stream.get("sample_rate") or 0)
            if audio_stream is not None
            else None
        ),
        channels=(
            int(audio_stream.get("channels") or 0)
            if audio_stream is not None
            else None
        ),
    )


def extract_audio(video_path: Path, target: Path) -> Path:
    """抽取 16kHz、单声道、16bit PCM WAV，供 ASR 使用。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.part")

    try:
        _run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                str(temp),
            ],
            tool_name="ffmpeg",
        )
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)

    return target


def audio_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wav:
        return wav.getnframes() / float(wav.getframerate())


def extract_keyframes(
    video_path: Path,
    output_root: Path,
    *,
    doc_id: str,
    fps: float,
    interval_sec: float = 30.0,
    scene_threshold: float | None = 0.35,
    max_frames: int = 50,
) -> KeyframeExtraction:
    """抽取场景变化帧，并以固定间隔补帧，最后按预算均匀缩减。"""
    if fps <= 0:
        raise ValueError("fps 必须大于 0")
    if interval_sec <= 0:
        raise ValueError("interval_sec 必须大于 0")
    if max_frames <= 0:
        raise ValueError("max_frames 必须大于 0")

    step_frames = max(1, round(fps * interval_sec))
    periodic = f"not(mod(n,{step_frames}))"

    if scene_threshold is None:
        select_expr = periodic
    else:
        select_expr = (
            f"gt(scene,{scene_threshold:.4f})+{periodic}"
        )

    output_dir = output_root.resolve() / "assets" / safe_segment(doc_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="rag-video-frames-") as temp_name:
        temp_dir = Path(temp_name)
        _run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video_path),
                "-vf",
                f"select='{select_expr}'",
                "-fps_mode",
                "vfr",
                "-frame_pts",
                "1",
                "-q:v",
                "3",
                str(temp_dir / "candidate_%010d.jpg"),
            ],
            tool_name="ffmpeg",
        )

        candidates: list[tuple[int, float, Path]] = []

        for file in temp_dir.glob("candidate_*.jpg"):
            try:
                pts = int(file.stem.rsplit("_", 1)[-1])
            except ValueError:
                continue
            candidates.append((pts, pts / fps, file))

        candidates.sort(key=lambda item: item[0])
        candidate_count = len(candidates)

        if not candidates:
            return KeyframeExtraction(frames=[], candidate_count=0)

        if candidate_count > max_frames:
            if max_frames == 1:
                positions = [0]
            else:
                positions = sorted(
                    {
                        round(i * (candidate_count - 1) / (max_frames - 1))
                        for i in range(max_frames)
                    }
                )
            candidates = [candidates[position] for position in positions]

        frames: list[ExtractedFrame] = []

        for index, (_, timestamp, source_file) in enumerate(candidates):
            relative_path = (
                f"assets/{safe_segment(doc_id)}/frame_{index:04d}.jpg"
            )
            target = output_root.resolve() / relative_path
            shutil.copyfile(source_file, target)

            frames.append(
                ExtractedFrame(
                    timestamp=round(timestamp, 3),
                    path=relative_path,
                )
            )

        return KeyframeExtraction(
            frames=frames,
            candidate_count=candidate_count,
        )

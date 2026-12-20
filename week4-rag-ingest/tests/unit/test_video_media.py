from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import wave

import pytest

from rag_ingest.loaders.video_media import (
    audio_duration,
    extract_audio,
    extract_keyframes,
    probe_video,
)


HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
pytestmark = pytest.mark.skipif(
    not HAS_FFMPEG,
    reason="需要 ffmpeg 和 ffprobe",
)


def make_test_video(path: Path) -> None:
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x90:rate=25:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_probe_video_reads_media_info(tmp_path: Path) -> None:
    source = tmp_path / "demo.mp4"
    make_test_video(source)

    info = probe_video(source)

    assert 1.8 <= info.duration <= 2.2
    assert info.width == 160
    assert info.height == 90
    assert 24.0 <= info.fps <= 26.0
    assert info.video_codec == "h264"
    assert info.audio_codec == "aac"
    assert info.sample_rate == 48000


def test_extract_audio_normalizes_to_16k_mono(tmp_path: Path) -> None:
    source = tmp_path / "demo.mp4"
    make_test_video(source)
    target = tmp_path / "audio.wav"

    result = extract_audio(source, target)

    assert result == target
    assert target.is_file()

    with wave.open(str(target), "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2

    assert 1.8 <= audio_duration(target) <= 2.2


def test_extract_keyframes_returns_ordered_assets(
    tmp_path: Path,
) -> None:
    source = tmp_path / "demo.mp4"
    make_test_video(source)
    output_root = tmp_path / "output"

    result = extract_keyframes(
        source,
        output_root,
        doc_id="video-demo",
        fps=25.0,
        interval_sec=1.0,
        scene_threshold=None,
        max_frames=10,
    )

    assert result.candidate_count >= 2
    assert len(result.frames) >= 2
    assert [frame.timestamp for frame in result.frames] == sorted(
        frame.timestamp for frame in result.frames
    )

    for frame in result.frames:
        target = output_root / frame.path
        assert target.is_file()
        assert target.stat().st_size > 0
        assert frame.path.startswith("assets/video-demo/frame_")


def test_extract_keyframes_downsamples_to_limit(
    tmp_path: Path,
) -> None:
    source = tmp_path / "demo.mp4"
    make_test_video(source)

    result = extract_keyframes(
        source,
        tmp_path / "output",
        doc_id="video-limit",
        fps=25.0,
        interval_sec=1.0,
        scene_threshold=None,
        max_frames=1,
    )

    assert result.candidate_count >= 2
    assert len(result.frames) == 1
    assert result.frames[0].timestamp == 0.0

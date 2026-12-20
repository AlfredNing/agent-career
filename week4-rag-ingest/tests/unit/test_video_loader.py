from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import wave

import pytest

from rag_ingest.loaders.video import VideoLoader
from rag_ingest.transcriber import TranscriptSegment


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


class FakeTranscriber:
    name = "fake-asr"

    def __init__(self) -> None:
        self.wav_format: tuple[int, int, int] | None = None

    def transcribe(
        self,
        wav_path: Path,
        *,
        on_progress: object = None,
    ) -> list[TranscriptSegment]:
        with wave.open(str(wav_path), "rb") as wav:
            self.wav_format = (
                wav.getframerate(),
                wav.getnchannels(),
                wav.getsampwidth(),
            )

        if callable(on_progress):
            on_progress(0.5)
            on_progress(1.0)

        return [
            TranscriptSegment(0.2, 0.7, "第一句"),
            TranscriptSegment(0.8, 1.3, "第二句"),
        ]


def test_video_loader_merges_transcript_and_keyframes(
    tmp_path: Path,
) -> None:
    source = tmp_path / "demo.mp4"
    make_test_video(source)
    output_root = tmp_path / "output"
    transcriber = FakeTranscriber()

    document = VideoLoader(
        output_root,
        transcriber=transcriber,
        interval_sec=1.0,
        scene_threshold=None,
        max_keyframes=10,
    ).load(
        source,
        doc_id="video-demo",
        source_path="data/raw/demo.mp4",
    )

    assert transcriber.wav_format == (16000, 1, 2)
    assert document.doc_type == "video"
    assert document.metadata["duration_seconds"] >= 1.8
    assert document.metadata["transcript_segment_count"] == 1
    assert document.metadata["keyframe_count"] >= 2

    transcript_blocks = [
        block
        for block in document.blocks
        if block.type == "transcript"
    ]
    image_blocks = [
        block
        for block in document.blocks
        if block.type == "image"
    ]

    assert len(transcript_blocks) == 1
    assert transcript_blocks[0].content == "第一句 第二句"
    assert transcript_blocks[0].source_kind == "asr"
    assert transcript_blocks[0].timestamp == [0.2, 1.3]

    assert len(image_blocks) >= 2
    assert all(block.caption is None for block in image_blocks)
    assert all(
        block.source_kind == "caption" for block in image_blocks
    )

    timestamps = [
        block.timestamp[0]
        for block in document.blocks
        if block.timestamp is not None
    ]
    assert timestamps == sorted(timestamps)

    for asset in document.assets:
        assert (output_root / asset.path).is_file()

    assert not (
        output_root / ".work" / "video-demo" / "audio.wav"
    ).exists()


def test_video_loader_warns_when_asr_disabled(
    tmp_path: Path,
) -> None:
    source = tmp_path / "demo.mp4"
    make_test_video(source)
    output_root = tmp_path / "output"

    document = VideoLoader(
        output_root,
        transcriber=None,
        interval_sec=1.0,
        scene_threshold=None,
        max_keyframes=10,
    ).load(
        source,
        doc_id="video-no-asr",
        source_path="data/raw/demo.mp4",
    )

    warning_codes = [
        warning.code
        for warning in document.parse_meta.warnings
    ]
    assert "VIDEO_ASR_DISABLED" in warning_codes
    assert all(block.type == "image" for block in document.blocks)

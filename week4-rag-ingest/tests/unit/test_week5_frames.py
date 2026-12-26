from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pymupdf
import pytest

from rag_ingest.week5_frames import extract_frame_at

HAS_FFMPEG = bool(shutil.which("ffmpeg"))
pytestmark = pytest.mark.skipif(
    not HAS_FFMPEG,
    reason="需要 ffmpeg",
)


def make_landscape_video(path: Path) -> None:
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
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_extract_frame_compresses_short_side(
        tmp_path: Path,
) -> None:
    source = tmp_path / "demo.mp4"
    make_landscape_video(source)
    target = tmp_path / "output" / "chunk_0000.jpg"

    result = extract_frame_at(
        source,
        timestamp=1.0,
        target=target,
        short_side=64,
    )

    assert result == target
    assert target.is_file()
    assert target.stat().st_size > 0

    pixmap = pymupdf.Pixmap(str(target))
    assert min(pixmap.width, pixmap.height) == 64
    assert pixmap.width > pixmap.height
    assert pixmap.width / pixmap.height == pytest.approx(
        160 / 90,
        rel=0.02,
    )


def test_extract_frame_rejects_negative_timestamp(
        tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="不能小于 0"):
        extract_frame_at(
            tmp_path / "fake.mp4",
            timestamp=-1.0,
            target=tmp_path / "frame.jpg",
        )

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from rag_ingest.loaders.video_media import probe_video
from rag_ingest.scene_detector import (
    Scene,
    detect_scenes,
    parse_scene_cuts,
)

HAS_FFMPEG = bool(
    shutil.which("ffmpeg")
    and shutil.which("ffprobe")
)
pytestmark = pytest.mark.skipif(
    not HAS_FFMPEG,
    reason="需要 ffmpeg 和 ffprobe",
)


def test_parse_scene_cuts_filters_edges_and_duplicates() -> None:
    stderr = """
    [Parsed_showinfo_1] pts_time:0.1
    [Parsed_showinfo_1] pts_time:5.2
    [Parsed_showinfo_1] pts_time:5.2
    [Parsed_showinfo_1] pts_time:12.4
    [Parsed_showinfo_1] pts_time:59.9
    """

    cuts = parse_scene_cuts(
        stderr,
        duration=60.0,
        edge_margin=0.5,
    )

    assert cuts == [5.2, 12.4]


def make_two_scene_video(path: Path) -> None:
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
            "color=c=red:size=160x90:rate=25:duration=2",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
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


def test_detect_scenes_returns_ordered_intervals(
        tmp_path: Path,
) -> None:
    source = tmp_path / "two-scenes.mp4"
    make_two_scene_video(source)
    info = probe_video(source)

    scenes = detect_scenes(
        source,
        duration=info.duration,
        threshold=0.3,
    )

    assert len(scenes) >= 2
    assert scenes[0].start == 0.0
    assert scenes[-1].end == pytest.approx(info.duration, abs=0.05)

    for current, following in zip(scenes, scenes[1:]):
        assert current.end == following.start
        assert isinstance(current, Scene)


from types import SimpleNamespace
from pathlib import Path
import subprocess

from rag_ingest.scene_detector import detect_scenes


def test_detect_scenes_builds_intervals_from_ffmpeg_output(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_result = SimpleNamespace(
        returncode=0,
        stderr="""
        [Parsed_showinfo] pts_time:5.2
        [Parsed_showinfo] pts_time:12.4
        """,
    )

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: fake_result,
    )

    scenes = detect_scenes(
        Path("fake.mp4"),
        duration=20.0,
        threshold=0.5,
        edge_margin=0.5,
    )

    assert [(s.start, s.end) for s in scenes] == [
        (0.0, 5.2),
        (5.2, 12.4),
        (12.4, 20.0),
    ]


from types import SimpleNamespace
from pathlib import Path
import subprocess

from rag_ingest.scene_detector import detect_scenes


def test_detect_scenes_builds_intervals_from_ffmpeg_output(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_result = SimpleNamespace(
        returncode=0,
        stderr="""
        [Parsed_showinfo] pts_time:5.2
        [Parsed_showinfo] pts_time:12.4
        """,
    )

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: fake_result,
    )

    scenes = detect_scenes(
        Path("fake.mp4"),
        duration=20.0,
        threshold=0.5,
        edge_margin=0.5,
    )

    assert [(s.start, s.end) for s in scenes] == [
        (0.0, 5.2),
        (5.2, 12.4),
        (12.4, 20.0),
    ]

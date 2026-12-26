from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
import shutil

import pytest

from rag_ingest.loaders.video_media import probe_video
from rag_ingest.scene_detector import detect_scenes

HAS_FFMPEG = bool(
    shutil.which("ffmpeg")
    and shutil.which("ffprobe")
)

VIDEO_DIR = Path(
    os.environ.get(
        "WEEK5_VIDEO_DIR",
        "/Users/nq/Documents/build/第五课-课后作业/作业资料",
    )
)
VIDEO = VIDEO_DIR / "履行-第一季01集.mp4"


@pytest.mark.integration
def test_scene_detection_on_real_video() -> None:
    # uv run pytest tests/integration/test_week5_scene_detector.py -s -rs -q
    if not HAS_FFMPEG:
        pytest.skip("需要 ffmpeg 和 ffprobe")
    if not VIDEO.is_file():
        pytest.skip(f"找不到大视频文件: {VIDEO}")

    info = probe_video(VIDEO)
    scenes = detect_scenes(
        VIDEO,
        duration=info.duration,
        threshold=0.5,
    )
    scene_data = [asdict(scene) for scene in scenes]
    print(
        json.dumps(
            scene_data,
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    durations = [scene.duration for scene in scenes]

    assert len(scenes) >= 10
    assert scenes[0].start == 0.0
    assert scenes[-1].end == pytest.approx(
        info.duration,
        abs=0.05,
    )

    for current, following in zip(scenes, scenes[1:]):
        assert current.end == following.start

    assert sum(duration < 3 for duration in durations) >= 1
    assert sum(duration > 30 for duration in durations) >= 1

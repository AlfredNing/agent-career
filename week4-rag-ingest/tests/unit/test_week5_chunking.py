from __future__ import annotations

import pytest

from rag_ingest.scene_detector import Scene
from rag_ingest.week5_chunking import normalize_scene_windows
from rag_ingest.scene_detector import Scene
from rag_ingest.transcriber import TranscriptSegment
from rag_ingest.week5_chunking import (
    FrameDescription,
    build_video_chunks,
    normalize_scene_windows,
)


def test_long_scene_is_split_evenly() -> None:
    scenes = [Scene(0.0, 65.0)]

    windows = normalize_scene_windows(scenes)

    assert len(windows) == 3
    assert windows[0].start == 0.0
    assert windows[-1].end == 65.0

    for window in windows:
        assert 3.0 <= window.duration <= 30.0


def test_short_scenes_are_merged() -> None:
    scenes = [
        Scene(0.0, 1.0),
        Scene(1.0, 2.0),
        Scene(2.0, 12.0),
        Scene(12.0, 42.0),
    ]

    windows = normalize_scene_windows(scenes)

    assert [(window.start, window.end) for window in windows] == [
        (0.0, 12.0),
        (12.0, 42.0),
    ]


def test_isolated_short_scene_is_rebalanced() -> None:
    scenes = [
        Scene(0.0, 29.0),
        Scene(29.0, 31.0),
        Scene(31.0, 60.0),
    ]

    windows = normalize_scene_windows(scenes)

    assert len(windows) == 3
    assert [(window.start, window.end) for window in windows] == [
        (0.0, 15.5),
        (15.5, 31.0),
        (31.0, 60.0),
    ]

    for window in windows:
        assert 3.0 <= window.duration <= 30.0


def test_all_windows_cover_timeline_without_gaps() -> None:
    scenes = [
        Scene(0.0, 1.2),
        Scene(1.2, 9.0),
        Scene(9.0, 50.0),
        Scene(50.0, 52.0),
        Scene(52.0, 90.0),
    ]

    windows = normalize_scene_windows(scenes)

    assert windows[0].start == 0.0
    assert windows[-1].end == 90.0

    for current, following in zip(windows, windows[1:]):
        assert current.end == pytest.approx(following.start, abs=1e-6)

    for window in windows:
        assert 3.0 <= window.duration <= 30.0


def test_transcript_uses_midpoint_to_choose_window() -> None:
    windows = [
        Scene(0.0, 12.0),
        Scene(12.0, 40.0),
    ]
    transcripts = [
        TranscriptSegment(1.0, 4.0, "第一句"),
        TranscriptSegment(5.0, 11.0, "第二句"),
        TranscriptSegment(10.0, 14.0, "跨越边界"),
        TranscriptSegment(15.0, 20.0, "第三句"),
    ]
    frames = {
        0: [
            FrameDescription(
                asset_path="assets/scene_0.jpg",
                text="画面 A",
            )
        ],
        1: [
            FrameDescription(
                asset_path="assets/scene_1.jpg",
                text="画面 B",
            )
        ],
    }

    chunks = build_video_chunks(
        doc_id="video-001",
        title="测试视频",
        windows=windows,
        transcripts=transcripts,
        frames_by_window=frames,
    )

    assert len(chunks) == 2

    assert chunks[0].text == "第一句 第二句 [画面] 画面 A"
    assert chunks[1].text == "跨越边界 第三句 [画面] 画面 B"

    assert chunks[0].time == (0.0, 12.0)
    assert chunks[1].time == (12.0, 40.0)

    assert chunks[0].chunk_id == "video-001-0000"
    assert chunks[1].chunk_id == "video-001-0001"

    assert chunks[0].embed_text == (
        "测试视频\n"
        "第一句 第二句 [画面] 画面 A"
    )

    assert chunks[0].asset_paths == ("assets/scene_0.jpg",)
    assert chunks[1].asset_paths == ("assets/scene_1.jpg",)


def test_empty_window_is_skipped_and_ids_stay_continuous() -> None:
    windows = [
        Scene(0.0, 5.0),
        Scene(5.0, 10.0),
        Scene(10.0, 15.0),
    ]
    transcripts = [
        TranscriptSegment(11.0, 14.0, "第三段"),
    ]

    chunks = build_video_chunks(
        doc_id="video-002",
        title="测试视频",
        windows=windows,
        transcripts=transcripts,
    )

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "video-002-0000"
    assert chunks[0].chunk_index == 0
    assert chunks[0].time == (10.0, 15.0)

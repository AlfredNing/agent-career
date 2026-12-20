from __future__ import annotations

from rag_ingest.segmenter import PauseSegmenter
from rag_ingest.transcriber import TranscriptSegment


def test_segmenter_merges_short_pause_segments() -> None:
    segments = [
        TranscriptSegment(0.0, 2.0, "第一句话"),
        TranscriptSegment(2.5, 4.0, "第二句话"),
    ]
    result = PauseSegmenter(
        max_gap=1.0,
        max_chars=100,
        max_sec=60.0,
        min_chars=1,
    ).segment(segments)

    assert result == [
        TranscriptSegment(
            start=0.0,
            end=4.0,
            text="第一句话 第二句话",
        )
    ]


def test_segmenter_splits_at_max_chars_including_join_space() -> None:
    segments = [
        TranscriptSegment(0.0, 2.0, "12345"),
        TranscriptSegment(2.1, 4.0, "67890"),
    ]
    result = PauseSegmenter(
        max_gap=5.0,
        max_chars=10,
        max_sec=60.0,
        min_chars=0,
    ).segment(segments)

    assert len(result) == 2
    assert result[0].text == "12345"
    assert result[1].text == "67890"


def test_segmenter_splits_when_combined_span_exceeds_limit() -> None:
    segments = [
        TranscriptSegment(0.0, 30.0, "AAAAAAAAAAAA"),
        TranscriptSegment(31.0, 61.0, "BBBBBBBBBBBB"),
    ]
    result = PauseSegmenter(
        max_gap=5.0,
        max_chars=100,
        max_sec=60.0,
        min_chars=0,
    ).segment(segments)

    assert len(result) == 2


def test_short_tail_is_not_remerged_if_it_breaks_max_sec() -> None:
    segments = [
        TranscriptSegment(0.0, 59.0, "A" * 20),
        TranscriptSegment(59.5, 61.0, "short"),
    ]
    result = PauseSegmenter(
        max_gap=2.0,
        max_chars=100,
        max_sec=60.0,
        min_chars=12,
    ).segment(segments)

    assert len(result) == 2

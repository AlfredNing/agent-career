from __future__ import annotations

import math
from dataclasses import dataclass

from rag_ingest.scene_detector import Scene
from rag_ingest.transcriber import TranscriptSegment


def _split_long_interval(
        start: float,
        end: float,
        *,
        max_sec: float,
) -> list[Scene]:
    duration = end - start
    if duration <= 0:
        return []

    if duration <= max_sec:
        return [Scene(start=start, end=end)]

    count = math.ceil(duration / max_sec)
    step = duration / count

    return [
        Scene(
            start=start + index * step,
            end=start + (index + 1) * step,
        )
        for index in range(count)
    ]


def _merge_short_windows(
        windows: list[Scene],
        *,
        min_sec: float,
        max_sec: float,
) -> list[Scene]:
    if not windows:
        return []

    ordered = sorted(windows, key=lambda scene: scene.start)
    merged: list[Scene] = []
    current = ordered[0]

    for following in ordered[1:]:
        combined = Scene(
            start=current.start,
            end=following.end,
        )

        should_merge = (
                               current.duration < min_sec
                               or following.duration < min_sec
                       ) and combined.duration <= max_sec

        if should_merge:
            current = combined
        else:
            merged.append(current)
            current = following

    merged.append(current)
    return merged


def _repair_isolated_short_window(
        windows: list[Scene],
        *,
        min_sec: float,
        max_sec: float,
) -> list[Scene]:
    """处理夹在两个长场景之间、又无法直接合并的短窗口。"""
    repaired = list(windows)

    while True:
        short_index = next(
            (
                index
                for index, window in enumerate(repaired)
                if window.duration < min_sec
            ),
            None,
        )

        if short_index is None or len(repaired) == 1:
            return repaired

        if short_index > 0:
            left_index = short_index - 1
            right_index = short_index
        else:
            left_index = 0
            right_index = 1

        start = repaired[left_index].start
        end = repaired[right_index].end
        replacement = _split_long_interval(
            start,
            end,
            max_sec=max_sec,
        )

        repaired[left_index:right_index + 1] = replacement


def normalize_scene_windows(
        scenes: list[Scene],
        *,
        min_sec: float = 3.0,
        max_sec: float = 30.0,
) -> list[Scene]:
    """把原始 scene 调整为尽可能满足 3～30 秒的窗口。"""
    if min_sec <= 0 or max_sec <= 0:
        raise ValueError("min_sec 和 max_sec 必须大于 0")
    if min_sec >= max_sec:
        raise ValueError("min_sec 必须小于 max_sec")

    split: list[Scene] = []

    for scene in sorted(scenes, key=lambda item: item.start):
        split.extend(
            _split_long_interval(
                scene.start,
                scene.end,
                max_sec=max_sec,
            )
        )

    merged = _merge_short_windows(
        split,
        min_sec=min_sec,
        max_sec=max_sec,
    )

    return _repair_isolated_short_window(
        merged,
        min_sec=min_sec,
        max_sec=max_sec,
    )


@dataclass(frozen=True)
class FrameDescription:
    """一个最终窗口关联的画面及其 OCR + Caption 文本。"""

    asset_path: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """一个进入检索库的视频 Chunk。"""

    chunk_id: str
    doc_id: str
    doc_type: str
    chunk_index: int
    title: str
    text: str
    embed_text: str
    heading_path: tuple[str, ...] = ()
    page: int | None = None
    time: tuple[float, float] = (0.0, 0.0)
    asset_paths: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_type": self.doc_type,
            "chunk_index": self.chunk_index,
            "title": self.title,
            "text": self.text,
            "embed_text": self.embed_text,
            "heading_path": list(self.heading_path),
            "page": self.page,
            "time": list(self.time),
            "asset_paths": list(self.asset_paths),
        }


def _midpoint(segment: TranscriptSegment) -> float:
    return (segment.start + segment.end) / 2


def build_video_chunks(
        *,
        doc_id: str,
        title: str,
        windows: list[Scene],
        transcripts: list[TranscriptSegment],
        frames_by_window: dict[int, list[FrameDescription]] | None = None,
) -> list[Chunk]:
    """把最终时间窗口、ASR 和画面描述组装成 Chunk。"""
    frames_by_window = frames_by_window or {}
    ordered_transcripts = sorted(
        transcripts,
        key=lambda segment: (segment.start, segment.end),
    )

    chunks: list[Chunk] = []

    for window_index, window in enumerate(windows):
        assigned_transcripts = [
            segment
            for segment in ordered_transcripts
            if window.start <= _midpoint(segment) < window.end
        ]

        frames = frames_by_window.get(window_index, [])
        parts: list[str] = []

        for segment in assigned_transcripts:
            text = segment.text.strip()
            if text:
                parts.append(text)

        for frame in frames:
            frame_text = frame.text.strip()
            if not frame_text:
                continue

            marker = f"[画面] {frame_text}"
            if marker not in parts:
                parts.append(marker)

        if not parts:
            continue

        text = " ".join(parts)
        chunk_index = len(chunks)

        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}-{chunk_index:04d}",
                doc_id=doc_id,
                doc_type="video",
                chunk_index=chunk_index,
                title=title,
                text=text,
                embed_text=f"{title}\n{text}".strip(),
                time=(
                    round(window.start, 2),
                    round(window.end, 2),
                ),
                asset_paths=tuple(
                    frame.asset_path
                    for frame in frames
                    if frame.asset_path
                ),
            )
        )

    return chunks

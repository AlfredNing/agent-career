from __future__ import annotations

from rag_ingest.transcriber import TranscriptSegment


class PauseSegmenter:
    """把句级 ASR 结果合并为长度和时span 都受控的语义段。"""

    def __init__(
        self,
        *,
        max_gap: float = 1.2,
        max_chars: int = 300,
        max_sec: float = 60.0,
        min_chars: int = 12,
    ) -> None:
        if max_gap < 0:
            raise ValueError("max_gap 不能小于 0")
        if max_chars <= 0 or max_sec <= 0:
            raise ValueError("max_chars 和 max_sec 必须大于 0")
        if min_chars < 0 or min_chars > max_chars:
            raise ValueError("min_chars 必须位于 0 与 max_chars 之间")

        self.max_gap = max_gap
        self.max_chars = max_chars
        self.max_sec = max_sec
        self.min_chars = min_chars

    def segment(
        self,
        segments: list[TranscriptSegment],
    ) -> list[TranscriptSegment]:
        ordered = sorted(
            (segment for segment in segments if segment.text.strip()),
            key=lambda segment: (segment.start, segment.end),
        )

        merged: list[TranscriptSegment] = []

        for segment in ordered:
            text = segment.text.strip()
            if not text:
                continue

            if not merged:
                merged.append(
                    TranscriptSegment(
                        start=segment.start,
                        end=segment.end,
                        text=text,
                    )
                )
                continue

            current = merged[-1]
            gap = segment.start - current.end
            joined_len = len(current.text) + 1 + len(text)
            joined_span = segment.end - current.start

            should_split = (
                gap > self.max_gap
                or joined_len > self.max_chars
                or joined_span > self.max_sec
            )

            if should_split:
                merged.append(
                    TranscriptSegment(
                        start=segment.start,
                        end=segment.end,
                        text=text,
                    )
                )
            else:
                merged[-1] = TranscriptSegment(
                    start=current.start,
                    end=segment.end,
                    text=f"{current.text} {text}",
                )

        cleaned: list[TranscriptSegment] = []

        for segment in merged:
            if not cleaned:
                cleaned.append(segment)
                continue

            previous = cleaned[-1]
            joined_len = len(previous.text) + 1 + len(segment.text)
            joined_span = segment.end - previous.start

            can_merge_short_tail = (
                len(segment.text) < self.min_chars
                and joined_len <= self.max_chars
                and joined_span <= self.max_sec
            )

            if can_merge_short_tail:
                cleaned[-1] = TranscriptSegment(
                    start=previous.start,
                    end=segment.end,
                    text=f"{previous.text} {segment.text}",
                )
            else:
                cleaned.append(segment)

        return cleaned

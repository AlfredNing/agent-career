from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rag_ingest.loaders.video_media import (
    ExtractedFrame,
    audio_duration,
    extract_audio,
    extract_keyframes,
    probe_video,
)
from rag_ingest.models import (
    Asset,
    Block,
    ParsedDoc,
    ParseMeta,
    ParseWarning,
    StructureContext,
)
from rag_ingest.naming import safe_segment
from rag_ingest.segmenter import PauseSegmenter
from rag_ingest.transcriber import Transcriber, TranscriptSegment


@dataclass(frozen=True)
class _TimelineItem:
    start: float
    end: float
    kind: str
    content: str | None = None
    asset_path: str | None = None


def _clamp_segments(
    segments: list[TranscriptSegment],
    *,
    duration: float,
) -> list[TranscriptSegment]:
    clamped: list[TranscriptSegment] = []

    for segment in segments:
        start = min(max(segment.start, 0.0), duration)
        end = min(max(segment.end, start), duration)

        if end < start:
            end = start

        text = segment.text.strip()
        if text:
            clamped.append(
                TranscriptSegment(
                    start=start,
                    end=end,
                    text=text,
                )
            )

    return clamped


class VideoLoader:
    """视频 → 元数据 + ASR transcript + 代表帧图片。"""

    def __init__(
        self,
        output_root: Path,
        *,
        transcriber: Transcriber | None = None,
        segmenter: PauseSegmenter | None = None,
        interval_sec: float = 30.0,
        scene_threshold: float | None = 0.35,
        max_keyframes: int = 50,
        keep_audio: bool = False,
    ) -> None:
        self.output_root = output_root.resolve()
        self.transcriber = transcriber
        self.segmenter = segmenter or PauseSegmenter()
        self.interval_sec = interval_sec
        self.scene_threshold = scene_threshold
        self.max_keyframes = max_keyframes
        self.keep_audio = keep_audio

    def load(
        self,
        path: Path,
        *,
        doc_id: str,
        source_path: str | None = None,
        on_progress: Callable[[float], None] | None = None,
    ) -> ParsedDoc:
        source_ref = source_path or path.name
        probe = probe_video(path)
        warnings: list[ParseWarning] = []

        segments: list[TranscriptSegment] = []
        work_dir = self.output_root / ".work" / safe_segment(doc_id)
        wav_path = work_dir / "audio.wav"

        if self.transcriber is None:
            warnings.append(
                ParseWarning(
                    code="VIDEO_ASR_DISABLED",
                    message="未配置转写器，视频不会生成 transcript Block",
                )
            )
        else:
            try:
                extract_audio(path, wav_path)
                if notify := on_progress:
                    notify(0.0)

                raw_segments = self.transcriber.transcribe(
                    wav_path,
                    on_progress=on_progress,
                )
                segments = self.segmenter.segment(
                    _clamp_segments(
                        raw_segments,
                        duration=probe.duration,
                    )
                )

                if not segments:
                    warnings.append(
                        ParseWarning(
                            code="VIDEO_ASR_EMPTY",
                            message="ASR 成功返回，但没有识别出有效文本",
                        )
                    )
            except Exception as exc:
                warnings.append(
                    ParseWarning(
                        code="VIDEO_ASR_FAILED",
                        message=(
                            "视频音频抽取或转写失败: "
                            f"{type(exc).__name__}: {exc}"
                        ),
                    )
                )
            finally:
                if not self.keep_audio:
                    wav_path.unlink(missing_ok=True)

        frames: list[ExtractedFrame] = []
        candidate_count = 0

        try:
            keyframes = extract_keyframes(
                path,
                self.output_root,
                doc_id=doc_id,
                fps=probe.fps,
                interval_sec=self.interval_sec,
                scene_threshold=self.scene_threshold,
                max_frames=self.max_keyframes,
            )
            frames = keyframes.frames
            candidate_count = keyframes.candidate_count
        except Exception as exc:
            warnings.append(
                ParseWarning(
                    code="VIDEO_KEYFRAME_EXTRACTION_FAILED",
                    message=(
                        "视频关键帧抽取失败: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                )
            )

        if candidate_count > len(frames):
            warnings.append(
                ParseWarning(
                    code="VIDEO_KEYFRAMES_DOWNSAMPLED",
                    message=(
                        f"共产生 {candidate_count} 个候选关键帧，"
                        f"按上限均匀保留 {len(frames)} 张"
                    ),
                )
            )

        if not frames:
            warnings.append(
                ParseWarning(
                    code="VIDEO_NO_KEYFRAMES",
                    message="视频没有抽取到任何关键帧",
                )
            )

        assets: list[Asset] = []
        for index, frame in enumerate(frames):
            assets.append(
                Asset(
                    asset_id=f"{doc_id}#a-{index:04d}",
                    type="image",
                    path=frame.path,
                    source_uri=(
                        f"{source_ref}#t={frame.timestamp:.3f}"
                    ),
                )
            )

        timeline: list[_TimelineItem] = [
            _TimelineItem(
                start=segment.start,
                end=segment.end,
                kind="transcript",
                content=segment.text,
            )
            for segment in segments
        ]
        timeline.extend(
            _TimelineItem(
                start=frame.timestamp,
                end=frame.timestamp,
                kind="image",
                asset_path=frame.path,
            )
            for frame in frames
        )
        timeline.sort(
            key=lambda item: (
                item.start,
                0 if item.kind == "transcript" else 1,
                item.end,
            )
        )

        blocks: list[Block] = []

        for order, item in enumerate(timeline):
            if item.kind == "transcript":
                blocks.append(
                    Block(
                        block_id=f"{doc_id}#b-{order:04d}",
                        order=order,
                        type="transcript",
                        source_kind="asr",
                        content=item.content or "",
                        timestamp=[item.start, item.end],
                        structure=StructureContext(),
                    )
                )
            else:
                blocks.append(
                    Block(
                        block_id=f"{doc_id}#b-{order:04d}",
                        order=order,
                        type="image",
                        source_kind="caption",
                        asset_path=item.asset_path,
                        caption=None,
                        timestamp=[item.start, item.end],
                        structure=StructureContext(),
                    )
                )

        metadata: dict[str, object] = {
            "duration_seconds": round(probe.duration, 3),
            "width": probe.width,
            "height": probe.height,
            "fps": round(probe.fps, 3),
            "video_codec": probe.video_codec,
            "audio_codec": probe.audio_codec,
            "sample_rate": probe.sample_rate,
            "channels": probe.channels,
            "keyframe_candidate_count": candidate_count,
            "keyframe_count": len(frames),
            "transcript_segment_count": len(segments),
        }

        if self.keep_audio and wav_path.is_file():
            metadata["audio_path"] = str(
                wav_path.relative_to(self.output_root)
            )
            metadata["audio_duration_seconds"] = round(
                audio_duration(wav_path),
                3,
            )

        return ParsedDoc(
            doc_id=doc_id,
            source_path=source_ref,
            doc_type="video",
            title=path.stem or "Untitled",
            metadata=metadata,
            blocks=blocks,
            assets=assets,
            parse_meta=ParseMeta(warnings=warnings),
        )

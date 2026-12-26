from __future__ import annotations

from pathlib import Path
from typing import Protocol

from rag_ingest.loaders.video_media import extract_audio, probe_video
from rag_ingest.naming import safe_segment
from rag_ingest.scene_detector import Scene, detect_scenes
from rag_ingest.transcriber import Transcriber, TranscriptSegment
from rag_ingest.week5_chunking import (
    Chunk,
    FrameDescription,
    build_video_chunks,
    normalize_scene_windows,
)
from rag_ingest.week5_frames import extract_frame_at


class FrameTextProvider(Protocol):
    def describe_frame(
        self,
        asset_path: str,
        *,
        timestamp: float,
        transcript_context: str | None = None,
    ) -> FrameDescription:
        ...


class Week5VideoPipeline:
    """单视频：ASR → Scene → 3~30s 窗口 → OCR/Caption → Chunk。"""

    def __init__(
        self,
        output_root: Path,
        *,
        transcriber: Transcriber,
        frame_text_provider: FrameTextProvider,
        scene_threshold: float = 0.5,
        min_sec: float = 3.0,
        max_sec: float = 30.0,
        frame_short_side: int = 512,
        keep_audio: bool = False,
    ) -> None:
        self.output_root = output_root.resolve()
        self.transcriber = transcriber
        self.frame_text_provider = frame_text_provider
        self.scene_threshold = scene_threshold
        self.min_sec = min_sec
        self.max_sec = max_sec
        self.frame_short_side = frame_short_side
        self.keep_audio = keep_audio

    def process(
        self,
        video_path: Path,
        *,
        doc_id: str,
        title: str,
    ) -> list[Chunk]:
        info = probe_video(video_path)

        work_root = self.output_root / ".work" / "week5"
        wav_path = work_root / safe_segment(doc_id) / "audio.wav"

        try:
            extract_audio(video_path, wav_path)
            segments = self.transcriber.transcribe(wav_path)
        finally:
            if not self.keep_audio:
                wav_path.unlink(missing_ok=True)

        raw_scenes = detect_scenes(
            video_path,
            duration=info.duration,
            threshold=self.scene_threshold,
        )

        windows = normalize_scene_windows(
            raw_scenes,
            min_sec=self.min_sec,
            max_sec=self.max_sec,
        )

        frames_by_window: dict[int, list[FrameDescription]] = {}
        document_dir = safe_segment(doc_id)

        for window_index, window in enumerate(windows):
            midpoint = (window.start + window.end) / 2
            context = self._transcript_context(segments, window)

            asset_path = (
                f"assets/{document_dir}/"
                f"chunk_{window_index:04d}.jpg"
            )
            target = self.output_root / asset_path

            extract_frame_at(
                video_path,
                timestamp=midpoint,
                target=target,
                short_side=self.frame_short_side,
            )

            frame_description = (
                self.frame_text_provider.describe_frame(
                    asset_path,
                    timestamp=midpoint,
                    transcript_context=context,
                )
            )
            frames_by_window[window_index] = [frame_description]

        return build_video_chunks(
            doc_id=doc_id,
            title=title,
            windows=windows,
            transcripts=segments,
            frames_by_window=frames_by_window,
        )

    @staticmethod
    def _transcript_context(
        segments: list[TranscriptSegment],
        window: Scene,
    ) -> str | None:
        parts = [
            segment.text.strip()
            for segment in segments
            if segment.text.strip()
            and segment.end > window.start
            and segment.start < window.end
        ]

        return " ".join(parts) or None
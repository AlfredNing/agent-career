from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import rag_ingest.week5_video_pipeline as pipeline_module
from rag_ingest.scene_detector import Scene
from rag_ingest.transcriber import TranscriptSegment
from rag_ingest.week5_chunking import FrameDescription
from rag_ingest.week5_video_pipeline import Week5VideoPipeline


class FakeTranscriber:
    name = "fake-asr"

    def __init__(self) -> None:
        self.called_with: Path | None = None

    def transcribe(
        self,
        wav_path: Path,
        *,
        on_progress: object = None,
    ) -> list[TranscriptSegment]:
        self.called_with = wav_path
        return [
            TranscriptSegment(1.0, 5.0, "第一句台词"),
            TranscriptSegment(13.0, 20.0, "第二句台词"),
        ]


class FakeFrameTextProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def describe_frame(
        self,
        asset_path: str,
        *,
        timestamp: float,
        transcript_context: str | None = None,
    ) -> FrameDescription:
        self.calls.append(
            {
                "asset_path": asset_path,
                "timestamp": timestamp,
                "transcript_context": transcript_context,
            }
        )
        number = len(self.calls)
        return FrameDescription(
            asset_path=asset_path,
            text=f"画面描述{number}",
        )


def test_video_pipeline_builds_chunks_and_embed_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_path = tmp_path / "demo.mp4"
    video_path.write_bytes(b"FAKE-VIDEO")

    def fake_probe(path: Path) -> SimpleNamespace:
        assert path == video_path
        return SimpleNamespace(duration=40.0)

    def fake_extract_audio(source: Path, target: Path) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"FAKE-WAV")
        return target

    def fake_detect_scenes(
        path: Path,
        *,
        duration: float,
        threshold: float = 0.5,
        edge_margin: float = 0.5,
    ) -> list[Scene]:
        return [
            Scene(0.0, 10.0),
            Scene(10.0, 12.0),
            Scene(12.0, 40.0),
        ]

    def fake_extract_frame_at(
        source: Path,
        *,
        timestamp: float,
        target: Path,
        short_side: int = 512,
        timeout: float = 60.0,
    ) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"FAKE-JPEG")
        return target

    monkeypatch.setattr(
        pipeline_module,
        "probe_video",
        fake_probe,
    )
    monkeypatch.setattr(
        pipeline_module,
        "extract_audio",
        fake_extract_audio,
    )
    monkeypatch.setattr(
        pipeline_module,
        "detect_scenes",
        fake_detect_scenes,
    )
    monkeypatch.setattr(
        pipeline_module,
        "extract_frame_at",
        fake_extract_frame_at,
    )

    output_root = tmp_path / "output"
    transcriber = FakeTranscriber()
    frame_text = FakeFrameTextProvider()

    pipeline = Week5VideoPipeline(
        output_root,
        transcriber=transcriber,
        frame_text_provider=frame_text,
    )

    chunks = pipeline.process(
        video_path,
        doc_id="video-001",
        title="测试视频",
    )

    # 原始场景 0-10、10-12、12-40 应被归一化为 0-12、12-40
    assert len(chunks) == 2

    assert chunks[0].text == "第一句台词 [画面] 画面描述1"
    assert chunks[1].text == "第二句台词 [画面] 画面描述2"

    assert chunks[0].embed_text == (
        "测试视频\n第一句台词 [画面] 画面描述1"
    )
    assert chunks[1].embed_text == (
        "测试视频\n第二句台词 [画面] 画面描述2"
    )

    assert chunks[0].time == (0.0, 12.0)
    assert chunks[1].time == (12.0, 40.0)
    assert chunks[0].asset_paths == (
        "assets/video-001/chunk_0000.jpg",
    )
    assert chunks[1].asset_paths == (
        "assets/video-001/chunk_0001.jpg",
    )

    assert len(frame_text.calls) == 2
    assert frame_text.calls[0]["timestamp"] == 6.0
    assert frame_text.calls[1]["timestamp"] == 26.0

    assert "第一句台词" in str(
        frame_text.calls[0]["transcript_context"]
    )
    assert "第二句台词" in str(
        frame_text.calls[1]["transcript_context"]
    )

    for chunk in chunks:
        for asset in chunk.asset_paths:
            assert (output_root / asset).is_file()

    # 默认不保留临时音频
    assert not list(output_root.rglob("*.wav"))
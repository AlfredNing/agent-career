from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_ingest.providers.dashscope import DashScopeTranscriber
from rag_ingest.transcriber import TranscriptSegment


class FakeResult:
    def __init__(self, sentence: object) -> None:
        self.sentence = sentence

    def get_sentence(self) -> object:
        return self.sentence


class FakeRecognition:
    def __init__(
        self,
        on_result: object,
        on_error: object,
        *,
        emit_error: bool = False,
    ) -> None:
        self.on_result = on_result
        self.on_error = on_error
        self.emit_error = emit_error
        self.started = False
        self.stopped = False
        self.chunks: list[bytes] = []

    def start(self) -> None:
        self.started = True

    def send_audio_frame(self, chunk: bytes) -> None:
        self.chunks.append(chunk)

        if self.emit_error and len(self.chunks) == 1:
            self.on_error(  # type: ignore[operator]
                SimpleNamespace(
                    status_code=500,
                    message="server failed",
                )
            )
            return

        if len(self.chunks) == 1:
            self.on_result(  # type: ignore[operator]
                FakeResult(
                    {
                        "sentence_id": 2,
                        "begin_time": 3000,
                        "end_time": 4000,
                        "text": "第二句",
                    }
                )
            )
            self.on_result(  # type: ignore[operator]
                FakeResult(
                    {
                        "sentence_id": 1,
                        "begin_time": 1000,
                        "end_time": 2000,
                        "text": "第一句中间结果",
                    }
                )
            )
        elif len(self.chunks) == 2:
            self.on_result(  # type: ignore[operator]
                FakeResult(
                    {
                        "sentence_id": 1,
                        "begin_time": 1000,
                        "end_time": 2500,
                        "text": "第一句最终结果",
                    }
                )
            )

    def stop(self) -> None:
        self.stopped = True


def test_transcriber_converts_ms_and_overwrites_sentence_updates(
    tmp_path: Path,
) -> None:
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"x" * (3200 * 3))
    created: list[FakeRecognition] = []

    def factory(on_result: object, on_error: object) -> FakeRecognition:
        recognition = FakeRecognition(on_result, on_error)
        created.append(recognition)
        return recognition

    progress: list[float] = []
    transcriber = DashScopeTranscriber(
        recognition_factory=factory,
    )

    segments = transcriber.transcribe(
        wav_path,
        on_progress=progress.append,
    )

    assert len(created) == 1
    assert created[0].started is True
    assert created[0].stopped is True
    assert len(created[0].chunks) == 3

    assert segments == [
        TranscriptSegment(
            start=1.0,
            end=2.5,
            text="第一句最终结果",
        ),
        TranscriptSegment(
            start=3.0,
            end=4.0,
            text="第二句",
        ),
    ]
    assert progress[-1] == pytest.approx(1.0)


def test_transcriber_raises_after_error_callback(
    tmp_path: Path,
) -> None:
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"x" * 3200)

    def factory(on_result: object, on_error: object) -> FakeRecognition:
        return FakeRecognition(
            on_result,
            on_error,
            emit_error=True,
        )

    transcriber = DashScopeTranscriber(
        recognition_factory=factory,
    )

    with pytest.raises(RuntimeError, match="server failed"):
        transcriber.transcribe(wav_path)


def test_transcriber_requires_api_key_without_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"audio")
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="DASHSCOPE_API_KEY"):
        DashScopeTranscriber().transcribe(wav_path)

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import threading
from typing import Any

from rag_ingest.enrich.caption import Captioner
from rag_ingest.transcriber import TranscriptSegment
from rag_ingest.vlm import DEFAULT_VLM_MODEL, call_vlm


class DashScopeOcr:
    """阿里云百炼 qwen-vl-ocr 适配器。"""

    DEFAULT_PROMPT = "Read all the text in the image."

    def __init__(
            self,
            *,
            model: str = "qwen-vl-ocr",
            prompt: str = DEFAULT_PROMPT,
            timeout: float = 60.0,
            caller: Callable[..., str] | None = None,
    ) -> None:
        self.model = model
        self.prompt = prompt
        self.timeout = timeout
        self._caller = caller or call_vlm
        self.name = f"dashscope-ocr:{model}:v1"

    def read_image(
            self,
            image_bytes: bytes,
            mime_type: str = "image/jpeg",
    ) -> str:
        return self._caller(
            image_bytes,
            self.prompt,
            model=self.model,
            media_type=mime_type,
            timeout=self.timeout,
        )


class DashScopeCaptioner(Captioner):
    """用百炼多模态模型为静态图片生成面向检索的 Caption。"""

    DEFAULT_PROMPT = (
        "请用中文客观描述这张图片，用于知识库检索。"
        "说明主体、场景、关键动作，以及有信息量的可见文字、数字或图表关系。"
        "不要猜测画面中看不到的信息，不要编造型号和数值。"
        "只输出描述，控制在 150 字以内。"
    )

    VIDEO_FRAME_PROMPT = (
        "你在为视频关键帧生成用于知识库检索的画面描述。"
        "只描述这一帧中明确可见的主体、场景、动作状态、物体关系和画面文字。"
        "附近语音转写只用于消除歧义，不能把语音里提到但画面未出现的内容"
        "说成可见，也不要猜测前后镜头。只输出画面描述，控制在 120 字以内。"
    )

    def __init__(
            self,
            *,
            model: str = DEFAULT_VLM_MODEL,
            prompt: str = DEFAULT_PROMPT,
            timeout: float = 60.0,
            caller: Callable[..., str] | None = None,
    ) -> None:
        self.model = model
        self.prompt = prompt
        self.timeout = timeout
        self._caller = caller or call_vlm
        self.name = f"dashscope-caption:{model}:v1"

    def caption(
            self,
            image_bytes: bytes,
            mime_type: str,
            *,
            hint: str | None = None,
    ) -> str:
        prompt = self.prompt
        if hint:
            prompt = (
                f"{prompt}\n"
                "以下是原文档中的图片说明，仅供参考，不可盲从或补造："
                f"{hint}"
            )

        return self._caller(
            image_bytes,
            prompt,
            model=self.model,
            media_type=mime_type,
            timeout=self.timeout,
        )

    def caption_video_frame(
            self,
            image_bytes: bytes,
            mime_type: str,
            *,
            timestamp: float,
            transcript_context: str | None = None,
            hint: str | None = None,
    ) -> str:
        minutes = int(max(timestamp, 0.0)) // 60
        seconds = int(max(timestamp, 0.0)) % 60
        prompt_parts = [
            self.VIDEO_FRAME_PROMPT,
            f"时间戳：{minutes:02d}:{seconds:02d}。",
        ]

        if transcript_context:
            prompt_parts.append(
                "附近语音转写（仅作消歧线索）："
                f"{transcript_context[:600]}"
            )
        else:
            prompt_parts.append("附近没有可用的语音转写上下文。")

        if hint:
            prompt_parts.append(f"原图说明（仅供参考）：{hint}")

        return self._caller(
            image_bytes,
            "\n".join(prompt_parts),
            model=self.model,
            media_type=mime_type,
            timeout=self.timeout,
        )


class DashScopeTranscriber:
    """阿里云百炼 paraformer 实时语音识别适配器。"""

    name = "dashscope-asr"
    SAMPLE_RATE = 16000
    CHUNK_BYTES = 3200

    def __init__(
            self,
            *,
            model: str = "paraformer-realtime-v2",
            language_hints: tuple[str, ...] = ("zh", "en"),
            chunk_bytes: int = CHUNK_BYTES,
            recognition_factory: Callable[[Callable[[object], None], Callable[[object], None]], Any]
                                 | None = None,
    ) -> None:
        self.model = model
        self.language_hints = list(language_hints)
        self.chunk_bytes = chunk_bytes
        self._recognition_factory = recognition_factory
        self._lock = threading.Lock()
        self._sentences: dict[int, dict[str, Any]] = {}
        self._errors: list[str] = []

    def transcribe(
            self,
            wav_path: Path,
            *,
            on_progress: Callable[[float], None] | None = None,
    ) -> list[TranscriptSegment]:
        self._sentences.clear()
        self._errors.clear()

        recognition = self._make_recognition()
        total = max(wav_path.stat().st_size, 1)
        sent = 0

        recognition.start()
        try:
            with wav_path.open("rb") as wav:
                while chunk := wav.read(self.chunk_bytes):
                    recognition.send_audio_frame(chunk)
                    sent += len(chunk)
                    if on_progress is not None:
                        on_progress(min(sent / total, 1.0))
        finally:
            recognition.stop()

        if self._errors:
            raise RuntimeError(
                "语音识别报错：\n  " + "\n  ".join(self._errors)
            )

        if on_progress is not None and sent < total:
            on_progress(1.0)

        return self._segments()

    def _make_recognition(self) -> Any:
        if self._recognition_factory is not None:
            return self._recognition_factory(
                self._on_result,
                self._on_error,
            )

        if not os.environ.get("DASHSCOPE_API_KEY"):
            raise RuntimeError(
                "没有找到环境变量 DASHSCOPE_API_KEY；"
                "请先在运行环境中配置后再启用语音识别"
            )

        from dashscope.audio.asr import Recognition

        return Recognition(
            model=self.model,
            format="wav",
            sample_rate=self.SAMPLE_RATE,
            language_hints=self.language_hints,
            callback=self._make_callback(),
        )

    def _make_callback(self) -> Any:
        from dashscope.audio.asr import RecognitionCallback

        outer = self

        class _Callback(RecognitionCallback):
            def on_event(self, result: object) -> None:
                outer._on_result(result)

            def on_error(self, result: object) -> None:
                outer._on_error(result)

        return _Callback()

    def _on_result(self, result: object) -> None:
        try:
            sentence = result.get_sentence()  # type: ignore[attr-defined]
        except Exception:
            return

        if not sentence:
            return

        items = sentence if isinstance(sentence, list) else [sentence]

        with self._lock:
            for item in items:
                if (
                        isinstance(item, dict)
                        and item.get("sentence_id") is not None
                ):
                    self._sentences[int(item["sentence_id"])] = item

    def _on_error(self, result: object) -> None:
        code = getattr(result, "status_code", None)
        message = getattr(result, "message", None) or str(result)

        with self._lock:
            self._errors.append(f"[{code}] {message}")

    def _segments(self) -> list[TranscriptSegment]:
        with self._lock:
            items = list(self._sentences.values())

        segments: list[TranscriptSegment] = []

        for sentence in sorted(
                items,
                key=lambda item: item.get("begin_time") or 0,
        ):
            text = str(sentence.get("text") or "").strip()
            if not text:
                continue

            # 百炼返回毫秒，统一契约使用秒。
            start = max(0.0, float(sentence.get("begin_time") or 0) / 1000.0)
            end = max(start, float(sentence.get("end_time") or 0) / 1000.0)

            segments.append(
                TranscriptSegment(
                    start=start,
                    end=end,
                    text=text,
                )
            )

        return segments

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_ingest.providers.dashscope import (
    DashScopeCaptioner,
    DashScopeOcr,
)
from rag_ingest.vlm import call_vlm


class FakeClient:
    def __init__(self, response: object) -> None:
        self.response = response
        self.kwargs: dict[str, object] | None = None

    def call(self, **kwargs: object) -> object:
        self.kwargs = kwargs
        return self.response


def make_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        status_code=200,
        output=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=[{"text": text}]
                    )
                )
            ]
        ),
    )


def test_call_vlm_sends_image_and_extracts_text() -> None:
    client = FakeClient(make_response("识别结果"))

    result = call_vlm(
        b"IMAGE",
        "Read all the text in the image.",
        model="qwen-vl-ocr",
        media_type="image/jpeg",
        timeout=12.0,
        client=client,
    )

    assert result == "识别结果"
    assert client.kwargs is not None
    assert client.kwargs["model"] == "qwen-vl-ocr"
    assert client.kwargs["timeout"] == 12.0

    messages = client.kwargs["messages"]
    content = messages[0]["content"]
    assert content[0]["image"].startswith(
        "data:image/jpeg;base64,"
    )
    assert content[1]["text"] == "Read all the text in the image."


def test_call_vlm_raises_for_non_200_response() -> None:
    response = SimpleNamespace(
        status_code=429,
        code="Throttling",
        message="too many requests",
    )
    client = FakeClient(response)

    with pytest.raises(RuntimeError, match="调用失败"):
        call_vlm(
            b"IMAGE",
            "prompt",
            model="qwen-vl-ocr",
            client=client,
        )


def test_call_vlm_requires_api_key_without_injected_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="DASHSCOPE_API_KEY"):
        call_vlm(
            b"IMAGE",
            "prompt",
            model="qwen-vl-ocr",
        )


def test_dashscope_ocr_delegates_to_vlm_caller() -> None:
    captured: dict[str, object] = {}

    def fake_caller(
        image_bytes: bytes,
        prompt: str,
        **kwargs: object,
    ) -> str:
        captured["image_bytes"] = image_bytes
        captured["prompt"] = prompt
        captured.update(kwargs)
        return "页面文字"

    ocr = DashScopeOcr(
        model="custom-ocr-model",
        prompt="custom prompt",
        timeout=9.0,
        caller=fake_caller,
    )

    result = ocr.read_image(b"PNG", "image/png")

    assert result == "页面文字"
    assert captured == {
        "image_bytes": b"PNG",
        "prompt": "custom prompt",
        "model": "custom-ocr-model",
        "media_type": "image/png",
        "timeout": 9.0,
    }


def test_dashscope_captioner_includes_hint_and_model() -> None:
    captured: dict[str, object] = {}

    def fake_caller(
        image_bytes: bytes,
        prompt: str,
        **kwargs: object,
    ) -> str:
        captured["image_bytes"] = image_bytes
        captured["prompt"] = prompt
        captured.update(kwargs)
        return "设备外观图"

    captioner = DashScopeCaptioner(
        model="custom-caption-model",
        timeout=15.0,
        caller=fake_caller,
    )

    result = captioner.caption(
        b"JPEG",
        "image/jpeg",
        hint="原图说明",
    )

    assert result == "设备外观图"
    assert captured["image_bytes"] == b"JPEG"
    assert captured["model"] == "custom-caption-model"
    assert captured["media_type"] == "image/jpeg"
    assert captured["timeout"] == 15.0
    assert "原图说明" in str(captured["prompt"])
    assert "不要猜测" in str(captured["prompt"])


def test_dashscope_captioner_uses_video_frame_prompt() -> None:
    captured: dict[str, object] = {}

    def fake_caller(
        image_bytes: bytes,
        prompt: str,
        **kwargs: object,
    ) -> str:
        captured["prompt"] = prompt
        return "画面显示驾驶室"

    captioner = DashScopeCaptioner(caller=fake_caller)
    result = captioner.caption_video_frame(
        b"JPEG",
        "image/jpeg",
        timestamp=75.4,
        transcript_context="讲解驾驶室布局",
    )

    assert result == "画面显示驾驶室"
    prompt = str(captured["prompt"])
    assert "视频关键帧" in prompt
    assert "不能把语音里提到但画面未出现" in prompt
    assert "时间戳：01:15" in prompt
    assert "讲解驾驶室布局" in prompt

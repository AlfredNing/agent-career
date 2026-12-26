from __future__ import annotations

from pathlib import Path

from rag_ingest.week5_image_text import FrameTextService


class FakeOcr:
    name = "fake-ocr:v1"

    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str]] = []

    def read_image(
        self,
        image_bytes: bytes,
        mime_type: str,
    ) -> str:
        self.calls.append((image_bytes, mime_type))
        return "屏幕文字 120km"


class FakeCaptioner:
    name = "fake-caption:v1"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def caption_video_frame(
        self,
        image_bytes: bytes,
        mime_type: str,
        *,
        timestamp: float,
        transcript_context: str | None = None,
        hint: str | None = None,
    ) -> str:
        self.calls.append(
            {
                "image_bytes": image_bytes,
                "mime_type": mime_type,
                "timestamp": timestamp,
                "transcript_context": transcript_context,
                "hint": hint,
            }
        )
        return "卡车驶过港口，屏幕显示续航数据"


def test_frame_text_combines_ocr_and_caption(
    tmp_path: Path,
) -> None:
    asset_root = tmp_path / "output"
    asset_path = "assets/video/chunk_0000.jpg"
    image = asset_root / asset_path
    image.parent.mkdir(parents=True)
    image.write_bytes(b"COMPRESSED-JPEG")

    ocr = FakeOcr()
    captioner = FakeCaptioner()
    service = FrameTextService(
        asset_root,
        ocr=ocr,
        captioner=captioner,
        cache_dir=tmp_path / "cache",
    )

    result = service.describe_frame(
        asset_path,
        timestamp=18.5,
        transcript_context="讲解车辆续航",
    )

    assert result.asset_path == asset_path
    assert result.text == (
        "画面文字：屏幕文字 120km；"
        "画面描述：卡车驶过港口，屏幕显示续航数据"
    )

    assert ocr.calls == [(b"COMPRESSED-JPEG", "image/jpeg")]
    assert len(captioner.calls) == 1
    assert captioner.calls[0]["timestamp"] == 18.5
    assert captioner.calls[0]["hint"] == "屏幕文字 120km"


def test_image_cache_prevents_second_model_call(
    tmp_path: Path,
) -> None:
    asset_root = tmp_path / "output"
    asset_path = "assets/video/chunk_0000.jpg"
    image = asset_root / asset_path
    image.parent.mkdir(parents=True)
    image.write_bytes(b"SAME-IMAGE")

    cache_dir = tmp_path / "cache"

    first_ocr = FakeOcr()
    first_captioner = FakeCaptioner()
    FrameTextService(
        asset_root,
        ocr=first_ocr,
        captioner=first_captioner,
        cache_dir=cache_dir,
    ).describe_frame(
        asset_path,
        timestamp=10.0,
    )

    second_ocr = FakeOcr()
    second_captioner = FakeCaptioner()
    result = FrameTextService(
        asset_root,
        ocr=second_ocr,
        captioner=second_captioner,
        cache_dir=cache_dir,
    ).describe_frame(
        asset_path,
        timestamp=10.0,
    )

    assert len(first_ocr.calls) == 1
    assert len(first_captioner.calls) == 1
    assert second_ocr.calls == []
    assert second_captioner.calls == []
    assert "画面文字" in result.text
    assert "画面描述" in result.text
from __future__ import annotations

from pathlib import Path

from rag_ingest.enrich.caption import CaptionEnricher
from rag_ingest.models import Asset, Block, ParsedDoc


class FakeCaptioner:
    name = "fake-caption:v1"

    def __init__(
        self,
        result: str = "生成图片说明",
        *,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[bytes, str, str | None]] = []

    def caption(
        self,
        image_bytes: bytes,
        mime_type: str,
        *,
        hint: str | None = None,
    ) -> str:
        self.calls.append((image_bytes, mime_type, hint))
        if self.error is not None:
            raise self.error
        return self.result


def make_document(image_path: Path) -> ParsedDoc:
    return ParsedDoc(
        doc_id="caption-doc",
        source_path="raw/demo.md",
        doc_type="markdown",
        title="Caption 测试",
        blocks=[
            Block(
                block_id="b-0000",
                order=0,
                type="image",
                source_kind="native",
                asset_path=image_path.as_posix(),
                caption="原始 alt",
                page=1,
            ),
            Block(
                block_id="b-0001",
                order=1,
                type="image",
                source_kind="caption",
                asset_path=image_path.as_posix(),
                page=2,
            ),
        ],
        assets=[
            Asset(
                asset_id="a-0000",
                type="image",
                path=image_path.as_posix(),
            )
        ],
    )


def test_caption_enricher_deduplicates_asset(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "output"
    image_path = Path("assets/demo/image.png")
    target = output_root / image_path
    target.parent.mkdir(parents=True)
    target.write_bytes(b"PNG-DATA")

    document = make_document(image_path)
    captioner = FakeCaptioner()
    enricher = CaptionEnricher(
        output_root,
        captioner,
        cache_path=tmp_path / "captions.json",
    )

    warnings = enricher.enrich(document)

    assert warnings == []
    assert len(captioner.calls) == 1
    assert captioner.calls[0][0] == b"PNG-DATA"
    assert captioner.calls[0][1] == "image/png"
    assert captioner.calls[0][2] == "原始 alt"

    assert document.blocks[0].caption == "生成图片说明"
    assert document.blocks[1].caption == "生成图片说明"
    assert document.blocks[0].source_kind == "caption"
    assert document.blocks[1].source_kind == "caption"


def test_caption_enricher_reuses_cache(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "output"
    image_path = Path("assets/demo/cached.png")
    target = output_root / image_path
    target.parent.mkdir(parents=True)
    target.write_bytes(b"CACHED-IMAGE")
    cache_path = tmp_path / "captions.json"

    first_captioner = FakeCaptioner("第一次生成")
    first_document = make_document(image_path)
    CaptionEnricher(
        output_root,
        first_captioner,
        cache_path=cache_path,
    ).enrich(first_document)

    second_captioner = FakeCaptioner("不应再次调用")
    second_document = make_document(image_path)
    CaptionEnricher(
        output_root,
        second_captioner,
        cache_path=cache_path,
    ).enrich(second_document)

    assert len(first_captioner.calls) == 1
    assert second_captioner.calls == []
    assert second_document.blocks[0].caption == "第一次生成"


def test_caption_failure_keeps_original_caption(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "output"
    image_path = Path("assets/demo/failed.png")
    target = output_root / image_path
    target.parent.mkdir(parents=True)
    target.write_bytes(b"PNG-DATA")

    document = make_document(image_path)
    captioner = FakeCaptioner(error=RuntimeError("service down"))
    warnings = CaptionEnricher(
        output_root,
        captioner,
        cache_path=tmp_path / "captions.json",
    ).enrich(document)

    assert len(warnings) == 1
    assert warnings[0].code == "CAPTION_FAILED"
    assert warnings[0].asset_id == "a-0000"
    assert document.blocks[0].caption == "原始 alt"
    assert document.blocks[1].caption is None


def test_caption_enricher_respects_image_limit(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "output"
    image_paths = [
        Path("assets/demo/one.png"),
        Path("assets/demo/two.png"),
    ]
    for index, image_path in enumerate(image_paths, start=1):
        target = output_root / image_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f"image-{index}".encode())

    document = ParsedDoc(
        doc_id="caption-limit",
        source_path="raw/demo.md",
        doc_type="markdown",
        title="数量上限",
        blocks=[
            Block(
                block_id=f"b-000{index}",
                order=index,
                type="image",
                source_kind="caption",
                asset_path=image_path.as_posix(),
            )
            for index, image_path in enumerate(image_paths)
        ],
        assets=[
            Asset(
                asset_id=f"a-000{index}",
                type="image",
                path=image_path.as_posix(),
            )
            for index, image_path in enumerate(image_paths)
        ],
    )

    captioner = FakeCaptioner()
    warnings = CaptionEnricher(
        output_root,
        captioner,
        max_images=1,
        cache_path=tmp_path / "captions.json",
    ).enrich(document)

    assert len(captioner.calls) == 1
    assert any(
        warning.code == "CAPTION_LIMIT_REACHED"
        for warning in warnings
    )


class FakeVideoCaptioner(FakeCaptioner):
    name = "fake-video-caption:v1"

    def __init__(self) -> None:
        super().__init__("视频帧描述")
        self.video_calls: list[dict[str, object]] = []

    def caption_video_frame(
        self,
        image_bytes: bytes,
        mime_type: str,
        *,
        timestamp: float,
        transcript_context: str | None = None,
        hint: str | None = None,
    ) -> str:
        self.video_calls.append(
            {
                "image_bytes": image_bytes,
                "mime_type": mime_type,
                "timestamp": timestamp,
                "transcript_context": transcript_context,
                "hint": hint,
            }
        )
        return self.result


def test_video_frame_caption_uses_nearby_transcript(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "output"
    image_path = Path("assets/video-demo/frame_0000.jpg")
    target = output_root / image_path
    target.parent.mkdir(parents=True)
    target.write_bytes(b"JPEG-DATA")

    document = ParsedDoc(
        doc_id="video-caption",
        source_path="data/raw/video.mp4",
        doc_type="video",
        title="视频",
        blocks=[
            Block(
                block_id="b-0000",
                order=0,
                type="transcript",
                source_kind="asr",
                content="这里介绍液压泵和驾驶室布局",
                timestamp=[20.0, 40.0],
            ),
            Block(
                block_id="b-0001",
                order=1,
                type="image",
                source_kind="caption",
                asset_path=image_path.as_posix(),
                timestamp=[30.0, 30.0],
            ),
            Block(
                block_id="b-0002",
                order=2,
                type="transcript",
                source_kind="asr",
                content="这是很远处的内容",
                timestamp=[100.0, 120.0],
            ),
        ],
        assets=[
            Asset(
                asset_id="a-0000",
                type="image",
                path=image_path.as_posix(),
            )
        ],
    )

    captioner = FakeVideoCaptioner()
    warnings = CaptionEnricher(
        output_root,
        captioner,
        cache_path=tmp_path / "captions.json",
        video_context_window_sec=15.0,
    ).enrich(document)

    assert warnings == []
    assert captioner.calls == []
    assert len(captioner.video_calls) == 1

    call = captioner.video_calls[0]
    assert call["timestamp"] == 30.0
    assert "液压泵" in str(call["transcript_context"])
    assert "很远处" not in str(call["transcript_context"])
    assert document.blocks[1].caption == "视频帧描述"
    assert document.blocks[1].source_kind == "caption"

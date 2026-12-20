from pathlib import Path

import httpx

from rag_ingest.asset import AssetMaterializer
from rag_ingest.loaders.markdown import MarkdownLoader


def test_materializer_copies_local_image(
        tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    image_dir = raw_dir / "images"
    image_dir.mkdir(parents=True)

    source_image = image_dir / "photo.png"
    source_image.write_bytes(b"PNG-DATA")

    markdown_file = raw_dir / "demo.md"
    markdown_file.write_text(
        "# 图片测试\n\n![本地图片](images/photo.png)",
        encoding="utf-8",
    )

    document = MarkdownLoader().load(
        markdown_file,
        doc_id="md-local",
    )

    output_dir = tmp_path / "output"
    target = output_dir / "assets/md-local/img_0000.png"

    with AssetMaterializer(output_dir) as materializer:
        warnings = materializer.materialize(
            document,
            base_dir=raw_dir,
        )

    assert warnings == []
    assert target.read_bytes() == b"PNG-DATA"


def test_materializer_downloads_remote_image(
        tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    markdown_file = raw_dir / "demo.md"
    markdown_file.write_text(
        "# 远程图片\n\n"
        "![远程图片](https://example.com/images/photo.jpg)",
        encoding="utf-8",
    )

    document = MarkdownLoader().load(
        markdown_file,
        doc_id="md-remote",
    )

    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(
            200,
            content=b"JPEG-DATA",
            headers={"content-type": "image/jpeg"},
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(transport=transport) as client:
        output_dir = tmp_path / "output"

        with AssetMaterializer(
                output_dir,
                client=client,
        ) as materializer:
            warnings = materializer.materialize(
                document,
                base_dir=raw_dir,
            )

    target = output_dir / "assets/md-remote/img_0000.jpg"

    assert warnings == []
    assert requested_urls == [
        "https://example.com/images/photo.jpg"
    ]
    assert target.read_bytes() == b"JPEG-DATA"


def test_materializer_reports_download_failure(
        tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    markdown_file = raw_dir / "demo.md"
    markdown_file.write_text(
        "# 失败测试\n\n![图片](https://example.com/missing.png)",
        encoding="utf-8",
    )

    document = MarkdownLoader().load(
        markdown_file,
        doc_id="md-failed",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)

    with httpx.Client(transport=transport) as client:
        output_dir = tmp_path / "output"

        with AssetMaterializer(
                output_dir,
                client=client,
        ) as materializer:
            warnings = materializer.materialize(
                document,
                base_dir=raw_dir,
            )

    assert len(warnings) == 1
    assert warnings[0].code == "ASSET_DOWNLOAD_FAILED"
    assert warnings[0].asset_id == "md-failed#a-0000"
    assert not (
            output_dir / "assets/md-failed/img_0000.png"
    ).exists()


def test_materializer_rejects_local_path_escape(
        tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    outside = tmp_path / "secret.png"
    outside.write_bytes(b"SECRET")

    markdown_file = raw_dir / "demo.md"
    markdown_file.write_text(
        "# 越界测试\n\n![越界](../secret.png)",
        encoding="utf-8",
    )

    document = MarkdownLoader().load(
        markdown_file,
        doc_id="md-escape",
    )

    output_dir = tmp_path / "output"

    with AssetMaterializer(output_dir) as materializer:
        warnings = materializer.materialize(
            document,
            base_dir=raw_dir,
        )

    assert len(warnings) == 1
    assert warnings[0].code == "ASSET_SOURCE_ERROR"
    assert "越出 base_dir" in warnings[0].message

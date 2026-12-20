from pathlib import Path

from rag_ingest.pipeline import IngestPipeline


def test_pipeline_materializes_markdown_image(
        tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    image_dir = raw_dir / "images"
    image_dir.mkdir(parents=True)

    (image_dir / "photo.png").write_bytes(b"PNG-DATA")

    markdown_file = raw_dir / "demo.md"
    markdown_file.write_text(
        "# 标题\n\n![图片](images/photo.png)",
        encoding="utf-8",
    )

    output_dir = tmp_path / "output"

    with IngestPipeline(output_dir) as pipeline:
        document = pipeline.ingest_markdown(
            markdown_file,
            doc_id="md-pipeline",
            source_path="raw/demo.md",
        )

    assert document.parse_meta.warnings == []
    assert (
                   output_dir / "assets/md-pipeline/img_0000.png"
           ).read_bytes() == b"PNG-DATA"


def test_pipeline_merges_materializer_warnings(
        tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    markdown_file = raw_dir / "demo.md"
    markdown_file.write_text(
        "# 标题\n\n![图片](ftp://example.com/photo.png)",
        encoding="utf-8",
    )

    output_dir = tmp_path / "output"

    with IngestPipeline(output_dir) as pipeline:
        document = pipeline.ingest_markdown(
            markdown_file,
            doc_id="md-pipeline-error",
        )

    assert len(document.parse_meta.warnings) == 1
    warning = document.parse_meta.warnings[0]

    assert warning.code == "ASSET_SOURCE_ERROR"
    assert warning.asset_id == "md-pipeline-error#a-0000"

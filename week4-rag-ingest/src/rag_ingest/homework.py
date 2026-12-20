from collections import Counter
import os
from pathlib import Path

from rag_ingest.pipeline import IngestPipeline
from rag_ingest.providers.dashscope import (
    DashScopeCaptioner,
    DashScopeOcr,
    DashScopeTranscriber,
)


def find_project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent

    raise RuntimeError("找不到包含 pyproject.toml 的项目根目录")


def main() -> None:
    project_root = find_project_root()
    data_root = project_root / "data"
    raw_root = data_root / "raw"
    output = data_root / "output"

    markdown = next(raw_root.glob("央视财经*.md"), None)
    pdf_sy215e = next(raw_root.glob("SY215E*.pdf"), None)
    pdf_sy412c = next(raw_root.glob("SY412C*.pdf"), None)
    video = next(raw_root.glob("sany-30min*.mp4"), None)

    missing = [
        name
        for name, path in (
            ("央视财经 Markdown", markdown),
            ("SY215E PDF", pdf_sy215e),
            ("SY412C PDF", pdf_sy412c),
            ("SANY 视频", video),
        )
        if path is None
    ]
    if missing:
        raise FileNotFoundError(
            f"在 {raw_root} 中找不到: {', '.join(missing)}"
        )

    has_dashscope_key = bool(os.environ.get("DASHSCOPE_API_KEY"))
    ocr = DashScopeOcr() if has_dashscope_key else None
    captioner = DashScopeCaptioner() if has_dashscope_key else None
    transcriber = (
        DashScopeTranscriber()
        if has_dashscope_key
        else None
    )

    with IngestPipeline(
        output,
        ocr=ocr,
        captioner=captioner,
        transcriber=transcriber,
    ) as pipeline:
        documents = [
            pipeline.ingest_markdown(
                markdown,
                doc_id="md-cctv-sany-20251219",
                source_path=markdown.relative_to(project_root).as_posix(),
            ),
            pipeline.ingest_pdf(
                pdf_sy215e,
                doc_id="pdf-sy215e-2026",
                source_path=pdf_sy215e.relative_to(project_root).as_posix(),
            ),
            pipeline.ingest_pdf(
                pdf_sy412c,
                doc_id="pdf-sy412c-8s",
                source_path=pdf_sy412c.relative_to(project_root).as_posix(),
            ),
            pipeline.ingest_video(
                video,
                doc_id="video-sany-30min",
                source_path=video.relative_to(project_root).as_posix(),
            ),
        ]
        output_file = pipeline.write_documents(documents)

    print("output:", output_file)
    for document in documents:
        print(
            document.doc_id,
            "blocks=", len(document.blocks),
            "types=", dict(
                Counter(block.type for block in document.blocks)
            ),
            "assets=", len(document.assets),
            "warnings=", [
                warning.code
                for warning in document.parse_meta.warnings
            ],
        )


if __name__ == "__main__":
    main()

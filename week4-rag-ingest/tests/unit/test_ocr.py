from collections import Counter
from pathlib import Path

from rag_ingest.pipeline import IngestPipeline
from rag_ingest.providers.dashscope import DashScopeOcr


def main() -> None:
    project_root = Path(__file__).resolve().parent
    source = next((project_root / "data/raw").glob("SY412C*.pdf"))
    output = project_root / "data/output"

    with IngestPipeline(output, ocr=DashScopeOcr()) as pipeline:
        document = pipeline.ingest_pdf(
            source,
            doc_id="pdf-sy412c-8s-ocr-smoke",
            source_path=source.relative_to(project_root).as_posix(),
        )

    print(
        "warnings:",
        dict(Counter(w.code for w in document.parse_meta.warnings)),
    )
    print("ocr pages:", document.metadata["pdf_ocr_pages"])

    for block in document.blocks:
        if block.source_kind == "ocr":
            print("OCR:", block.page, len(block.content or ""))
            print((block.content or "")[:300])


if __name__ == "__main__":
    main()
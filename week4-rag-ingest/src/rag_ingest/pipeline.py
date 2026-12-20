from __future__ import annotations

from pathlib import Path

from rag_ingest.asset import AssetMaterializer
from rag_ingest.enrich.caption import CaptionEnricher, Captioner
from rag_ingest.loaders.markdown import MarkdownLoader
from rag_ingest.loaders.pdf import PDFLoader
from rag_ingest.loaders.video import VideoLoader
from rag_ingest.models import ParsedDoc
from rag_ingest.ocr import OcrEngine
from rag_ingest.transcriber import Transcriber
from rag_ingest.writer import OutputWriter


class IngestPipeline:
    """按固定顺序编排解析、资源物化和后续增强阶段。"""

    def __init__(
            self,
            output_root: Path,
            *,
            materializer: AssetMaterializer | None = None,
            ocr: OcrEngine | None = None,
            captioner: Captioner | None = None,
            caption_max_images: int = 50,
            transcriber: Transcriber | None = None,
    ) -> None:
        self.output_root = output_root.resolve()
        self.markdown_loader = MarkdownLoader()
        self.pdf_loader = PDFLoader(self.output_root, ocr=ocr)
        self.video_loader = VideoLoader(
            self.output_root,
            transcriber=transcriber,
        )
        self.writer = OutputWriter(self.output_root)
        self.captioner = captioner
        self.caption_enricher = (
            CaptionEnricher(
                self.output_root,
                captioner,
                max_images=caption_max_images,
            )
            if captioner is not None
            else None
        )

        if materializer is None:
            self.materializer = AssetMaterializer(self.output_root)
            self._owns_materializer = True
        else:
            self.materializer = materializer
            self._owns_materializer = False

    def __enter__(self) -> IngestPipeline:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_materializer:
            self.materializer.close()

    def ingest_markdown(
            self,
            path: Path,
            *,
            doc_id: str,
            source_path: str | None = None,
    ) -> ParsedDoc:
        document = self.markdown_loader.load(
            path,
            doc_id=doc_id,
            source_path=source_path,
        )

        warnings = self.materializer.materialize(
            document,
            base_dir=path.parent,
        )

        document.parse_meta.warnings.extend(warnings)
        self._enrich_captions(document)
        return document

    def ingest_pdf(
            self,
            path: Path,
            *,
            doc_id: str,
            source_path: str | None = None,
    ) -> ParsedDoc:
        document = self.pdf_loader.load(
            path,
            doc_id=doc_id,
            source_path=source_path,
        )
        self._enrich_captions(document)
        return document

    def ingest_video(
            self,
            path: Path,
            *,
            doc_id: str,
            source_path: str | None = None,
    ) -> ParsedDoc:
        document = self.video_loader.load(
            path,
            doc_id=doc_id,
            source_path=source_path,
        )
        self._enrich_captions(document)
        return document

    def _enrich_captions(self, document: ParsedDoc) -> None:
        if self.caption_enricher is None:
            return

        warnings = self.caption_enricher.enrich(document)
        document.parse_meta.warnings.extend(warnings)

    def write_documents(
            self,
            documents: list[ParsedDoc],
    ) -> Path:
        return self.writer.write_documents(documents)

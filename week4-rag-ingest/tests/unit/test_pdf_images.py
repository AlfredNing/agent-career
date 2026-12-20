from pathlib import Path

import pymupdf

from rag_ingest.loaders.pdf_images import PDFImageExtractor


def make_png() -> bytes:
    pixmap = pymupdf.Pixmap(
        pymupdf.csRGB,
        pymupdf.IRect(0, 0, 4, 4),
        False,
    )
    pixmap.clear_with(200)
    return pixmap.tobytes("png")


def make_image_pdf(path: Path, png: bytes) -> None:
    pdf = pymupdf.open()
    page = pdf.new_page()

    page.insert_image(
        pymupdf.Rect(72, 80, 100, 108),
        stream=png,
    )
    page.insert_image(
        pymupdf.Rect(140, 80, 168, 108),
        stream=png,
    )

    pdf.save(path)
    pdf.close()


def test_extractor_deduplicates_images(
        tmp_path: Path,
) -> None:
    source = tmp_path / "images.pdf"
    png = make_png()
    make_image_pdf(source, png)

    output_root = tmp_path / "output"

    with pymupdf.open(source) as pdf:
        result = PDFImageExtractor(
            output_root,
            min_image_px=1,
        ).extract(
            pdf,
            doc_id="pdf-images",
            source_path="raw/images.pdf",
        )

    assert len(result.items) == 2
    assert len(result.assets) == 1
    assert result.warnings == []

    asset = result.assets[0]
    assert asset.path == "assets/pdf-images/pdf_img_0000.png"

    target = output_root / asset.path
    assert target.is_file()
    assert target.stat().st_size > 0

    assert result.items[0].asset.path == asset.path
    assert result.items[1].asset.path == asset.path
    assert result.items[0].page == 1
    assert result.items[1].page == 1


def test_extractor_reports_small_images(
        tmp_path: Path,
) -> None:
    source = tmp_path / "small.pdf"
    png = make_png()
    make_image_pdf(source, png)

    output_root = tmp_path / "output"

    with pymupdf.open(source) as pdf:
        result = PDFImageExtractor(
            output_root,
            min_image_px=10,
        ).extract(
            pdf,
            doc_id="pdf-small",
            source_path="raw/small.pdf",
        )

    assert result.items == []
    assert result.assets == []
    assert len(result.warnings) == 1
    assert result.warnings[0].code == "PDF_SMALL_IMAGES_SKIPPED"
    assert result.warnings[0].page == 1

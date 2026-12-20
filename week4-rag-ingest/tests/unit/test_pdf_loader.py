from pathlib import Path

import pymupdf

from rag_ingest.loaders.pdf import PDFLoader


def make_pdf(path: Path) -> None:
    pdf = pymupdf.open()

    page1 = pdf.new_page()
    page1.insert_text(
        (72, 72),
        "SY215E PDF Manual",
        fontsize=24,
    )
    page1.insert_text(
        (72, 112),
        "1. Overview",
        fontsize=16,
    )
    page1.insert_text(
        (72, 150),
        "This is the first body paragraph.",
        fontsize=10,
    )

    page2 = pdf.new_page()
    page2.insert_text(
        (72, 80),
        "2. Safety",
        fontsize=16,
    )
    page2.insert_text(
        (72, 120),
        "Safety instructions must be followed.",
        fontsize=10,
    )

    pdf.set_metadata(
        {
            "title": "SY215E Manual",
            "author": "Test Author",
        }
    )
    pdf.save(path)
    pdf.close()


def test_pdf_loader_parses_headings_and_body(
        tmp_path: Path,
) -> None:
    source = tmp_path / "manual.pdf"
    make_pdf(source)

    document = PDFLoader(tmp_path / "output").load(
        source,
        doc_id="pdf-demo",
        source_path="raw/manual.pdf",
    )

    assert document.title == "SY215E Manual"
    assert document.metadata["page_count"] == 2

    assert len(document.blocks) == 5

    title_block = document.blocks[0]
    assert title_block.content == "SY215E PDF Manual"
    assert title_block.page == 1
    assert title_block.structure.role == "heading"
    assert title_block.structure.heading_path == [
        "SY215E PDF Manual",
    ]

    overview = document.blocks[1]
    assert overview.structure.heading_path == [
        "SY215E PDF Manual",
        "1. Overview",
    ]

    first_body = document.blocks[2]
    assert first_body.structure.role == "body"
    assert first_body.structure.heading_path == [
        "SY215E PDF Manual",
        "1. Overview",
    ]

    safety = document.blocks[3]
    assert safety.page == 2
    assert safety.structure.role == "heading"
    assert safety.structure.heading_path == [
        "SY215E PDF Manual",
        "2. Safety",
    ]

    last_body = document.blocks[4]
    assert last_body.structure.heading_path == [
        "SY215E PDF Manual",
        "2. Safety",
    ]


def make_png() -> bytes:
    pixmap = pymupdf.Pixmap(
        pymupdf.csRGB,
        pymupdf.IRect(0, 0, 4, 4),
        False,
    )
    pixmap.clear_with(180)
    return pixmap.tobytes("png")


def test_pdf_loader_includes_images_in_page_order(
        tmp_path: Path,
) -> None:
    source = tmp_path / "manual_with_image.pdf"
    pdf = pymupdf.open()

    page = pdf.new_page()
    page.insert_text(
        (72, 72),
        "SY215E PDF Manual",
        fontsize=24,
    )
    page.insert_text(
        (72, 112),
        "1. Overview",
        fontsize=16,
    )
    page.insert_text(
        (72, 150),
        "Paragraph before image.",
        fontsize=10,
    )
    page.insert_image(
        pymupdf.Rect(72, 180, 100, 208),
        stream=make_png(),
    )
    page.insert_text(
        (72, 240),
        "Paragraph after image.",
        fontsize=10,
    )

    pdf.save(source)
    pdf.close()

    output_root = tmp_path / "output"
    document = PDFLoader(
        tmp_path / "output",
        min_image_px=1,
    ).load(
        source,
        doc_id="pdf-demo",
        source_path="raw/manual.pdf",
    )

    assert len(document.assets) == 1
    asset = document.assets[0]
    assert (output_root / asset.path).is_file()

    image_blocks = [
        block
        for block in document.blocks
        if block.type == "image"
    ]
    assert len(image_blocks) == 1

    image_block = image_blocks[0]
    assert image_block.page == 1
    assert image_block.asset_path == asset.path
    assert image_block.caption is None
    assert image_block.source_kind == "caption"
    assert image_block.structure.role == "body"
    assert image_block.structure.heading_path == [
        "SY215E PDF Manual",
        "1. Overview",
    ]

    contents = [
        block.content
        for block in document.blocks
        if block.type == "text"
    ]
    assert contents.index("Paragraph before image.") < (
        document.blocks.index(image_block)
    )


def test_pdf_loader_reads_spread_left_before_right(
        tmp_path: Path,
) -> None:
    source = tmp_path / "spread.pdf"
    pdf = pymupdf.open()

    page = pdf.new_page(width=1600, height=600)

    page.insert_text(
        (80, 120),
        "Left top",
        fontsize=10,
    )
    page.insert_text(
        (80, 300),
        "Left bottom",
        fontsize=10,
    )
    page.insert_text(
        (900, 90),
        "Right top",
        fontsize=10,
    )
    page.insert_text(
        (900, 240),
        "Right bottom",
        fontsize=10,
    )

    pdf.save(source)
    pdf.close()

    document = PDFLoader(tmp_path / "output").load(
        source,
        doc_id="pdf-spread",
        source_path="raw/spread.pdf",
    )

    contents = [
        block.content
        for block in document.blocks
        if block.type == "text"
    ]

    assert contents == [
        "Left top",
        "Left bottom",
        "Right top",
        "Right bottom",
    ]


def test_pdf_loader_extracts_table_and_removes_duplicate_text(
    tmp_path: Path,
) -> None:
    source = tmp_path / "table.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()

    page.insert_text((72, 60), "Product Specs", fontsize=24)
    page.insert_text((72, 90), "1. Dimensions", fontsize=16)

    xs = [72, 220, 340]
    ys = [120, 145, 170]
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]))
    for y in ys:
        page.draw_line((xs[0], y), (xs[-1], y))

    page.insert_text((80, 138), "Item", fontsize=10)
    page.insert_text((228, 138), "Value", fontsize=10)
    page.insert_text((80, 163), "Pressure", fontsize=10)
    page.insert_text((228, 163), "32 MPa", fontsize=10)

    pdf.save(source)
    pdf.close()

    document = PDFLoader(tmp_path / "output").load(
        source,
        doc_id="pdf-table",
        source_path="raw/table.pdf",
    )

    table_blocks = [
        block
        for block in document.blocks
        if block.type == "table"
    ]
    assert len(table_blocks) == 1
    assert table_blocks[0].content == [
        ["Item", "Value"],
        ["Pressure", "32 MPa"],
    ]

    text_contents = [
        block.content
        for block in document.blocks
        if block.type == "text"
    ]
    assert "Pressure" not in text_contents
    assert "32 MPa" not in text_contents


class FakeOcr:
    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str]] = []

    def read_image(self, image_bytes: bytes, mime_type: str) -> str:
        self.calls.append((image_bytes, mime_type))
        return "Recognized scanned page"


def test_pdf_loader_uses_ocr_for_scanned_page(
    tmp_path: Path,
) -> None:
    source = tmp_path / "scanned.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_image(
        pymupdf.Rect(72, 80, 180, 188),
        stream=make_png(),
    )
    pdf.save(source)
    pdf.close()

    ocr = FakeOcr()
    document = PDFLoader(
        tmp_path / "output",
        min_image_px=1,
        ocr=ocr,
    ).load(
        source,
        doc_id="pdf-scanned",
        source_path="raw/scanned.pdf",
    )

    assert len(ocr.calls) == 1
    assert ocr.calls[0][1] == "image/jpeg"
    assert document.metadata["pdf_scanned_pages"] == [1]
    assert document.metadata["pdf_ocr_pages"] == [1]

    ocr_blocks = [
        block
        for block in document.blocks
        if block.source_kind == "ocr"
    ]
    assert len(ocr_blocks) == 1
    assert ocr_blocks[0].content == "Recognized scanned page"

    warning_codes = [
        warning.code
        for warning in document.parse_meta.warnings
    ]
    assert "PDF_OCR_APPLIED" in warning_codes


def test_pdf_loader_warns_when_scanned_page_has_no_ocr(
    tmp_path: Path,
) -> None:
    source = tmp_path / "scanned_no_ocr.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_image(
        pymupdf.Rect(72, 80, 180, 188),
        stream=make_png(),
    )
    pdf.save(source)
    pdf.close()

    document = PDFLoader(
        tmp_path / "output",
        min_image_px=1,
    ).load(
        source,
        doc_id="pdf-scanned-no-ocr",
        source_path="raw/scanned_no_ocr.pdf",
    )

    warning_codes = [
        warning.code
        for warning in document.parse_meta.warnings
    ]
    assert "PDF_SCANNED_PAGE_UNHANDLED" in warning_codes

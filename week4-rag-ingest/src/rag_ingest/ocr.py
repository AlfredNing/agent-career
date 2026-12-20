from __future__ import annotations

from typing import Protocol


class OcrEngine(Protocol):
    """扫描页 OCR 引擎接口。"""

    def read_image(
        self,
        image_bytes: bytes,
        mime_type: str,
    ) -> str:
        ...

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from rag_ingest.enrich.caption import (
    CaptionCache,
    Captioner,
    guess_image_mime_type,
)
from rag_ingest.ocr import OcrEngine
from rag_ingest.week5_chunking import FrameDescription


def _component_name(component: object) -> str:
    name = getattr(component, "name", None)
    if name:
        return str(name)
    cls = type(component)
    return f"{cls.__module__}.{cls.__qualname__}:v1"


class FrameTextService:
    """对视频帧执行 OCR + Caption，并做图片级缓存。"""

    def __init__(
            self,
            asset_root: Path,
            *,
            ocr: OcrEngine,
            captioner: Captioner,
            cache_dir: Path | None = None,
            max_caption_calls: int | None = None,
    ) -> None:
        self.asset_root = asset_root.resolve()
        self.ocr = ocr
        self.captioner = captioner
        self.max_caption_calls = max_caption_calls
        self.caption_calls = 0

        cache_root = (
            cache_dir.resolve()
            if cache_dir is not None
            else self.asset_root / ".cache" / "week5"
        )

        self.ocr_cache = CaptionCache(
            cache_root / "ocr.json",
            namespace=_component_name(ocr),
        )
        self.caption_cache = CaptionCache(
            cache_root / "captions.json",
            namespace=_component_name(captioner),
        )
        self._cache_loaded = False

    def _ensure_cache_loaded(self) -> None:
        if self._cache_loaded:
            return

        self.ocr_cache.load()
        self.caption_cache.load()
        self._cache_loaded = True

    def describe_frame(
            self,
            asset_path: str,
            *,
            timestamp: float,
            transcript_context: str | None = None,
    ) -> FrameDescription:
        self._ensure_cache_loaded()

        image_path = self.asset_root / asset_path
        image_bytes = image_path.read_bytes()
        digest = sha256(image_bytes).hexdigest()
        mime_type = guess_image_mime_type(image_path, image_bytes)

        ocr_text = self.ocr_cache.get(digest, None)

        if ocr_text is None:
            try:
                ocr_text = self.ocr.read_image(
                    image_bytes,
                    mime_type,
                ).strip()
            except Exception:
                ocr_text = ""

            self.ocr_cache.set(digest, None, ocr_text)
            self.ocr_cache.save()

        caption = self.caption_cache.get(digest, None)

        if caption is None:
            if (
                    self.max_caption_calls is not None
                    and self.caption_calls >= self.max_caption_calls
            ):
                caption = ""
            else:
                self.caption_calls += 1

                try:
                    caption_video_frame = getattr(
                        self.captioner,
                        "caption_video_frame",
                        None,
                    )

                    if callable(caption_video_frame):
                        caption = caption_video_frame(
                            image_bytes,
                            mime_type,
                            timestamp=timestamp,
                            transcript_context=transcript_context,
                            hint=ocr_text or None,
                        )
                    else:
                        caption = self.captioner.caption(
                            image_bytes,
                            mime_type,
                            hint=ocr_text or None,
                        )
                except Exception:
                    caption = ""

                caption = caption.strip()

                if caption:
                    self.caption_cache.set(
                        digest,
                        None,
                        caption,
                    )
                    self.caption_cache.save()

        parts: list[str] = []

        if ocr_text:
            parts.append(f"画面文字：{ocr_text}")

        if caption:
            parts.append(f"画面描述：{caption}")

        return FrameDescription(
            asset_path=asset_path,
            text="；".join(parts),
        )

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Protocol

from rag_ingest.models import Block, ParsedDoc, ParseWarning


class Captioner(Protocol):
    name: str

    def caption(
        self,
        image_bytes: bytes,
        mime_type: str,
        *,
        hint: str | None = None,
    ) -> str:
        ...


class VideoFrameCaptioner(Protocol):
    def caption_video_frame(
        self,
        image_bytes: bytes,
        mime_type: str,
        *,
        timestamp: float,
        transcript_context: str | None = None,
        hint: str | None = None,
    ) -> str:
        ...


def guess_image_mime_type(path: Path, data: bytes) -> str:
    suffix = path.suffix.lower()
    by_suffix = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
    }
    if suffix in by_suffix:
        return by_suffix[suffix]

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"

    return "image/jpeg"


class CaptionCache:
    """按模型、图片内容与提示词相关输入缓存 Caption。"""

    def __init__(self, path: Path, namespace: str) -> None:
        self.path = path
        self.namespace = namespace
        self.entries: dict[str, str] = {}

    def load(self) -> None:
        if not self.path.is_file():
            return

        data = json.loads(self.path.read_text(encoding="utf-8"))
        entries = data.get("entries") if isinstance(data, dict) else None
        if not isinstance(entries, dict):
            raise ValueError("caption cache 格式无效")

        self.entries = {
            str(key): str(value)
            for key, value in entries.items()
            if isinstance(value, str)
        }

    def _key(self, digest: str, hint: str | None) -> str:
        hint_digest = sha256((hint or "").encode("utf-8")).hexdigest()[:16]
        return f"{self.namespace}:{digest}:{hint_digest}"

    def get(self, digest: str, hint: str | None) -> str | None:
        return self.entries.get(self._key(digest, hint))

    def set(self, digest: str, hint: str | None, caption: str) -> None:
        self.entries[self._key(digest, hint)] = caption

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(f".{self.path.name}.tmp")

        try:
            temp.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "entries": self.entries,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            temp.replace(self.path)
        finally:
            temp.unlink(missing_ok=True)


class CaptionEnricher:
    """为文档中的全部图片生成 Caption，并合并到对应 Block。"""

    def __init__(
        self,
        output_root: Path,
        captioner: Captioner,
        *,
        max_images: int = 50,
        cache_path: Path | None = None,
        video_context_window_sec: float = 15.0,
    ) -> None:
        self.output_root = output_root.resolve()
        self.captioner = captioner
        self.max_images = max_images
        self.video_context_window_sec = video_context_window_sec
        self.cache = CaptionCache(
            cache_path
            or (self.output_root / ".cache" / "captions.json"),
            namespace=captioner.name,
        )

    def enrich(self, document: ParsedDoc) -> list[ParseWarning]:
        warnings: list[ParseWarning] = []
        blocks_by_path: dict[str, list[Block]] = {}

        for block in document.blocks:
            if block.type == "image" and block.asset_path is not None:
                blocks_by_path.setdefault(block.asset_path, []).append(block)

        if not blocks_by_path:
            return warnings

        assets_by_path = {asset.path: asset for asset in document.assets}

        try:
            self.cache.load()
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            warnings.append(
                ParseWarning(
                    code="CAPTION_CACHE_INVALID",
                    message=(
                        f"Caption 缓存无法读取，将忽略旧缓存: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                )
            )
            self.cache.entries = {}

        calls = 0
        limit_warned = False
        cache_write_warned = False

        for asset_path, blocks in blocks_by_path.items():
            asset = assets_by_path.get(asset_path)
            if asset is None:
                continue

            first_block = blocks[0]
            hint = next(
                (
                    block.caption.strip()
                    for block in blocks
                    if block.caption and block.caption.strip()
                ),
                None,
            )
            is_video_frame = (
                document.doc_type == "video"
                and first_block.timestamp is not None
            )
            video_timestamp: float | None = None
            video_context: str | None = None
            cache_hint = hint

            if is_video_frame:
                video_timestamp = first_block.timestamp[0]
                video_context = self._nearby_transcript(
                    document,
                    timestamp=video_timestamp,
                )
                cache_hint = (
                    f"video-frame|t={video_timestamp:.3f}|"
                    f"{video_context or ''}|{hint or ''}"
                )
            target = self.output_root / asset_path

            try:
                image_bytes = target.read_bytes()
            except OSError as exc:
                warnings.append(
                    ParseWarning(
                        code="CAPTION_SOURCE_UNREADABLE",
                        message=(
                            f"无法读取图片 {asset_path}: "
                            f"{type(exc).__name__}: {exc}"
                        ),
                        page=first_block.page,
                        asset_id=asset.asset_id,
                    )
                )
                continue

            digest = sha256(image_bytes).hexdigest()
            generated = self.cache.get(digest, cache_hint)

            if generated is None:
                if calls >= self.max_images:
                    if not limit_warned:
                        warnings.append(
                            ParseWarning(
                                code="CAPTION_LIMIT_REACHED",
                                message=(
                                    "已达到单文档 Caption 上限 "
                                    f"{self.max_images} 张，剩余图片未处理"
                                ),
                            )
                        )
                        limit_warned = True
                    continue

                calls += 1
                mime_type = guess_image_mime_type(target, image_bytes)

                try:
                    if is_video_frame and hasattr(
                        self.captioner,
                        "caption_video_frame",
                    ):
                        raw_caption = self.captioner.caption_video_frame(
                            image_bytes,
                            mime_type,
                            timestamp=video_timestamp or 0.0,
                            transcript_context=video_context,
                            hint=hint,
                        )
                    else:
                        raw_caption = self.captioner.caption(
                            image_bytes,
                            mime_type,
                            hint=cache_hint if is_video_frame else hint,
                        )
                except Exception as exc:
                    warnings.append(
                        ParseWarning(
                            code="CAPTION_FAILED",
                            message=(
                                f"图片 Caption 调用失败: "
                                f"{type(exc).__name__}: {exc}"
                            ),
                            page=first_block.page,
                            asset_id=asset.asset_id,
                        )
                    )
                    continue

                generated = raw_caption.strip()
                if not generated:
                    warnings.append(
                        ParseWarning(
                            code="CAPTION_EMPTY",
                            message="Caption 服务返回了空内容",
                            page=first_block.page,
                            asset_id=asset.asset_id,
                        )
                    )
                    continue

                self.cache.set(digest, cache_hint, generated)

                try:
                    self.cache.save()
                except OSError as exc:
                    if not cache_write_warned:
                        warnings.append(
                            ParseWarning(
                                code="CAPTION_CACHE_WRITE_FAILED",
                                message=(
                                    f"Caption 缓存写入失败: "
                                    f"{type(exc).__name__}: {exc}"
                                ),
                            )
                        )
                        cache_write_warned = True

            for block in blocks:
                block.caption = generated
                block.source_kind = "caption"

        return warnings

    def _nearby_transcript(
        self,
        document: ParsedDoc,
        *,
        timestamp: float,
    ) -> str | None:
        start_limit = timestamp - self.video_context_window_sec
        end_limit = timestamp + self.video_context_window_sec
        parts: list[str] = []

        for block in document.blocks:
            if block.type != "transcript" or block.timestamp is None:
                continue

            block_start, block_end = block.timestamp
            if block_end < start_limit or block_start > end_limit:
                continue

            if isinstance(block.content, str) and block.content.strip():
                parts.append(block.content.strip())

        return " ".join(parts) or None

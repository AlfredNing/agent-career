from __future__ import annotations

import shutil
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from rag_ingest.models import ParseWarning, ParsedDoc


class AssetMaterializer:
    """把 Asset.source_uri 对应的内容写入 Asset.path。"""

    def __init__(self,
                 output_root: Path,
                 *,
                 client: httpx.Client | None = None,
                 max_bytes: int = 50 * 1024 * 1024,

                 ) -> None:
        self.output_root = output_root.resolve()
        self.max_bytes = max_bytes

        if client is None:
            self._client = httpx.Client(
                timeout=30.0,
                follow_redirects=True,
                headers={"User-Agent": "rag-ingest/0.1"},
            )
            self._owns_client = True
        else:
            self._client = client
            self._owns_client = False

    def __enter__(self) -> AssetMaterializer:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def materialize(
            self,
            document: ParsedDoc,
            *,
            base_dir: Path,
    ) -> list[ParseWarning]:
        """处理文档中的图片，返回失败告警。"""
        warnings: list[ParseWarning] = []
        resolved_base = base_dir.resolve()

        for asset in document.assets:
            if asset.type != "image":
                continue

            if asset.source_uri is None:
                warnings.append(
                    ParseWarning(
                        code="ASSET_SOURCE_MISSING",
                        message="Asset 缺少 source_uri",
                        asset_id=asset.asset_id,
                    )
                )
                continue

            target = (self.output_root / asset.path).resolve()

            if not target.is_relative_to(self.output_root):
                warnings.append(
                    ParseWarning(
                        code="ASSET_TARGET_UNSAFE",
                        message=f"目标路径越出输出目录: {asset.path}",
                        asset_id=asset.asset_id,
                    )
                )
                continue

            if target.is_file() and target.stat().st_size > 0:
                continue

            temp = target.with_name(f".{target.name}.part")
            scheme = ""

            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                scheme = urlsplit(asset.source_uri).scheme.lower()

                if scheme in {"http", "https"}:
                    self._download(asset.source_uri, temp)
                elif scheme:
                    raise ValueError(f"不支持的 URI scheme: {scheme}")
                else:
                    self._copy_local(
                        base_dir=resolved_base,
                        source_uri=asset.source_uri,
                        target=temp,
                    )

                if not temp.is_file() or temp.stat().st_size == 0:
                    raise ValueError("获取到的图片内容为空")

                temp.replace(target)

            except (httpx.HTTPError, OSError, ValueError) as exc:
                code = (
                    "ASSET_DOWNLOAD_FAILED"
                    if scheme in {"http", "https"}
                    else "ASSET_SOURCE_ERROR"
                )
                warnings.append(
                    ParseWarning(
                        code=code,
                        message=(
                            f"{asset.source_uri}: "
                            f"{type(exc).__name__}: {exc}"
                        ),
                        asset_id=asset.asset_id,
                    )
                )
            finally:
                temp.unlink(missing_ok=True)

        return warnings

    def _copy_local(
            self,
            *,
            base_dir: Path,
            source_uri: str,
            target: Path,
    ) -> None:
        source = (base_dir / source_uri).resolve()

        if not source.is_relative_to(base_dir):
            raise ValueError("本地图片来源越出 base_dir")

        if not source.is_file():
            raise FileNotFoundError(f"本地图片不存在: {source}")

        shutil.copyfile(source, target)

    def _download(self, url: str, target: Path) -> None:
        with self._client.stream("GET", url) as response:
            response.raise_for_status()

            declared_size = response.headers.get("content-length")
            if declared_size and int(declared_size) > self.max_bytes:
                raise ValueError(
                    f"图片超过大小限制 {self.max_bytes} bytes"
                )

            total = 0

            with target.open("wb") as file:
                for chunk in response.iter_bytes(chunk_size=64 * 1024):
                    if not chunk:
                        continue

                    total += len(chunk)
                    if total > self.max_bytes:
                        raise ValueError(
                            f"图片超过大小限制 {self.max_bytes} bytes"
                        )

                    file.write(chunk)

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from rag_ingest.week5_chunking import Chunk


class VideoProcessor(Protocol):
    def process(
        self,
        video_path: Path,
        *,
        doc_id: str,
        title: str,
    ) -> list[Chunk]:
        ...


def load_video_index(index_path: Path) -> list[dict]:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    videos = data.get("videos")
    if not isinstance(videos, list):
        raise ValueError("index.json 缺少 videos 数组")

    for item in videos:
        if not item.get("id") or not item.get("filename"):
            raise ValueError("index.json 的视频条目缺少 id 或 filename")

    return videos


def _resolve_video_path(index_path: Path, filename: str) -> Path:
    base = index_path.parent.resolve()
    target = (base / filename).resolve()

    if not target.is_relative_to(base):
        raise ValueError(f"视频路径越出素材目录: {filename}")

    if not target.is_file():
        raise FileNotFoundError(f"找不到视频文件: {target}")

    return target


def read_grouped_chunks(path: Path) -> dict[str, list[dict]]:
    if not path.is_file():
        return {}

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("chunks.json 顶层必须是数组")

    grouped: dict[str, list[dict]] = {}
    for item in data:
        doc_id = item.get("doc_id")
        if not doc_id:
            continue
        grouped.setdefault(str(doc_id), []).append(item)

    return grouped


def write_chunks_atomic(
    path: Path,
    grouped: dict[str, list[dict]],
    doc_order: list[str],
) -> None:
    output: list[dict] = []

    for doc_id in doc_order:
        items = grouped.get(doc_id, [])
        output.extend(
            sorted(
                items,
                key=lambda item: (
                    item.get("chunk_index", 0),
                    item.get("chunk_id", ""),
                ),
            )
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")

    try:
        temp.write_text(
            json.dumps(
                output,
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run_week5_batch(
    *,
    index_path: Path,
    output_root: Path,
    processor: VideoProcessor,
    chunks_path: Path | None = None,
    force: bool = False,
) -> list[dict]:
    """按 index.json 顺序处理视频，支持 doc_id 级断点续跑。"""
    entries = load_video_index(index_path)
    output_root = output_root.resolve()
    chunks_path = (
        chunks_path.resolve()
        if chunks_path is not None
        else output_root / "chunks.json"
    )

    grouped = read_grouped_chunks(chunks_path)
    doc_order = [str(item["id"]) for item in entries]

    for entry in entries:
        doc_id = str(entry["id"])
        title = str(entry.get("title") or doc_id)

        if not force and grouped.get(doc_id):
            continue

        video_path = _resolve_video_path(
            index_path,
            str(entry["filename"]),
        )

        chunks = processor.process(
            video_path,
            doc_id=doc_id,
            title=title,
        )
        grouped[doc_id] = [
            chunk.to_dict()
            for chunk in chunks
        ]

        write_chunks_atomic(
            chunks_path,
            grouped,
            doc_order,
        )

    if not chunks_path.exists():
        write_chunks_atomic(
            chunks_path,
            grouped,
            doc_order,
        )

    return [
        item
        for doc_id in doc_order
        for item in grouped.get(doc_id, [])
    ]
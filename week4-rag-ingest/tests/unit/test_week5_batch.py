from __future__ import annotations

import json
from pathlib import Path

from rag_ingest.week5_batch import (
    read_grouped_chunks,
    run_week5_batch,
)
from rag_ingest.week5_chunking import Chunk


class FakeProcessor:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def process(
        self,
        video_path: Path,
        *,
        doc_id: str,
        title: str,
    ) -> list[Chunk]:
        self.calls.append(doc_id)
        assert video_path.is_file()

        return [
            Chunk(
                chunk_id=f"{doc_id}-0000",
                doc_id=doc_id,
                doc_type="video",
                chunk_index=0,
                title=title,
                text="测试台词 [画面] 测试画面",
                embed_text=f"{title}\n测试台词 [画面] 测试画面",
                time=(0.0, 10.0),
                asset_paths=(
                    f"assets/{doc_id}/chunk_0000.jpg",
                ),
            )
        ]


def make_index(tmp_path: Path) -> Path:
    video_dir = tmp_path / "raw"
    video_dir.mkdir()

    (video_dir / "v1.mp4").write_bytes(b"v1")
    (video_dir / "v2.mp4").write_bytes(b"v2")

    index = video_dir / "index.json"
    index.write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "id": "video-001",
                        "title": "视频一",
                        "filename": "v1.mp4",
                    },
                    {
                        "id": "video-002",
                        "title": "视频二",
                        "filename": "v2.mp4",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return index


def test_batch_skips_existing_doc_and_keeps_order(
    tmp_path: Path,
) -> None:
    index = make_index(tmp_path)
    output_root = tmp_path / "output"
    chunks_path = output_root / "chunks.json"

    chunks_path.parent.mkdir(parents=True)
    chunks_path.write_text(
        json.dumps(
            [
                {
                    "chunk_id": "video-001-0000",
                    "doc_id": "video-001",
                    "doc_type": "video",
                    "chunk_index": 0,
                    "title": "旧视频一",
                    "text": "旧文本",
                    "embed_text": "旧标题\n旧文本",
                    "time": [0.0, 10.0],
                    "asset_paths": [],
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    processor = FakeProcessor()
    result = run_week5_batch(
        index_path=index,
        output_root=output_root,
        processor=processor,
    )

    assert processor.calls == ["video-002"]
    assert [item["doc_id"] for item in result] == [
        "video-001",
        "video-002",
    ]
    assert not list(output_root.glob("*.tmp"))


def test_batch_second_run_does_not_process_again(
    tmp_path: Path,
) -> None:
    index = make_index(tmp_path)
    output_root = tmp_path / "output"
    processor = FakeProcessor()

    run_week5_batch(
        index_path=index,
        output_root=output_root,
        processor=processor,
    )
    assert processor.calls == ["video-001", "video-002"]

    run_week5_batch(
        index_path=index,
        output_root=output_root,
        processor=processor,
    )
    assert processor.calls == ["video-001", "video-002"]

    grouped = read_grouped_chunks(
        output_root / "chunks.json"
    )
    assert set(grouped) == {"video-001", "video-002"}


def test_force_reprocesses_all_videos(
    tmp_path: Path,
) -> None:
    index = make_index(tmp_path)
    output_root = tmp_path / "output"
    processor = FakeProcessor()

    run_week5_batch(
        index_path=index,
        output_root=output_root,
        processor=processor,
    )
    run_week5_batch(
        index_path=index,
        output_root=output_root,
        processor=processor,
        force=True,
    )

    assert processor.calls == [
        "video-001",
        "video-002",
        "video-001",
        "video-002",
    ]
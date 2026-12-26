from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

from rag_ingest.providers.dashscope import (
    DashScopeCaptioner,
    DashScopeOcr,
    DashScopeTranscriber,
)
from rag_ingest.week5_batch import (
    load_video_index,
    run_week5_batch,
)
from rag_ingest.week5_image_text import FrameTextService
from rag_ingest.week5_video_pipeline import Week5VideoPipeline

ASSIGNMENT_ROOT = Path(
    os.environ.get(
        "WEEK5_ROOT",
        "/Users/nq/Documents/build/第五课-课后作业",
    )
)
DEFAULT_INDEX = Path(
    os.environ.get(
        "WEEK5_INDEX",
        str(ASSIGNMENT_ROOT / "作业资料" / "index.json"),
    )
)
DEFAULT_OUTPUT_ROOT = Path(
    os.environ.get(
        "WEEK5_OUTPUT_ROOT",
        str(ASSIGNMENT_ROOT),
    )
)


def build_processor(output_root: Path) -> Week5VideoPipeline:
    frame_text_provider = FrameTextService(
        output_root,
        ocr=DashScopeOcr(),
        captioner=DashScopeCaptioner(),
    )

    return Week5VideoPipeline(
        output_root,
        transcriber=DashScopeTranscriber(),
        frame_text_provider=frame_text_provider,
    )


def validate_chunks(
        chunks: list[dict],
        *,
        index_entries: list[dict],
        output_root: Path,
) -> None:
    if not chunks:
        raise ValueError("chunks.json 为空")

    expected_docs = [str(entry["id"]) for entry in index_entries]
    actual_docs = list(
        dict.fromkeys(str(chunk["doc_id"]) for chunk in chunks)
    )

    if actual_docs != expected_docs:
        raise ValueError(
            f"文档顺序或数量不符: expected={expected_docs}, actual={actual_docs}"
        )

    seen_ids: set[str] = set()

    for chunk in chunks:
        chunk_id = str(chunk["chunk_id"])
        if chunk_id in seen_ids:
            raise ValueError(f"chunk_id 重复: {chunk_id}")
        seen_ids.add(chunk_id)

        if chunk.get("doc_type") != "video":
            raise ValueError(f"非视频 Chunk: {chunk_id}")

        time_range = chunk.get("time")
        if not time_range or len(time_range) != 2:
            raise ValueError(f"缺少 time: {chunk_id}")

        start, end = float(time_range[0]), float(time_range[1])
        duration = end - start

        if not (2.99 <= duration <= 30.01):
            raise ValueError(
                f"{chunk_id} 时长非法: {duration:.3f}s"
            )

        embed_text = str(chunk.get("embed_text") or "")
        if "[画面]" not in embed_text:
            raise ValueError(
                f"{chunk_id} 的 embed_text 缺少画面文本"
            )
        if "画面描述：" not in embed_text:
            raise ValueError(
                f"{chunk_id} 的 embed_text 缺少 Caption"
            )

        asset_paths = chunk.get("asset_paths") or []
        if not asset_paths:
            raise ValueError(f"{chunk_id} 缺少 asset_paths")

        for asset_path in asset_paths:
            if not (output_root / asset_path).is_file():
                raise FileNotFoundError(
                    f"{chunk_id} 引用了不存在的资产: {asset_path}"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Week5 视频 Chunk 作业")
    parser.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="忽略文档级缓存，重新处理全部视频",
    )
    args = parser.parse_args(argv)

    index_path = args.index.resolve()
    output_root = args.output_root.resolve()

    entries = load_video_index(index_path)
    processor = build_processor(output_root)

    chunks = run_week5_batch(
        index_path=index_path,
        output_root=output_root,
        processor=processor,
        force=args.force,
    )

    validate_chunks(
        chunks,
        index_entries=entries,
        output_root=output_root,
    )

    by_doc = Counter(str(chunk["doc_id"]) for chunk in chunks)

    print("chunks.json:", output_root / "chunks.json")
    print("total chunks:", len(chunks))
    for doc_id in [str(entry["id"]) for entry in entries]:
        print(f"  {doc_id}: {by_doc[doc_id]} chunks")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

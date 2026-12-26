from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from rag_ingest.week5_batch import (
    load_video_index,
    run_week5_batch,
)
from rag_ingest.week5_homework import (
    DEFAULT_INDEX,
    DEFAULT_OUTPUT_ROOT,
    build_processor,
    validate_chunks,
)


@pytest.mark.integration
class TestWeek5Homework:
    def test_generate_chunks_json_for_all_videos(self) -> None:
        if not shutil.which("ffmpeg"):
            pytest.skip("需要 ffmpeg")
        if not os.environ.get("DASHSCOPE_API_KEY"):
            pytest.skip("未配置 DASHSCOPE_API_KEY")
        if not DEFAULT_INDEX.is_file():
            pytest.skip(f"找不到 index.json: {DEFAULT_INDEX}")

        entries = load_video_index(DEFAULT_INDEX)
        processor = build_processor(DEFAULT_OUTPUT_ROOT)

        chunks = run_week5_batch(
            index_path=DEFAULT_INDEX,
            output_root=DEFAULT_OUTPUT_ROOT,
            processor=processor,
            force=os.environ.get("WEEK5_FORCE") == "1",
        )

        validate_chunks(
            chunks,
            index_entries=entries,
            output_root=DEFAULT_OUTPUT_ROOT,
        )

        expected_doc_ids = {str(entry["id"]) for entry in entries}
        actual_doc_ids = {str(chunk["doc_id"]) for chunk in chunks}

        assert actual_doc_ids == expected_doc_ids
        assert len(chunks) > 0
        assert (DEFAULT_OUTPUT_ROOT / "chunks.json").is_file()

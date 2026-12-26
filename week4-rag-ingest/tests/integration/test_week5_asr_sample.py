from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from rag_ingest.loaders.video_media import extract_audio
from rag_ingest.providers.dashscope import DashScopeTranscriber


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIDEO_DIR = Path(
    os.environ.get(
        "WEEK5_VIDEO_DIR",
        "/Users/nq/Documents/build/第五课-课后作业/作业资料",
    )
)
VIDEO = VIDEO_DIR / "履行-第一季01集.mp4"
ARTIFACT_DIR = Path(
    os.environ.get(
        "WEEK5_ARTIFACT_DIR",
        PROJECT_ROOT / "data" / "week5" / "output",
    )
)


@pytest.mark.integration
class TestWeek5ASRSample:
    """真实调用百炼 ASR 的小样本集成测试。"""

    SAMPLE_SECONDS = 60

    def test_first_60_seconds_real_asr(self, tmp_path: Path) -> None:
        if not shutil.which("ffmpeg"):
            pytest.skip("需要 ffmpeg")
        if not VIDEO.is_file():
            pytest.skip(f"找不到视频: {VIDEO}")
        if not os.environ.get("DASHSCOPE_API_KEY"):
            pytest.skip("未配置 DASHSCOPE_API_KEY")
        # if os.environ.get("RUN_PAID_INTEGRATION") != "1":
        #     pytest.skip("未显式设置 RUN_PAID_INTEGRATION=1")

        clip = tmp_path / "first_60s.mp4"
        wav = tmp_path / "first_60s.wav"

        completed = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                "0",
                "-t",
                str(self.SAMPLE_SECONDS),
                "-i",
                str(VIDEO),
                "-c",
                "copy",
                str(clip),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr

        extract_audio(clip, wav)
        segments = DashScopeTranscriber().transcribe(wav)

        assert len(segments) >= 3

        for current, following in zip(segments, segments[1:]):
            assert current.start <= following.start

        for segment in segments:
            assert 0 <= segment.start <= segment.end
            assert segment.end <= self.SAMPLE_SECONDS + 0.5
            assert segment.text.strip()

        artifact = ARTIFACT_DIR / "asr_sample.json"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(
            json.dumps(
                [asdict(segment) for segment in segments],
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        saved = json.loads(artifact.read_text(encoding="utf-8"))
        assert len(saved) == len(segments)
        assert saved[0]["start"] == pytest.approx(segments[0].start)

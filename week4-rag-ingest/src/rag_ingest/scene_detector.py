import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Scene:
    """一个由于镜头变化的原始场景"""
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


_PTS_TIME = re.compile(
    r"pts_time:([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
)


def parse_scene_cuts(
        stderr: str,
        *,
        duration: float,
        edge_margin: float = 0.5
) -> list[float]:
    """从 ffmpeg showinfo 日志中解析场景切换时间点。"""
    if duration <= 0:
        raise ValueError("视频时长必须大于 0")

    if edge_margin < 0:
        raise ValueError("edge_margin 不能小于 0")

    raw_cuts = {
        float(match)
        for match in _PTS_TIME.findall(stderr or "")
    }

    return sorted(
        cut
        for cut in raw_cuts
        if edge_margin < cut < duration - edge_margin
    )


def detect_scenes(
        video_path: Path,
        *,
        duration: float,
        threshold: float = 0.5,
        edge_margin: float = 0.5,
) -> list[Scene]:
    """调用 ffmpeg scene filter，把切点转换成场景区间。"""
    if not 0 < threshold < 1:
        raise ValueError("threshold 必须在 (0, 1) 之间")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(video_path),
        "-an",
        "-vf",
        f"select='gt(scene,{threshold})',showinfo",
        "-f",
        "null",
        "-",
    ]

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "ffmpeg 场景检测失败: "
            f"{completed.stderr[-1200:]}"
        )

    cuts = parse_scene_cuts(
        completed.stderr,
        duration=duration,
        edge_margin=edge_margin,
    )

    edges = [0.0, *cuts, duration]
    return [
        Scene(
            start=round(start, 3),
            end=round(end, 3),
        )
        for start, end in zip(edges, edges[1:])
        if end > start
    ]

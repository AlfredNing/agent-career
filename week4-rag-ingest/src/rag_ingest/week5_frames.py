from __future__ import annotations

from pathlib import Path
import subprocess


def extract_frame_at(
        video_path: Path,
        *,
        timestamp: float,
        target: Path,
        short_side: int = 512,
        timeout: float = 60.0,
) -> Path:
    """在指定时刻抽一帧，并等比例压缩到短边 short_side。"""
    if timestamp < 0:
        raise ValueError("timestamp 不能小于 0")
    if short_side < 2:
        raise ValueError("short_side 必须至少为 2")

    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(
        f".{target.stem}.part{target.suffix or '.jpg'}"
    )

    if not target.suffix:
        target = target.with_suffix(".jpg")

    scale_filter = (
        "scale="
        f"'if(gt(iw,ih),-2,{short_side})':"
        f"'if(gt(iw,ih),{short_side},-2)'"
    )

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{timestamp:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        scale_filter,
        "-q:v",
        "3",
        str(temp),
    ]

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

        if completed.returncode != 0:
            raise RuntimeError(
                f"ffmpeg 抽帧失败 [{completed.returncode}]: "
                f"{completed.stderr[-1000:]}"
            )

        if not temp.is_file() or temp.stat().st_size == 0:
            raise RuntimeError(
                f"指定时刻 {timestamp:.3f}s 没有抽到有效画面"
            )

        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)

    return target

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


class Transcriber(Protocol):
    name: str

    def transcribe(
        self,
        wav_path: Path,
        *,
        on_progress: Callable[[float], None] | None = None,
    ) -> list[TranscriptSegment]:
        ...

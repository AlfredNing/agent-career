from __future__ import annotations

import json
from pathlib import Path

from rag_ingest.models import ParsedDoc


class OutputWriter:
    """把 ParsedDoc 集合写成最终的 parsed_docs.json。"""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.resolve()

    def write_documents(
            self,
            documents: list[ParsedDoc],
    ) -> Path:
        doc_ids = [document.doc_id for document in documents]
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError("输出文档的 doc_id 不能重复")

        payload = [
            document.model_dump(
                mode="json",
                exclude_none=True,
            )
            for document in documents
        ]

        text = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

        self.output_root.mkdir(
            parents=True,
            exist_ok=True,
        )
        target = self.output_root / "parsed_docs.json"
        temp = target.with_name(f".{target.name}.tmp")

        try:
            temp.write_text(
                f"{text}\n",
                encoding="utf-8",
            )
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)

        return target

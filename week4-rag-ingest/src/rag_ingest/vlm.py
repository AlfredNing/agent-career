from __future__ import annotations

import base64
import os
from typing import Any


DEFAULT_VLM_MODEL = "qwen3-vl-plus"
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def call_vlm(
    image_bytes: bytes,
    prompt: str,
    *,
    model: str,
    media_type: str = "image/jpeg",
    timeout: float = 60.0,
    client: Any | None = None,
) -> str:
    """调用百炼多模态模型，OCR 与 Caption 共用这一层。"""
    if not image_bytes:
        raise ValueError("图片内容不能为空")

    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"图片 {len(image_bytes) / 1024 / 1024:.1f} MB 超过 "
            f"{MAX_IMAGE_BYTES // 1024 // 1024} MB 上限"
        )

    if client is None:
        if not os.environ.get("DASHSCOPE_API_KEY"):
            raise RuntimeError(
                "没有找到环境变量 DASHSCOPE_API_KEY；"
                "请在运行环境中设置后再启用 OCR"
            )

        from dashscope import MultiModalConversation

        client = MultiModalConversation

    encoded = base64.b64encode(image_bytes).decode("ascii")
    response = client.call(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "image": (
                            f"data:{media_type};base64,{encoded}"
                        )
                    },
                    {"text": prompt},
                ],
            }
        ],
        timeout=timeout,
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"多模态模型调用失败 [{response.status_code}] "
            f"{getattr(response, 'code', '')} "
            f"{getattr(response, 'message', response)}"
        )

    choices = response.output.choices
    if not choices:
        return ""

    content = choices[0].message.content
    if isinstance(content, str):
        return content.strip()

    texts: list[str] = []
    for part in content:
        if isinstance(part, dict) and part.get("text"):
            texts.append(str(part["text"]).strip())

    return "\n".join(text for text in texts if text).strip()

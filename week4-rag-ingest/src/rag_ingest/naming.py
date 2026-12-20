import re


def safe_segment(value: str) -> str:
    """把任意字符串规范化为安全的目录名片段。"""
    normalized = re.sub(
        r"[^0-9A-Za-z\u4e00-\u9fff._-]+",
        "-",
        value,
    ).strip("-._")

    return (normalized or "document")[:64]
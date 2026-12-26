# Lab 01：Loader 复习与自测

## 目标

看完原理后，能够不看代码画出 Loader 流程，并解释每种格式为什么采用不同策略。

## 第一轮：数据契约

不打开实现，先回答：

1. `ParsedDoc`、`Block`、`Asset` 各是什么？
2. 为什么不能把整篇文档变成一个字符串？
3. `structure.heading_path` 对下游分块有什么作用？
4. `source_kind` 的四种值分别代表什么？
5. 为什么告警要结构化，而不是只写日志？

完成后，到 `../week4-rag-ingest/src/rag_ingest/models.py` 对照。

## 第二轮：三种 Loader

为每种 Loader 填一张表：

| 输入 | 中间结构 | 主要技术 | 输出 Block 类型 | 定位字段 | 关键失败 |
|---|---|---|---|---|---|
| Markdown |  |  |  |  |  |
| PDF |  |  |  |  |  |
| Video |  |  |  |  |  |

口述以下规则：

- Markdown：AST、标题栈、图片拆分、表格二维数组；
- PDF：字号中位数、表格检测、bbox 去重、扫描页密度；
- 视频：16 kHz WAV、ASR 毫秒转秒、场景检测。

## 第三轮：代码追踪

选一个真实输出字段，倒推来源：

```text
Block.heading_path
Block.source_kind
Asset.path
Block.timestamp
ParseWarning.code
```

## 过关标准

- 能在 5 分钟内画出总体数据流；
- 能解释每种技术为什么替代另一种方案；
- 能说出至少 5 个失败边界；
- 能用 30 秒介绍 Loader 的项目价值。

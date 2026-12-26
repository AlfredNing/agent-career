# Lab 02：Chunker 复习与自测

## 目标

理解为什么 Chunk 不是简单定时切分，以及视频多模态 Chunk 如何构造。

## 第一轮：切分原则

回答：

1. 为什么短于 3 秒合并、长于 30 秒切分？
2. Scene 边界与固定时间窗口各自优缺点？
3. 为什么大多数 PDF 一页一块，而 Markdown 按标题块？
4. Chunk 太大、太小分别造成什么检索问题？

## 第二轮：视频 Chunk 文本

画出：

```text
ASR + OCR + Caption → text → embed_text
```

说明：

- OCR 和 Caption 的区别；
- 为什么 `embed_text` 不能只有 ASR；
- 为什么 Caption 在 Chunker 阶段才做；
- 文档级缓存和图片级缓存分别缓存什么。

## 第三轮：故障注入

思考并回答：

1. 某张图 Caption 失败，Chunk 还能进入索引吗？
2. `doc_id` 不变但视频变了，缓存会不会失效？
3. 多个 Worker 同时写 `captions.json` 会怎样？
4. 场景切分过多、Chunk 数量暴增如何控制成本？

## 过关标准

- 能解释 3～30 秒规则的检索依据；
- 能写出一条 Chunk 的 `time`、`text`、`embed_text` 构造过程；
- 能指出当前原型的至少 5 个生产化缺口；
- 能用 2 分钟讲清视频 Chunk 方案。

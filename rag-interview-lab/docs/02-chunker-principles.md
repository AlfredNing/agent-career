# Chunker 原理与面试要点

## 1. Loader 与 Chunker 的分工

```text
Loader：保留原始结构，产出细粒度 Block
Chunker：把细碎 Block 整理成适合 Embedding 的检索单元
```

Chunk 不是越短越好，也不是越长越好：

- 太短：上下文不足，召回语义碎裂；
- 太长：多个主题被平均到一个向量，引用定位差；
- 合理做法：尊重自然结构边界，再控制长度或时间范围。

## 2. 不同文档类型的切分原则

### Markdown

- 标题是天然语义边界；
- 默认不跨章节；
- 表格、图片留在所属章节；
- 过长文本再按句子/长度切分。

### PDF

- 页面是重要边界；
- 表格不能从中间切断；
- 引用能够定位到页码；
- 跨页语义通常接受少量损失以换取稳定边界。

### 视频

- Scene（镜头切换）是天然语义边界；
- 原始 Scene 长短不均；
- 短于 3 秒合并，长于 30 秒等分；
- 保留 `[start, end]` 时间戳。

## 3. 视频 Chunk 的核心流程

```text
ASR 带时间戳台词
  + ffmpeg 场景检测
  → 原始 Scene
  → 3～30 秒时间窗口
  → 每个窗口中间时刻抽帧
  → 等比例压缩到短边 512
  → OCR（画面文字）
  → Caption（画面语义）
  → 拼 text / embed_text
```

## 4. 为什么需要 OCR + Caption

- OCR：读取屏幕、字幕、型号、参数等真正写在画面里的文字；
- Caption：描述场景、人物、动作、视觉关系，不要求画面有字；
- 只做 OCR：纯画面内容无法检索；
- 只做 Caption：精确数字和型号容易丢失；
- 两者组合才能覆盖视觉信息的两种形态。

## 5. `text` 与 `embed_text`

```text
text       = ASR 台词 + [画面] OCR/Caption
embed_text = 标题 + text
```

`embed_text` 才是向量模型看到的文本，必须包含画面信息，不能只有 ASR。

## 6. 缓存与成本

### 文档级缓存

```text
doc_id 已经出现在 chunks.json → 跳过整段视频
```

### 图片级缓存

```text
压缩图片 SHA-256 → OCR / Caption 缓存
```

生产环境还应把以下因素加入版本键：

- 视频内容 hash；
- 模型名；
- Prompt 版本；
- Scene/Chunk 参数版本。

## 7. 为什么 Caption 放在 Chunker 之后

Scene 会继续被合并和切分。若在原始 Scene 上就调用 Caption，可能对最终被合并掉的场景产生无效费用。

因此：

```text
Loader：低成本抽取 ASR 和 Scene
Chunker：确定最终 Chunk 后，再调用昂贵 OCR/Caption
```

## 8. 高频面试题

1. 为什么按 Scene 而不是固定每 10 秒切？
2. 为什么限制 3～30 秒，而不是只限制字符数？
3. 为什么视频 `embed_text` 必须包含 Caption？
4. 如何避免同一张图重复调用 VLM？
5. Caption 为什么不在 Loader 阶段完成？
6. 如何处理跨场景台词归属？
7. Chunk 太大、太小分别对检索有什么影响？
8. 如何用自动测试验证所有 Chunk 都在 3～30 秒？

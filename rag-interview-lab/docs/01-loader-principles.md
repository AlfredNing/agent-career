# Loader 原理与面试要点

## 1. Loader 在 RAG 中的位置

```text
原始文件 → Loader → 统一中间表示 → Chunker → Embedding → Index
```

Loader 的目标不是“输出一段文本”，而是把不同格式转换成统一、可追溯、可验证的内容块。

## 2. 统一中间表示

核心对象：

- `ParsedDoc`：一篇文档的容器；
- `Block`：可被下游分块、检索、引用的内容单元；
- `Asset`：落在文件系统中的图片等附件；
- `StructureContext`：标题路径与结构角色；
- `source_kind`：`native / ocr / asr / caption`；
- `ParseWarning`：结构化解析告警。

Block 类型：

```text
text / table / image / transcript
```

### 面试为什么问这个

如果直接把整篇文档变成一个字符串，会丢失：

- 表格行列；
- 标题层级；
- 图片附件与 Caption；
- 页码与时间戳；
- OCR/ASR 来源可信度；
- 失败信息。

## 3. Markdown Loader

```text
Markdown → mistune AST → Block
```

关键设计：

- 使用 AST 而不是正则；
- 标题栈生成 `heading_path`；
- 图片拆成独立 image Block；
- 表格保留二维数组；
- 远程图片交给 AssetMaterializer 处理；
- 下载、大小、路径越界、原子写入都有保护。

## 4. PDF Loader

```text
page.get_text("dict") → 文本行/字号/坐标
page.find_tables() → 结构化表格
page image blocks → 图片 Asset
bbox → 阅读顺序
text density → 扫描页判定
```

关键设计：

- 正文基准字号使用字符加权中位数；
- 标题阈值相对正文计算，不写死字号；
- 过滤纯数字、单字装饰、长段落；
- 表格至少 2 行 2 列；
- 与表格 bbox 重叠超过 50% 的正文会被删除，避免重复；
- 图片用 SHA-256 去重；
- 超宽双页先左后右；
- 扫描页通过 OCR 接口处理，不把云 SDK 写进 PDFLoader。

## 5. Video Loader / Media 基础

```text
ffprobe → 元数据
ffmpeg → 16 kHz 单声道 WAV
ffmpeg → 场景检测
ffmpeg → 关键帧提取
ASR → 带时间戳 TranscriptSegment
```

时间戳必须统一成秒。百炼 ASR 返回毫秒，转换错误不会报错，但会让所有引用失效。

## 6. 失败如何暴露

Loader 不应静默丢数据：

- 图片下载失败 → `ASSET_DOWNLOAD_FAILED`；
- 扫描页无 OCR → `PDF_SCANNED_PAGE_UNHANDLED`；
- ASR 关闭 → `VIDEO_ASR_DISABLED`；
- ASR 失败 → `VIDEO_ASR_FAILED`；
- Caption 失败 → `CAPTION_FAILED`。

原则：局部失败、结构化告警、其他内容继续产出。

## 7. 高频面试题

1. Loader 为什么不能直接返回全文？
2. 为什么 Markdown 用 AST，PDF 需要版面分析？
3. 表格为什么不能转成普通字符串？
4. 扫描页怎么判定？只判断图片覆盖率有什么问题？
5. OCR/ASR/Caption 都可能出错，如何标记来源？
6. 为什么 Loader 依赖 `OcrEngine` 接口而不是 `DashScopeOcr`？
7. PDF 多栏与双页展开怎么处理？
8. 图片为什么要内容哈希去重？

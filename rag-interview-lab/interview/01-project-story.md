# 项目面试讲稿

## 30 秒版本

我实现过一个多模态 RAG 数据入库与 Chunking 项目。  
Markdown 和 PDF 通过统一 Block 契约保留标题、表格、图片和页码；视频通过 ffmpeg、ASR、场景检测、OCR 和 VLM Caption，生成 3～30 秒的可检索 Chunk。  
外部 OCR/ASR/VLM 通过接口注入，支持 Fake 单元测试；同时实现图片内容缓存、文档级断点续跑、原子写盘和 Chunk 不变量校验。

## 3 分钟版本结构

1. 背景：原始文档和视频无法直接做语义检索。
2. 目标：统一成 `ParsedDoc → Chunk → chunks.json`。
3. 数据契约：`Block / Asset / heading_path / source_kind / warnings`。
4. Markdown：AST 翻译，表格和图片独立成块。
5. PDF：字号统计、表格检测、图片去重、阅读顺序、扫描页 OCR。
6. 视频：ASR 时间戳、Scene 检测、短合并/长切分、帧 OCR/Caption。
7. 工程化：接口注入、缓存、原子写、测试和费用开关。
8. 结果与不足：给出指标，并坦诚说明生产化改进方向。

## STAR 表达

### Situation

企业知识散落在 Markdown、PDF 和视频中，不能直接进入向量检索。

### Task

把异构内容解析成统一、可追溯、可评估的检索块，并控制多模态模型调用成本。

### Action

- 设计统一 Schema；
- 分别实现 Markdown/PDF/视频 Loader；
- 用结构与版面信息切 Chunk；
- 接入 ASR/OCR/VLM；
- 实现两级缓存、成本开关和自动校验。

### Result

填写真实指标：文档数、Block 数、Chunk 数、3～30 秒合规率、表格数、图片数、缓存命中、总耗时、失败数。

不要编造尚未测得的结果。

## 面试官最喜欢追问的点

- 为什么这样做，不做另一种方案？
- 失败数据会不会静默丢失？
- 重复处理如何避免？
- Chunk 质量如何量化？
- 如果 QPS、视频量、图片量放大 100 倍怎么办？
- 如果模型更新，旧缓存和旧索引怎么办？

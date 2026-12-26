# RAG / Agent 面试学习路线

## 阶段总览

| 阶段 | 主题 | 必须能回答 | 产物 | 当前状态 |
|---|---|---|---|---|
| 0 | RAG 全景 | 离线/在线链路、RAG 与微调区别、RAG 能力边界 | 一页手绘架构图 | 待复习 |
| 1 | 数据契约 | Block/Asset/ParsedDoc、结构字段、来源字段 | 口述 Schema 设计 | 代码已实现 |
| 2 | Loader | Markdown AST、PDF 版面、视频多模态 | Loader 对比表 | 本目录已建笔记 |
| 3 | Chunker | 结构边界、3～30 秒、embed_text、缓存 | Chunk 不变量 | 本目录已建笔记 |
| 4 | Embedding / Index | 向量、索引、元数据过滤、增量更新 | 最小向量索引 | 待学习 |
| 5 | Retrieval | 关键词/向量、混合检索、RRF、Rerank | Top-K + RRF + Rerank | 待学习 |
| 6 | Generation / Eval | 上下文注入、引用、幻觉、Recall/MRR/nDCG | 20 题离线评测集 | 待学习 |
| 7 | Agent | 工具调用、循环、状态、记忆、失败恢复 | 最小 Agent Loop | 待学习 |
| 8 | 生产系统 | 成本、延迟、并发、重试、限流、安全 | 生产化改造清单 | 待整理 |

## 面试能力矩阵

### 数据侧

- 为什么结构化边界比固定窗口更可靠；
- 如何处理 PDF 阅读顺序、表格、扫描页；
- 为什么图片必须独立成块并生成 Caption；
- 为什么需要文档级缓存和图片级缓存。

### 检索侧

- Dense、BM25、Hybrid Search 的适用场景；
- RRF 为什么比手工加权更稳定；
- Reranker 与双塔召回的区别；
- Query Rewrite、Contextual Retrieval；
- Recall@K、MRR、nDCG 如何计算和解释。

### 生成与评测

- Top-N 如何影响上下文预算；
- 如何做带引用的回答；
- 如何缓解幻觉和上下文冲突；
- Faithfulness、Answer Relevance、Citation Precision。

### Agent 侧

- Function Calling 的工具 Schema 怎么设计；
- ReAct 与 Plan-and-Execute 的差异；
- 工具超时、重试、幂等与错误反馈；
- 短期记忆、长期记忆、状态持久化；
- 人工确认与权限边界。

## 学习节奏建议

- 每次只推进一个小主题；
- 每次输出“原理 + 代码位置 + 测试 + 面试表达”四件事；
- 每完成一个阶段，用 10 分钟白板讲解检验是否真正掌握。

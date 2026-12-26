# RAG / Agent 面试复习实验室

这个目录与 `week4-rag-ingest` 同级，用来把课程项目整理成可用于 Agent 开发面试的知识体系。

现有代码位于：

```text
../week4-rag-ingest/
```

本目录不急于复制第二套实现，而是先沉淀：

1. 原理和架构图；
2. 关键设计与取舍；
3. 单元测试和故障注入；
4. 项目指标与边界；
5. 大厂面试题与个人答案。

## 学习总路线

```text
RAG 全景
  → 数据契约
  → Loader
  → Chunker
  → Embedding / Index
  → 混合检索 / Rerank
  → 带引用生成 / 离线评测
  → Agent 工具调用 / 状态与记忆
  → 生产可靠性与系统设计
```

## 目录说明

```text
rag-interview-lab/
├── README.md
├── docs/
│   ├── 00-roadmap.md
│   ├── 01-loader-principles.md
│   └── 02-chunker-principles.md
├── labs/
│   ├── 01-loader/README.md
│   └── 02-chunker/README.md
├── interview/
│   ├── 01-project-story.md
│   └── 02-question-bank.md
└── notes/
    └── daily-log-template.md
```

## 每一轮怎么学

每个主题按同样顺序推进：

1. 不看代码，先用自己的话讲原理；
2. 画出输入、输出和流程；
3. 到现有代码里找到对应实现；
4. 运行相关单元测试；
5. 故意改坏一个条件，观察测试如何失败；
6. 说出线上失败场景和改进方案；
7. 用 30 秒面试语言复述。

## 复习原则

- 不背实现细节，背**决策依据**；
- 不只说“这样能跑”，要说**为什么不用另一种方案**；
- 不只讲成功路径，要讲**失败、成本、延迟与可观测性**；
- 不把课程项目说成生产系统，要准确说明原型边界与生产化路径；
- 每个结论尽量对应代码、测试或实际指标。

## 当前基础

课程代码已经包含：

- Markdown / PDF / 视频 Loader；
- OCR、ASR、静态图片 Caption、视频帧 Caption；
- 视频 Scene 检测、短合并、长切分；
- 3～30 秒视频 Chunk；
- 文档级与图片级缓存；
- 单元测试与带付费开关的集成测试。

下一步从 `docs/01-loader-principles.md` 和 `labs/01-loader/README.md` 开始。

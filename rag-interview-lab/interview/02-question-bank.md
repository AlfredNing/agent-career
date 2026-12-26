# RAG / Agent 高频题清单

每题先写自己的 3～5 句答案，然后再对照资料。

## RAG 基础

1. RAG 与微调的区别是什么？
2. RAG 适合什么场景，不适合什么场景？
3. 离线链路和在线链路分别包含哪些步骤？
4. 为什么说 RAG 的上限受数据质量限制？
5. 上下文冲突时模型为什么不稳定？

## Loader

6. Loader 为什么不能直接输出全文？
7. Markdown 为什么用 AST？
8. PDF 阅读顺序怎么恢复？
9. PDF 表格如何避免正文重复？
10. 扫描页怎么检测？
11. 图片为什么要独立成 Block？
12. OCR、ASR、Caption 的产物如何标记来源？

## Chunker

13. Chunk 大小的主要影响因素是什么？
14. 为什么自然结构边界通常就是语义边界？
15. 视频为什么按 Scene 切？
16. 3 秒下限和 30 秒上限分别解决什么问题？
17. 为什么 Caption 放到 Chunker 阶段？
18. 文档级缓存和图片级缓存分别怎么设计？
19. 文档不变但模型升级时，缓存如何失效？

## Retrieval

20. Dense 与 BM25 的优缺点？
21. Hybrid Search 如何融合，RRF 为什么稳定？
22. Bi-Encoder 和 Cross-Encoder 的区别？
23. Query Rewrite 解决什么问题？
24. Metadata Filter 如何减少召回噪声？
25. Recall@K、MRR、nDCG 分别衡量什么？

## Generation

26. Top-K 太大或太小会怎样？
27. 如何设计带引用的回答格式？
28. 如何评估 Faithfulness 和 Citation Precision？
29. 检索不到证据时应该如何处理？

## Agent

30. ReAct 和 Plan-and-Execute 的区别？
31. Function Schema 如何设计得更稳定？
32. 工具调用超时、失败、重复调用分别怎么处理？
33. 如何做短期记忆和长期记忆？
34. 什么操作必须人工确认？
35. 多 Agent 什么时候是过度设计？

## 工程与系统设计

36. 100 倍数据量如何扩展流水线？
37. 如何做限流、重试、退避与熔断？
38. 如何观测检索质量与 Agent 成功率？
39. 如何控制 Token、延迟和费用？
40. Prompt Injection 和越权工具调用怎么防护？

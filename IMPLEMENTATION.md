# Implementation Methodology / 实现方法论

## English

### Architecture Overview

This project implements a comprehensive RAG evaluation framework that leverages vLLM's pooling model support to compare embedding and reranker models of different sizes. The architecture follows a modular design with clear separation of concerns.

### Core Components

#### 1. Configuration Management (`configs/model_config.yaml`)

Centralized configuration file defining:
- Embedding models (0.6B, 4B, 8B)
- Reranker models (0.6B, 4B, 8B)
- RAG evaluation datasets
- Server and evaluation parameters

Benefits:
- Single source of truth for all evaluation parameters
- Easy to modify and extend
- Supports version control for reproducibility

#### 2. vLLM Integration (`src/utils/vllm_rag_utils.py`)

Utility module providing:
- `EmbeddingModelWrapper`: Wraps vLLM embedding models with `LLM.embed()` API
- `RerankerModelWrapper`: Wraps vLLM reranker models with `LLM.score()` API
- Metric computation functions for retrieval and reranking
- Dataset loading utilities for BEIR benchmarks

Key Implementation Details:
- Uses vLLM's `runner="pooling"` for embedding/reranker models
- Handles Qwen3 reranker special configuration (hf_overrides)
- Implements cosine similarity computation for embeddings
- Provides batch processing support

#### 3. RAG Evaluation Module (`src/evaluators/rag_evaluator.py`)

Comprehensive evaluator implementing:
- **Retrieval Evaluation**: Uses embedding models to retrieve relevant documents
- **Reranking Evaluation**: Uses reranker models to rerank retrieved documents
- **End-to-End RAG**: Combines retrieval and reranking for complete RAG pipeline

Key Features:
- Supports multiple evaluation modes (retrieval-only, reranking-only, end-to-end)
- Computes standard RAG metrics (Recall@K, NDCG@K, MRR)
- Collects latency and throughput metrics
- Handles batch processing for efficiency

#### 4. Main Evaluation Orchestrator (`src/main.py`)

Coordinates the complete evaluation workflow:

1. **Initialization**: Loads configuration, creates results directory
2. **Model Evaluation Loop**: For each model size and type:
   - Creates model wrapper (embedding or reranker)
   - Evaluates on configured datasets
   - Collects metrics
3. **Combined RAG Evaluation**: Tests embedding + reranker combinations
4. **Summary Computation**: Aggregates results across models
5. **Results Persistence**: Saves complete results to JSON

Error Handling:
- Per-model error isolation (one failure doesn't stop others)
- Comprehensive logging for debugging
- Graceful handling of missing models or datasets

#### 5. Report Generation (`src/reports/report_generator.py`)

Generates comprehensive evaluation reports:
- Bilingual (English/Chinese) markdown reports
- Comparative tables for embedding models
- Comparative tables for reranker models
- Combined RAG performance analysis
- Conclusions and recommendations

Report Structure:
1. Executive Summary
2. Methodology
3. Evaluation Results (tables and metrics)
4. Detailed Analysis
5. Conclusions and Recommendations
6. Appendix (configuration and raw data)

### Evaluation Workflow

```
┌─────────────────┐
│ Load Config     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ For Each        │
│ Embedding Model │
└────────┬────────┘
         │
         ├──► Load Model
         │         │
         │         ▼
         │    For Each Dataset
         │         │
         │         ├──► Load Data
         │         ├──► Generate Embeddings
         │         ├──► Compute Similarities
         │         └──► Evaluate Retrieval
         │
         ▼
┌─────────────────┐
│ For Each        │
│ Reranker Model  │
└────────┬────────┘
         │
         ├──► Load Model
         │         │
         │         ▼
         │    For Each Dataset
         │         │
         │         ├──► Load Data
         │         ├──► Compute Scores
         │         └──► Evaluate Reranking
         │
         ▼
┌─────────────────┐
│ Combined RAG    │
│ Evaluation      │
└────────┬────────┘
         │
         ├──► Retrieve (Embedding)
         ├──► Rerank Top-K (Reranker)
         └──► Evaluate End-to-End
         │
         ▼
┌─────────────────┐
│ Compute Summary │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Save Results    │
└─────────────────┘
         │
         ▼
┌─────────────────┐
│ Generate Report │
└─────────────────┘
```

### Technical Decisions

#### Why vLLM Pooling Models?
- Native support for embedding and reranker models
- Efficient batch processing
- Easy to integrate with existing RAG pipelines
- Supports Qwen3 reranker special configuration

#### Why Separate Evaluators?
- Modular design allows independent evaluation of retrieval and reranking
- Can evaluate models separately or in combination
- Better code organization and maintainability

#### Why BEIR Datasets?
- Standard RAG evaluation benchmarks
- Multiple domains and task types
- Well-established evaluation protocols
- Easy to load via HuggingFace datasets

#### Why JSON + Markdown Reports?
- JSON: Machine-readable, easy to parse for further analysis
- Markdown: Human-readable, version-control friendly, can be converted to PDF/HTML

### Performance Considerations

1. **Batch Processing**: Process queries and documents in batches for efficiency
2. **Model Caching**: Reuse model instances across evaluations
3. **Memory Management**: Properly handle large datasets with limited memory
4. **GPU Utilization**: Maximize GPU usage with appropriate batch sizes

### RAG Metrics Explained

#### Retrieval Metrics
- **Recall@K**: Fraction of relevant documents retrieved in top-K
- **NDCG@K**: Normalized Discounted Cumulative Gain at K, considers ranking quality

#### Reranking Metrics
- **NDCG@K**: Ranking quality after reranking
- **MRR**: Mean Reciprocal Rank - average of 1/rank for first relevant document

#### Performance Metrics
- **Latency**: Time per query/document processing
- **Throughput**: Queries per second (QPS)

### Extensibility

The framework is designed for easy extension:

- **New Models**: Add configuration in `model_config.yaml`
- **New Datasets**: Implement dataset loading in `vllm_rag_utils.py`
- **New Metrics**: Add computation in evaluation modules
- **New Report Formats**: Extend `ReportGenerator` class

---

## 中文

### 架构概述

本项目实现了一个全面的 RAG 评估框架，利用 vLLM 的 pooling 模型支持来比较不同大小的 embedding 和 reranker 模型。架构采用模块化设计，职责清晰分离。

### 核心组件

#### 1. 配置管理 (`configs/model_config.yaml`)

集中式配置文件，定义：
- Embedding 模型（0.6B、4B、8B）
- Reranker 模型（0.6B、4B、8B）
- RAG 评估数据集
- 服务器和评估参数

优势：
- 所有评估参数的单一真实来源
- 易于修改和扩展
- 支持版本控制以实现可重现性

#### 2. vLLM 集成 (`src/utils/vllm_rag_utils.py`)

实用程序模块，提供：
- `EmbeddingModelWrapper`：使用 `LLM.embed()` API 包装 vLLM embedding 模型
- `RerankerModelWrapper`：使用 `LLM.score()` API 包装 vLLM reranker 模型
- 检索和重排序的指标计算函数
- BEIR 基准测试的数据集加载实用程序

关键实现细节：
- 使用 vLLM 的 `runner="pooling"` 用于 embedding/reranker 模型
- 处理 Qwen3 reranker 特殊配置（hf_overrides）
- 实现嵌入的余弦相似度计算
- 提供批处理支持

#### 3. RAG 评估模块 (`src/evaluators/rag_evaluator.py`)

全面的评估器，实现：
- **检索评估**：使用 embedding 模型检索相关文档
- **重排序评估**：使用 reranker 模型重排序检索到的文档
- **端到端 RAG**：结合检索和重排序以完成 RAG 管道

关键特性：
- 支持多种评估模式（仅检索、仅重排序、端到端）
- 计算标准 RAG 指标（Recall@K、NDCG@K、MRR）
- 收集延迟和吞吐量指标
- 处理批处理以提高效率

#### 4. 主评估编排器 (`src/main.py`)

协调完整的评估工作流：

1. **初始化**：加载配置，创建结果目录
2. **模型评估循环**：对于每个模型大小和类型：
   - 创建模型包装器（embedding 或 reranker）
   - 在配置的数据集上评估
   - 收集指标
3. **组合 RAG 评估**：测试 embedding + reranker 组合
4. **摘要计算**：跨模型聚合结果
5. **结果持久化**：将完整结果保存到 JSON

错误处理：
- 每个模型的错误隔离（一个失败不会停止其他）
- 全面的日志记录用于调试
- 优雅处理缺失的模型或数据集

#### 5. 报告生成 (`src/reports/report_generator.py`)

生成全面的评估报告：
- 双语（英文/中文）Markdown 报告
- Embedding 模型的比较表
- Reranker 模型的比较表
- 组合 RAG 性能分析
- 结论和建议

报告结构：
1. 执行摘要
2. 方法论
3. 评估结果（表格和指标）
4. 详细分析
5. 结论和建议
6. 附录（配置和原始数据）

### 评估工作流

```
┌─────────────────┐
│ 加载配置        │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 对于每个        │
│ Embedding 模型  │
└────────┬────────┘
         │
         ├──► 加载模型
         │         │
         │         ▼
         │    对于每个数据集
         │         │
         │         ├──► 加载数据
         │         ├──► 生成嵌入
         │         ├──► 计算相似度
         │         └──► 评估检索
         │
         ▼
┌─────────────────┐
│ 对于每个        │
│ Reranker 模型   │
└────────┬────────┘
         │
         ├──► 加载模型
         │         │
         │         ▼
         │    对于每个数据集
         │         │
         │         ├──► 加载数据
         │         ├──► 计算分数
         │         └──► 评估重排序
         │
         ▼
┌─────────────────┐
│ 组合 RAG        │
│ 评估            │
└────────┬────────┘
         │
         ├──► 检索（Embedding）
         ├──► 重排序 Top-K（Reranker）
         └──► 评估端到端
         │
         ▼
┌─────────────────┐
│ 计算摘要        │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 保存结果        │
└─────────────────┘
         │
         ▼
┌─────────────────┐
│ 生成报告        │
└─────────────────┘
```

### 技术决策

#### 为什么使用 vLLM Pooling 模型？
- 原生支持 embedding 和 reranker 模型
- 高效的批处理
- 易于与现有 RAG 管道集成
- 支持 Qwen3 reranker 特殊配置

#### 为什么分离评估器？
- 模块化设计允许独立评估检索和重排序
- 可以单独或组合评估模型
- 更好的代码组织和可维护性

#### 为什么使用 BEIR 数据集？
- 标准 RAG 评估基准测试
- 多个领域和任务类型
- 完善的评估协议
- 易于通过 HuggingFace datasets 加载

#### 为什么使用 JSON + Markdown 报告？
- JSON：机器可读，易于解析以进行进一步分析
- Markdown：人类可读，版本控制友好，可以转换为 PDF/HTML

### 性能考虑

1. **批处理**：批量处理查询和文档以提高效率
2. **模型缓存**：在评估之间重用模型实例
3. **内存管理**：正确处理内存有限的大型数据集
4. **GPU 利用率**：使用适当的批次大小最大化 GPU 使用

### RAG 指标说明

#### 检索指标
- **Recall@K**：在 top-K 中检索到的相关文档的比例
- **NDCG@K**：K 处的归一化折扣累积增益，考虑排名质量

#### 重排序指标
- **NDCG@K**：重排序后的排名质量
- **MRR**：平均倒数排名 - 第一个相关文档的 1/rank 的平均值

#### 性能指标
- **延迟**：每个查询/文档处理的时间
- **吞吐量**：每秒查询数（QPS）

### 可扩展性

框架设计易于扩展：

- **新模型**：在 `model_config.yaml` 中添加配置
- **新数据集**：在 `vllm_rag_utils.py` 中实现数据集加载
- **新指标**：在评估模块中添加计算
- **新报告格式**：扩展 `ReportGenerator` 类


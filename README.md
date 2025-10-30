# Qwen3 RAG Performance Benchmark

# Qwen3 RAG 性能基准测试

> **English | [中文](#中文)**

## English

### Overview

This project provides a comprehensive benchmarking framework for evaluating RAG (Retrieval-Augmented Generation) performance using Qwen3 embedding and reranker models of different sizes (0.6B, 4B, 8B). It compares retrieval quality, reranking effectiveness, and end-to-end RAG performance to help determine the optimal model configuration for RAG workflows.

### Features

- **Multi-Size Comparison**: Evaluates three model sizes (0.6B, 4B, 8B) for both embedding and reranker models
- **Comprehensive RAG Evaluation**: Tests retrieval, reranking, and end-to-end RAG performance
- **Multiple Datasets**: Supports BEIR benchmark datasets (NQ, HotpotQA, FiQA, MS MARCO)
- **vLLM Integration**: Leverages vLLM's pooling model support for efficient inference
- **Detailed Reporting**: Generates professional, bilingual evaluation reports
- **Automated Workflow**: Fully automated evaluation pipeline

### Project Structure

```
qwen3-rag-performance-benchmark/
├── configs/              # Configuration files / 配置文件
│   └── model_config.yaml
├── src/                  # Source code / 源代码
│   ├── evaluators/       # RAG evaluation modules / RAG 评估模块
│   ├── utils/            # Utility functions / 工具函数
│   ├── reports/          # Report generation / 报告生成
│   ├── rag/              # RAG-specific utilities / RAG 特定工具
│   └── main.py          # Main evaluation script / 主评估脚本
├── tests/                # Test files / 测试文件
├── datasets/             # Dataset cache / 数据集缓存
├── results/              # Evaluation results / 评估结果
└── README.md
```

### Installation

#### Prerequisites

- Python 3.8+
- CUDA-capable GPU with sufficient VRAM
- vLLM installed (with pooling model support)

#### Setup

1. Clone or download this project:
```bash
cd ~/Desktop/qwen3-rag-performance-benchmark
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure vLLM is properly installed:
```bash
pip install vllm[all]
```

### Usage

#### Basic Evaluation

Run the complete RAG evaluation workflow:

```bash
python src/main.py --config configs/model_config.yaml
```

#### Evaluate Specific Model Type

Evaluate only embedding or reranker models:

```bash
# Embedding models only / 仅 embedding 模型
python src/main.py --config configs/model_config.yaml --model-type embedding

# Reranker models only / 仅 reranker 模型
python src/main.py --config configs/model_config.yaml --model-type reranker

# Combined RAG / 组合 RAG
python src/main.py --config configs/model_config.yaml --model-type combined
```

#### Generate Report

After evaluation, generate a comprehensive report:

```bash
python src/reports/report_generator.py results/<timestamp>/rag_evaluation_results.json --language both
```

### Configuration

Edit `configs/model_config.yaml` to customize:

- Model variants (embedding and reranker models)
- Benchmark datasets and sample sizes
- Server configuration (GPU memory, parallelism)
- RAG evaluation parameters (top-K values, batch sizes)

### Evaluation Datasets

- **NQ (Natural Questions)**: Question answering dataset
- **HotpotQA**: Multi-hop reasoning dataset
- **FiQA**: Financial question answering
- **MS MARCO**: Passage ranking dataset

### Results

Evaluation results are saved in `results/<timestamp>/` with:

- `rag_evaluation_results.json`: Complete results in JSON format
- `reports/rag_evaluation_report_*.md`: Comprehensive Markdown reports

### Methodology

1. **Model Loading**: Load embedding and reranker models using vLLM
2. **Dataset Preparation**: Load and preprocess BEIR benchmark datasets
3. **Retrieval Evaluation**: Test embedding models for document retrieval
4. **Reranking Evaluation**: Test reranker models for document reranking
5. **End-to-End Evaluation**: Test combined RAG pipeline
6. **Metrics Collection**: Collect Recall@K, NDCG@K, MRR, latency, throughput
7. **Report Generation**: Generate detailed bilingual reports

### Key Metrics

- **Retrieval Metrics**: Recall@K, NDCG@K (K=1,5,10)
- **Reranking Metrics**: NDCG@K (K=1,3,5), MRR
- **Performance Metrics**: Latency (mean, p50, p95, p99), Throughput (QPS)

### Interpreting Results

- **0.6B Models**: Fastest inference, lower memory, acceptable accuracy
- **4B Models**: Balanced accuracy and performance, good for production
- **8B Models**: Highest accuracy, best RAG performance, requires more resources

### Best Practices

1. **Hardware Requirements**: Ensure sufficient GPU memory for the models
2. **Batch Processing**: Use appropriate batch sizes for efficient evaluation
3. **Dataset Limiting**: Limit dataset size for faster evaluation during development
4. **Model Matching**: Use matching sizes for embedding and reranker models

### Troubleshooting

**Model loading errors:**
- Check GPU memory availability
- Verify vLLM installation
- Ensure model names are correct

**Dataset loading errors:**
- Install datasets library: `pip install datasets`
- Check internet connection for dataset downloads
- Verify dataset names in configuration

**Memory errors:**
- Reduce batch size in configuration
- Limit number of queries/documents
- Use tensor parallelism if multiple GPUs available

### Contributing

This project is designed for evaluating RAG performance. Contributions for additional datasets, evaluation metrics, or model configurations are welcome.

### License

SPDX-License-Identifier: Apache-2.0

---

## 中文

### 概述

本项目提供了一个全面的基准测试框架，用于评估使用不同大小（0.6B、4B、8B）的 Qwen3 embedding 和 reranker 模型的 RAG（检索增强生成）性能。它比较检索质量、重排序有效性和端到端 RAG 性能，以帮助确定 RAG 工作流的最佳模型配置。

### 特性

- **多尺寸比较**：评估 embedding 和 reranker 模型的三种模型大小（0.6B、4B、8B）
- **全面 RAG 评估**：测试检索、重排序和端到端 RAG 性能
- **多数据集**：支持 BEIR 基准测试数据集（NQ、HotpotQA、FiQA、MS MARCO）
- **vLLM 集成**：利用 vLLM 的 pooling 模型支持进行高效推理
- **详细报告**：生成专业的中英文双语评估报告
- **自动化工作流**：完全自动化的评估流程

### 项目结构

```
qwen3-rag-performance-benchmark/
├── configs/              # 配置文件
│   └── model_config.yaml
├── src/                  # 源代码
│   ├── evaluators/       # RAG 评估模块
│   ├── utils/            # 工具函数
│   ├── reports/          # 报告生成
│   ├── rag/              # RAG 特定工具
│   └── main.py          # 主评估脚本
├── tests/                # 测试文件
├── datasets/             # 数据集缓存
├── results/              # 评估结果
└── README.md
```

### 安装

#### 前置要求

- Python 3.8+
- 支持 CUDA 的 GPU，具有足够的显存
- 已安装 vLLM（支持 pooling 模型）

#### 设置

1. 克隆或下载此项目：
```bash
cd ~/Desktop/qwen3-rag-performance-benchmark
```

2. 安装依赖：
```bash
pip install -r requirements.txt
```

3. 确保 vLLM 已正确安装：
```bash
pip install vllm[all]
```

### 使用方法

#### 基本评估

运行完整的 RAG 评估工作流：

```bash
python src/main.py --config configs/model_config.yaml
```

#### 评估特定模型类型

仅评估 embedding 或 reranker 模型：

```bash
# 仅 embedding 模型
python src/main.py --config configs/model_config.yaml --model-type embedding

# 仅 reranker 模型
python src/main.py --config configs/model_config.yaml --model-type reranker

# 组合 RAG
python src/main.py --config configs/model_config.yaml --model-type combined
```

#### 生成报告

评估后，生成综合报告：

```bash
python src/reports/report_generator.py results/<timestamp>/rag_evaluation_results.json --language both
```

### 配置

编辑 `configs/model_config.yaml` 以自定义：

- 模型变体（embedding 和 reranker 模型）
- 基准测试数据集和样本大小
- 服务器配置（GPU 内存、并行度）
- RAG 评估参数（top-K 值、批次大小）

### 评估数据集

- **NQ (Natural Questions)**：问答数据集
- **HotpotQA**：多跳推理数据集
- **FiQA**：金融问答
- **MS MARCO**：段落排序数据集

### 结果

评估结果保存在 `results/<timestamp>/` 中，包含：

- `rag_evaluation_results.json`：JSON 格式的完整结果
- `reports/rag_evaluation_report_*.md`：详细的 Markdown 报告

### 方法论

1. **模型加载**：使用 vLLM 加载 embedding 和 reranker 模型
2. **数据集准备**：加载和预处理 BEIR 基准测试数据集
3. **检索评估**：测试 embedding 模型的文档检索
4. **重排序评估**：测试 reranker 模型的文档重排序
5. **端到端评估**：测试组合 RAG 管道
6. **指标收集**：收集 Recall@K、NDCG@K、MRR、延迟、吞吐量
7. **报告生成**：生成详细的中英文双语报告

### 关键指标

- **检索指标**：Recall@K、NDCG@K (K=1,5,10)
- **重排序指标**：NDCG@K (K=1,3,5)、MRR
- **性能指标**：延迟（平均值、p50、p95、p99）、吞吐量（QPS）

### 结果解读

- **0.6B 模型**：最快推理、更低内存、可接受的精度
- **4B 模型**：精度和性能平衡，适合生产
- **8B 模型**：最高精度、最佳 RAG 性能、需要更多资源

### 最佳实践

1. **硬件要求**：确保 GPU 内存足以运行模型
2. **批处理**：使用适当的批次大小进行高效评估
3. **数据集限制**：在开发期间限制数据集大小以加快评估
4. **模型匹配**：对 embedding 和 reranker 模型使用匹配的大小

### 故障排除

**模型加载错误：**
- 检查 GPU 内存可用性
- 验证 vLLM 安装
- 确保模型名称正确

**数据集加载错误：**
- 安装 datasets 库：`pip install datasets`
- 检查数据集下载的网络连接
- 验证配置中的数据集名称

**内存错误：**
- 在配置中减少批次大小
- 限制查询/文档数量
- 如果有多个 GPU，使用张量并行

### 贡献

本项目旨在评估 RAG 性能。欢迎为额外的数据集、评估指标或模型配置做出贡献。

### 许可证

SPDX-License-Identifier: Apache-2.0

---

## GitHub Description

Comprehensive benchmarking framework for evaluating RAG performance using Qwen3 embedding and reranker models (0.6B, 4B, 8B). Compare retrieval quality, reranking effectiveness, and end-to-end RAG performance across BEIR datasets. Includes automated evaluation pipeline, detailed bilingual reports, and performance analysis.


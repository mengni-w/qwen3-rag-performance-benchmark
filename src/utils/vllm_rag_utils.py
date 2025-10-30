#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
vLLM RAG Utilities / vLLM RAG 工具

This module provides utilities for integrating vLLM embedding and reranker models
into RAG evaluation workflows.

该模块提供将 vLLM embedding 和 reranker 模型集成到 RAG 评估工作流的实用程序。
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from vllm import LLM

logger = logging.getLogger(__name__)


class EmbeddingModelWrapper:
    """
    Wrapper for vLLM embedding models / vLLM embedding 模型的包装器
    """
    
    def __init__(
        self,
        model_name: str,
        runner: str = "pooling",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        trust_remote_code: bool = True,
        **kwargs
    ):
        """
        Initialize embedding model / 初始化 embedding 模型
        
        Args:
            model_name: Model identifier / 模型标识符
            runner: Model runner type / 模型运行器类型
            tensor_parallel_size: Tensor parallelism size / 张量并行大小
            gpu_memory_utilization: GPU memory utilization / GPU 内存利用率
            trust_remote_code: Trust remote code / 信任远程代码
            **kwargs: Additional vLLM arguments / 其他 vLLM 参数
        """
        logger.info(f"Loading embedding model / 加载 embedding 模型: {model_name}")
        
        llm_kwargs = {
            "model": model_name,
            "runner": runner,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "trust_remote_code": trust_remote_code,
        }
        llm_kwargs.update(kwargs)
        
        self.llm = LLM(**llm_kwargs)
        self.model_name = model_name
    
    def embed(self, texts: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        """
        Generate embeddings for texts / 为文本生成嵌入
        
        Args:
            texts: List of input texts / 输入文本列表
            batch_size: Batch size for processing / 处理批次大小
            
        Returns:
            Embedding vectors as numpy array / 嵌入向量（numpy 数组）
        """
        if batch_size:
            # Process in batches / 分批处理
            embeddings = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                outputs = self.llm.embed(batch, use_tqdm=False)
                batch_embeds = np.array([out.outputs.embedding for out in outputs])
                embeddings.append(batch_embeds)
            return np.vstack(embeddings)
        else:
            outputs = self.llm.embed(texts, use_tqdm=False)
            return np.array([out.outputs.embedding for out in outputs])
    
    def compute_similarity(
        self,
        query_embeddings: np.ndarray,
        doc_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        Compute cosine similarity between queries and documents
        计算查询和文档之间的余弦相似度
        
        Args:
            query_embeddings: Query embedding vectors / 查询嵌入向量
            doc_embeddings: Document embedding vectors / 文档嵌入向量
            
        Returns:
            Similarity scores matrix / 相似度分数矩阵
        """
        # Normalize embeddings / 归一化嵌入
        query_norm = query_embeddings / np.linalg.norm(
            query_embeddings, axis=1, keepdims=True
        )
        doc_norm = doc_embeddings / np.linalg.norm(
            doc_embeddings, axis=1, keepdims=True
        )
        
        # Compute cosine similarity / 计算余弦相似度
        similarity = np.dot(query_norm, doc_norm.T)
        return similarity


class RerankerModelWrapper:
    """
    Wrapper for vLLM reranker models / vLLM reranker 模型的包装器
    """
    
    def __init__(
        self,
        model_name: str,
        runner: str = "pooling",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        trust_remote_code: bool = True,
        hf_overrides: Optional[Dict] = None,
        **kwargs
    ):
        """
        Initialize reranker model / 初始化 reranker 模型
        
        Args:
            model_name: Model identifier / 模型标识符
            runner: Model runner type / 模型运行器类型
            tensor_parallel_size: Tensor parallelism size / 张量并行大小
            gpu_memory_utilization: GPU memory utilization / GPU 内存利用率
            trust_remote_code: Trust remote code / 信任远程代码
            hf_overrides: HuggingFace model overrides / HuggingFace 模型覆盖
            **kwargs: Additional vLLM arguments / 其他 vLLM 参数
        """
        logger.info(f"Loading reranker model / 加载 reranker 模型: {model_name}")
        
        llm_kwargs = {
            "model": model_name,
            "runner": runner,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "trust_remote_code": trust_remote_code,
        }
        
        if hf_overrides:
            llm_kwargs["hf_overrides"] = hf_overrides
        
        llm_kwargs.update(kwargs)
        
        self.llm = LLM(**llm_kwargs)
        self.model_name = model_name
    
    def score(
        self,
        queries: List[str],
        documents: List[str],
        batch_size: Optional[int] = None
    ) -> np.ndarray:
        """
        Compute reranking scores for query-document pairs
        计算查询-文档对的重排序分数
        
        Args:
            queries: List of query texts / 查询文本列表
            documents: List of document texts / 文档文本列表
            batch_size: Batch size for processing / 处理批次大小
            
        Returns:
            Reranking scores / 重排序分数
        """
        if len(queries) != len(documents):
            raise ValueError(
                "Queries and documents must have same length / "
                "查询和文档必须具有相同长度"
            )
        
        if batch_size:
            # Process in batches / 分批处理
            scores = []
            for i in range(0, len(queries), batch_size):
                batch_queries = queries[i:i + batch_size]
                batch_docs = documents[i:i + batch_size]
                outputs = self.llm.score(
                    batch_queries, batch_docs, use_tqdm=False
                )
                batch_scores = np.array([out.outputs.score for out in outputs])
                scores.append(batch_scores)
            return np.concatenate(scores)
        else:
            outputs = self.llm.score(queries, documents, use_tqdm=False)
            return np.array([out.outputs.score for out in outputs])


class LatencyCollector:
    """
    Collect latency metrics during evaluation / 在评估期间收集延迟指标
    """
    
    def __init__(self):
        """Initialize latency collector / 初始化延迟收集器"""
        self.latencies: List[float] = []
        self.start_time: Optional[float] = None
    
    def start(self):
        """Start timing / 开始计时"""
        self.start_time = time.perf_counter()
    
    def stop(self) -> float:
        """
        Stop timing and record latency / 停止计时并记录延迟
        
        Returns:
            Elapsed time in seconds / 经过的时间（秒）
        """
        if self.start_time is None:
            raise ValueError("Timer not started / 计时器未启动")
        elapsed = time.perf_counter() - self.start_time
        self.latencies.append(elapsed)
        self.start_time = None
        return elapsed
    
    def get_stats(self) -> Dict[str, float]:
        """
        Get latency statistics / 获取延迟统计信息
        
        Returns:
            Dictionary with mean, median, p50, p95, p99 latencies
            包含平均值、中位数、p50、p95、p99 延迟的字典
        """
        if not self.latencies:
            return {}
        
        sorted_latencies = sorted(self.latencies)
        n = len(sorted_latencies)
        
        return {
            "mean": sum(self.latencies) / n,
            "median": sorted_latencies[n // 2],
            "p50": sorted_latencies[int(n * 0.50)],
            "p95": sorted_latencies[int(n * 0.95)],
            "p99": sorted_latencies[int(n * 0.99)],
            "min": min(self.latencies),
            "max": max(self.latencies),
        }


def load_beir_dataset(dataset_name: str, split: str = "test"):
    """
    Load BEIR dataset / 加载 BEIR 数据集
    
    Args:
        dataset_name: Name of the BEIR dataset / BEIR 数据集名称
        split: Dataset split / 数据集分割
        
    Returns:
        Dataset object with queries, documents, and qrels / 包含查询、文档和 qrels 的数据集对象
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "datasets library required. Install with: pip install datasets"
        )
    
    logger.info(f"Loading BEIR dataset / 加载 BEIR 数据集: {dataset_name}")
    
    # Load BEIR dataset / 加载 BEIR 数据集
    # Format: BeIR/dataset_name
    beir_dataset_name = f"BeIR/{dataset_name}"
    
    try:
        dataset = load_dataset(beir_dataset_name, split=split)
        return dataset
    except Exception as e:
        logger.error(f"Failed to load dataset / 加载数据集失败: {e}")
        raise


def compute_retrieval_metrics(
    similarities: np.ndarray,
    qrels: Dict[int, Dict[int, int]],
    query_ids: List[int],
    doc_ids: List[int],
    k_values: List[int] = [1, 5, 10]
) -> Dict[str, float]:
    """
    Compute retrieval metrics (Recall@K, NDCG@K) / 计算检索指标（Recall@K, NDCG@K）
    
    Args:
        similarities: Similarity matrix between queries and documents
                     查询和文档之间的相似度矩阵
        qrels: Query relevance judgments / 查询相关性判断
        query_ids: List of query IDs / 查询 ID 列表
        doc_ids: List of document IDs / 文档 ID 列表
        k_values: List of K values for metrics / 指标的 K 值列表
        
    Returns:
        Dictionary of retrieval metrics / 检索指标字典
    """
    metrics = {}
    
    # Create doc_id to index mapping / 创建 doc_id 到索引的映射
    doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}
    
    for k in k_values:
        recalls = []
        ndcgs = []
        
        for q_idx, query_id in enumerate(query_ids):
            if query_id not in qrels:
                continue
            
            # Get relevant documents for this query / 获取此查询的相关文档
            relevant_docs = set(qrels[query_id].keys())
            if not relevant_docs:
                continue
            
            # Get top-k document indices / 获取 top-k 文档索引
            top_k_indices = np.argsort(similarities[q_idx])[::-1][:k]
            top_k_doc_ids = [doc_ids[idx] for idx in top_k_indices]
            
            # Compute Recall@K / 计算 Recall@K
            retrieved_relevant = len(
                set(top_k_doc_ids) & relevant_docs
            )
            recall = retrieved_relevant / len(relevant_docs)
            recalls.append(recall)
            
            # Compute NDCG@K / 计算 NDCG@K
            dcg = 0.0
            for rank, doc_id in enumerate(top_k_doc_ids[:k], 1):
                if doc_id in relevant_docs:
                    relevance = qrels[query_id].get(doc_id, 0)
                    dcg += relevance / np.log2(rank + 1)
            
            # Ideal DCG / 理想 DCG
            ideal_relevances = sorted(
                [qrels[query_id].get(doc_id, 0) for doc_id in relevant_docs],
                reverse=True
            )[:k]
            idcg = sum(
                rel / np.log2(rank + 1)
                for rank, rel in enumerate(ideal_relevances, 1)
            )
            
            ndcg = dcg / idcg if idcg > 0 else 0.0
            ndcgs.append(ndcg)
        
        metrics[f"recall@{k}"] = np.mean(recalls) if recalls else 0.0
        metrics[f"ndcg@{k}"] = np.mean(ndcgs) if ndcgs else 0.0
    
    return metrics


def compute_rerank_metrics(
    scores: np.ndarray,
    qrels: Dict[int, Dict[int, int]],
    query_ids: List[int],
    doc_ids: List[int],
    k_values: List[int] = [1, 3, 5]
) -> Dict[str, float]:
    """
    Compute reranking metrics (NDCG@K, MRR) / 计算重排序指标（NDCG@K, MRR）
    
    Args:
        scores: Reranking scores for query-document pairs
                查询-文档对的重排序分数
        qrels: Query relevance judgments / 查询相关性判断
        query_ids: List of query IDs / 查询 ID 列表
        doc_ids: List of document IDs / 文档 ID 列表
        k_values: List of K values for metrics / 指标的 K 值列表
        
    Returns:
        Dictionary of reranking metrics / 重排序指标字典
    """
    metrics = {}
    
    for k in k_values:
        ndcgs = []
        
        for q_idx, query_id in enumerate(query_ids):
            if query_id not in qrels:
                continue
            
            relevant_docs = set(qrels[query_id].keys())
            if not relevant_docs:
                continue
            
            # Get top-k document indices / 获取 top-k 文档索引
            top_k_indices = np.argsort(scores[q_idx])[::-1][:k]
            top_k_doc_ids = [doc_ids[idx] for idx in top_k_indices]
            
            # Compute NDCG@K / 计算 NDCG@K
            dcg = 0.0
            for rank, doc_id in enumerate(top_k_doc_ids[:k], 1):
                if doc_id in relevant_docs:
                    relevance = qrels[query_id].get(doc_id, 0)
                    dcg += relevance / np.log2(rank + 1)
            
            ideal_relevances = sorted(
                [qrels[query_id].get(doc_id, 0) for doc_id in relevant_docs],
                reverse=True
            )[:k]
            idcg = sum(
                rel / np.log2(rank + 1)
                for rank, rel in enumerate(ideal_relevances, 1)
            )
            
            ndcg = dcg / idcg if idcg > 0 else 0.0
            ndcgs.append(ndcg)
        
        metrics[f"ndcg@{k}"] = np.mean(ndcgs) if ndcgs else 0.0
    
    # Compute MRR / 计算 MRR
    mrr_scores = []
    for q_idx, query_id in enumerate(query_ids):
        if query_id not in qrels:
            continue
        
        relevant_docs = set(qrels[query_id].keys())
        if not relevant_docs:
            continue
        
        sorted_indices = np.argsort(scores[q_idx])[::-1]
        sorted_doc_ids = [doc_ids[idx] for idx in sorted_indices]
        
        for rank, doc_id in enumerate(sorted_doc_ids, 1):
            if doc_id in relevant_docs:
                mrr_scores.append(1.0 / rank)
                break
    
    metrics["mrr"] = np.mean(mrr_scores) if mrr_scores else 0.0
    
    return metrics


#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
RAG Evaluator / RAG 评估器

This module implements RAG performance evaluation for embedding and reranker models.
该模块实现 embedding 和 reranker 模型的 RAG 性能评估。
"""

import logging
import time
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from src.utils.vllm_rag_utils import (
    EmbeddingModelWrapper,
    RerankerModelWrapper,
    LatencyCollector,
    compute_retrieval_metrics,
    compute_rerank_metrics,
    load_beir_dataset,
)

logger = logging.getLogger(__name__)


class RAGEvaluator:
    """
    Comprehensive RAG performance evaluator / 全面的 RAG 性能评估器
    """
    
    def __init__(
        self,
        embedding_model: Optional[EmbeddingModelWrapper] = None,
        reranker_model: Optional[RerankerModelWrapper] = None,
        batch_size: int = 32,
        top_k_retrieval: int = 10,
        top_k_rerank: int = 5,
    ):
        """
        Initialize RAG evaluator / 初始化 RAG 评估器
        
        Args:
            embedding_model: Embedding model wrapper / Embedding 模型包装器
            reranker_model: Reranker model wrapper / Reranker 模型包装器
            batch_size: Batch size for processing / 处理批次大小
            top_k_retrieval: Top K for retrieval / 检索的 Top K
            top_k_rerank: Top K for reranking / 重排序的 Top K
        """
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.batch_size = batch_size
        self.top_k_retrieval = top_k_retrieval
        self.top_k_rerank = top_k_rerank
        
        self.latency_collector = LatencyCollector()
    
    def evaluate_retrieval(
        self,
        queries: List[str],
        documents: List[str],
        qrels: Dict[int, Dict[int, int]],
        query_ids: List[int],
        doc_ids: List[int],
    ) -> Dict[str, Any]:
        """
        Evaluate retrieval performance using embedding model
        使用 embedding 模型评估检索性能
        
        Args:
            queries: List of query texts / 查询文本列表
            documents: List of document texts / 文档文本列表
            qrels: Query relevance judgments / 查询相关性判断
            query_ids: List of query IDs / 查询 ID 列表
            doc_ids: List of document IDs / 文档 ID 列表
            
        Returns:
            Retrieval evaluation results / 检索评估结果
        """
        if self.embedding_model is None:
            raise ValueError("Embedding model not provided / 未提供 embedding 模型")
        
        logger.info(
            f"Evaluating retrieval / 评估检索: {len(queries)} queries, "
            f"{len(documents)} documents"
        )
        
        # Generate embeddings / 生成嵌入
        self.latency_collector.start()
        query_embeddings = self.embedding_model.embed(
            queries, batch_size=self.batch_size
        )
        doc_embeddings = self.embedding_model.embed(
            documents, batch_size=self.batch_size
        )
        embed_latency = self.latency_collector.stop()
        
        # Compute similarities / 计算相似度
        self.latency_collector.start()
        similarities = self.embedding_model.compute_similarity(
            query_embeddings, doc_embeddings
        )
        similarity_latency = self.latency_collector.stop()
        
        # Compute metrics / 计算指标
        metrics = compute_retrieval_metrics(
            similarities,
            qrels,
            query_ids,
            doc_ids,
            k_values=[1, 5, 10]
        )
        
        # Add latency metrics / 添加延迟指标
        metrics["embedding_latency"] = embed_latency
        metrics["similarity_latency"] = similarity_latency
        metrics["total_latency"] = embed_latency + similarity_latency
        metrics["throughput"] = len(queries) / metrics["total_latency"]
        
        return {
            "metrics": metrics,
            "similarities": similarities.tolist(),
        }
    
    def evaluate_reranking(
        self,
        queries: List[str],
        documents: List[str],
        qrels: Dict[int, Dict[int, int]],
        query_ids: List[int],
        doc_ids: List[int],
    ) -> Dict[str, Any]:
        """
        Evaluate reranking performance using reranker model
        使用 reranker 模型评估重排序性能
        
        Args:
            queries: List of query texts / 查询文本列表
            documents: List of document texts / 文档文本列表
            qrels: Query relevance judgments / 查询相关性判断
            query_ids: List of query IDs / 查询 ID 列表
            doc_ids: List of document IDs / 文档 ID 列表
            
        Returns:
            Reranking evaluation results / 重排序评估结果
        """
        if self.reranker_model is None:
            raise ValueError("Reranker model not provided / 未提供 reranker 模型")
        
        logger.info(
            f"Evaluating reranking / 评估重排序: {len(queries)} query-document pairs"
        )
        
        # Compute reranking scores / 计算重排序分数
        self.latency_collector.start()
        scores = self.reranker_model.score(
            queries, documents, batch_size=self.batch_size
        )
        rerank_latency = self.latency_collector.stop()
        
        # Reshape scores if needed / 如果需要则重塑分数
        if scores.ndim == 1:
            scores = scores.reshape(len(queries), -1)
        
        # Compute metrics / 计算指标
        metrics = compute_rerank_metrics(
            scores,
            qrels,
            query_ids,
            doc_ids,
            k_values=[1, 3, 5]
        )
        
        # Add latency metrics / 添加延迟指标
        metrics["rerank_latency"] = rerank_latency
        metrics["throughput"] = len(queries) / rerank_latency
        
        return {
            "metrics": metrics,
            "scores": scores.tolist(),
        }
    
    def evaluate_end_to_end_rag(
        self,
        queries: List[str],
        documents: List[str],
        qrels: Dict[int, Dict[int, int]],
        query_ids: List[int],
        doc_ids: List[int],
    ) -> Dict[str, Any]:
        """
        Evaluate end-to-end RAG performance (retrieval + reranking)
        评估端到端 RAG 性能（检索 + 重排序）
        
        Args:
            queries: List of query texts / 查询文本列表
            documents: List of document texts / 文档文本列表
            qrels: Query relevance judgments / 查询相关性判断
            query_ids: List of query IDs / 查询 ID 列表
            doc_ids: List of document IDs / 文档 ID 列表
            
        Returns:
            End-to-end RAG evaluation results / 端到端 RAG 评估结果
        """
        if self.embedding_model is None or self.reranker_model is None:
            raise ValueError(
                "Both embedding and reranker models required / "
                "需要 embedding 和 reranker 模型"
            )
        
        logger.info(
            f"Evaluating end-to-end RAG / 评估端到端 RAG: "
            f"{len(queries)} queries, {len(documents)} documents"
        )
        
        start_time = time.perf_counter()
        
        # Step 1: Retrieval using embedding model / 步骤 1：使用 embedding 模型检索
        retrieval_results = self.evaluate_retrieval(
            queries, documents, qrels, query_ids, doc_ids
        )
        retrieval_similarities = np.array(retrieval_results["similarities"])
        
        # Step 2: Get top-K documents for each query / 步骤 2：获取每个查询的 top-K 文档
        top_k_docs_per_query = []
        top_k_doc_ids_per_query = []
        
        for q_idx in range(len(queries)):
            top_k_indices = np.argsort(retrieval_similarities[q_idx])[::-1][
                :self.top_k_retrieval
            ]
            top_k_docs = [documents[idx] for idx in top_k_indices]
            top_k_doc_ids = [doc_ids[idx] for idx in top_k_indices]
            
            top_k_docs_per_query.append(top_k_docs)
            top_k_doc_ids_per_query.append(top_k_doc_ids)
        
        # Step 3: Rerank top-K documents / 步骤 3：重排序 top-K 文档
        rerank_queries = []
        rerank_docs = []
        rerank_query_ids = []
        rerank_doc_ids = []
        
        for q_idx, query in enumerate(queries):
            for doc, doc_id in zip(
                top_k_docs_per_query[q_idx],
                top_k_doc_ids_per_query[q_idx]
            ):
                rerank_queries.append(query)
                rerank_docs.append(doc)
                rerank_query_ids.append(query_ids[q_idx])
                rerank_doc_ids.append(doc_id)
        
        # Compute reranking scores / 计算重排序分数
        self.latency_collector.start()
        rerank_scores = self.reranker_model.score(
            rerank_queries, rerank_docs, batch_size=self.batch_size
        )
        rerank_latency = self.latency_collector.stop()
        
        # Reshape scores / 重塑分数
        rerank_scores = rerank_scores.reshape(len(queries), self.top_k_retrieval)
        
        # Get reranked top-K / 获取重排序后的 top-K
        reranked_top_k_doc_ids_per_query = []
        for q_idx in range(len(queries)):
            sorted_indices = np.argsort(rerank_scores[q_idx])[::-1][:self.top_k_rerank]
            reranked_doc_ids = [
                top_k_doc_ids_per_query[q_idx][idx] for idx in sorted_indices
            ]
            reranked_top_k_doc_ids_per_query.append(reranked_doc_ids)
        
        # Compute final metrics / 计算最终指标
        # Create a combined similarity matrix with reranked scores / 
        # 使用重排序分数创建组合相似度矩阵
        final_similarities = np.zeros_like(retrieval_similarities)
        for q_idx in range(len(queries)):
            for rank, doc_id in enumerate(reranked_top_k_doc_ids_per_query[q_idx]):
                doc_idx = doc_ids.index(doc_id)
                # Use higher scores for reranked documents / 为重排序的文档使用更高的分数
                final_similarities[q_idx, doc_idx] = (
                    retrieval_similarities[q_idx, doc_idx] + (len(reranked_top_k_doc_ids_per_query[q_idx]) - rank) * 0.1
                )
        
        final_metrics = compute_retrieval_metrics(
            final_similarities,
            qrels,
            query_ids,
            doc_ids,
            k_values=[1, 3, 5]
        )
        
        # Add latency metrics / 添加延迟指标
        total_latency = time.perf_counter() - start_time
        final_metrics["total_latency"] = total_latency
        final_metrics["retrieval_latency"] = retrieval_results["metrics"]["total_latency"]
        final_metrics["rerank_latency"] = rerank_latency
        final_metrics["throughput"] = len(queries) / total_latency
        
        return {
            "metrics": final_metrics,
            "retrieval_metrics": retrieval_results["metrics"],
            "rerank_metrics": {
                "rerank_latency": rerank_latency,
            },
        }
    
    def evaluate_dataset(
        self,
        dataset_name: str,
        num_queries: Optional[int] = None,
        num_documents: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate RAG performance on a BEIR dataset / 在 BEIR 数据集上评估 RAG 性能
        
        Args:
            dataset_name: Name of the BEIR dataset / BEIR 数据集名称
            num_queries: Limit number of queries / 限制查询数量
            num_documents: Limit number of documents / 限制文档数量
            
        Returns:
            Dataset evaluation results / 数据集评估结果
        """
        logger.info(f"Loading dataset / 加载数据集: {dataset_name}")
        
        # Load dataset / 加载数据集
        dataset = load_beir_dataset(dataset_name)
        
        # Extract queries, documents, and qrels / 提取查询、文档和 qrels
        # This is a simplified version - actual BEIR datasets have specific formats
        # 这是简化版本 - 实际的 BEIR 数据集有特定格式
        queries = []
        documents = []
        qrels = {}
        query_ids = []
        doc_ids = []
        
        # TODO: Implement proper BEIR dataset loading
        # 待办：实现正确的 BEIR 数据集加载
        
        # Evaluate based on available models / 根据可用模型评估
        results = {
            "dataset": dataset_name,
            "num_queries": len(queries),
            "num_documents": len(documents),
        }
        
        if self.embedding_model:
            retrieval_results = self.evaluate_retrieval(
                queries, documents, qrels, query_ids, doc_ids
            )
            results["retrieval"] = retrieval_results
        
        if self.reranker_model:
            rerank_results = self.evaluate_reranking(
                queries, documents, qrels, query_ids, doc_ids
            )
            results["reranking"] = rerank_results
        
        if self.embedding_model and self.reranker_model:
            e2e_results = self.evaluate_end_to_end_rag(
                queries, documents, qrels, query_ids, doc_ids
            )
            results["end_to_end"] = e2e_results
        
        return results


#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Main RAG Evaluation Script / 主 RAG 评估脚本

This script orchestrates the complete RAG evaluation workflow for comparing
embedding and reranker models of different sizes.

该脚本编排完整的 RAG 评估工作流，用于比较不同大小的 embedding 和 reranker 模型。
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import yaml

# Handle imports with fallback for different execution contexts
# 处理导入，为不同的执行上下文提供回退
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from src.evaluators.rag_evaluator import RAGEvaluator
    from src.utils.vllm_rag_utils import (
        EmbeddingModelWrapper,
        RerankerModelWrapper,
    )
except ImportError:
    from evaluators.rag_evaluator import RAGEvaluator
    from utils.vllm_rag_utils import (
        EmbeddingModelWrapper,
        RerankerModelWrapper,
    )

# Setup logging / 设置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("rag_evaluation.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


class RAGPerformanceEvaluator:
    """
    Main evaluator class for comparing RAG performance across model sizes
    用于比较不同模型大小的 RAG 性能的主评估器类
    """
    
    def __init__(self, config_path: Path):
        """
        Initialize evaluator with configuration / 使用配置初始化评估器
        
        Args:
            config_path: Path to configuration YAML file / 配置 YAML 文件路径
        """
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        
        self.embedding_models_config = self.config["embedding_models"]
        self.reranker_models_config = self.config["reranker_models"]
        self.rag_datasets_config = self.config["rag_datasets"]
        self.mteb_tasks_config = self.config.get("mteb_tasks", [])
        self.server_config = self.config["server"]
        self.rag_eval_config = self.config["rag_evaluation"]
        
        self.results_dir = Path("results") / time.strftime("%Y%m%d_%H%M%S")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        self.results: Dict[str, Dict] = {}
    
    def _create_embedding_model(self, model_config: Dict) -> EmbeddingModelWrapper:
        """
        Create embedding model wrapper / 创建 embedding 模型包装器
        
        Args:
            model_config: Model configuration / 模型配置
            
        Returns:
            Embedding model wrapper / Embedding 模型包装器
        """
        return EmbeddingModelWrapper(
            model_name=model_config["name"],
            runner=self.server_config["runner"],
            tensor_parallel_size=self.server_config["tensor_parallel_size"],
            gpu_memory_utilization=self.server_config["gpu_memory_utilization"],
            trust_remote_code=self.server_config["trust_remote_code"],
        )
    
    def _create_reranker_model(self, model_config: Dict) -> RerankerModelWrapper:
        """
        Create reranker model wrapper / 创建 reranker 模型包装器
        
        Args:
            model_config: Model configuration / 模型配置
            
        Returns:
            Reranker model wrapper / Reranker 模型包装器
        """
        hf_overrides = model_config.get("hf_overrides")
        
        return RerankerModelWrapper(
            model_name=model_config["name"],
            runner=self.server_config["runner"],
            tensor_parallel_size=self.server_config["tensor_parallel_size"],
            gpu_memory_utilization=self.server_config["gpu_memory_utilization"],
            trust_remote_code=self.server_config["trust_remote_code"],
            hf_overrides=hf_overrides,
        )
    
    def _evaluate_embedding_model(
        self, model_config: Dict, dataset_name: str
    ) -> Dict[str, Any]:
        """
        Evaluate a single embedding model / 评估单个 embedding 模型
        
        Args:
            model_config: Embedding model configuration / Embedding 模型配置
            dataset_name: Dataset name / 数据集名称
            
        Returns:
            Evaluation results / 评估结果
        """
        model_name = model_config["name"]
        logger.info(
            f"\n{'='*60}\n"
            f"Evaluating embedding model / 评估 embedding 模型: {model_name}\n"
            f"Dataset / 数据集: {dataset_name}\n"
            f"{'='*60}\n"
        )
        
        try:
            embedding_model = self._create_embedding_model(model_config)
            
            evaluator = RAGEvaluator(
                embedding_model=embedding_model,
                batch_size=self.rag_eval_config["batch_size"],
                top_k_retrieval=self.rag_eval_config["top_k_retrieval"],
                top_k_rerank=self.rag_eval_config["top_k_rerank"],
            )
            
            # Evaluate on dataset / 在数据集上评估
            results = evaluator.evaluate_dataset(
                dataset_name,
                num_queries=100,  # Limit for demo / 演示限制
                num_documents=1000,
            )
            
            results["model_config"] = model_config
            results["model_name"] = model_name
            
            return results
        
        except Exception as e:
            logger.error(
                f"Error evaluating embedding model {model_name} / "
                f"评估 embedding 模型 {model_name} 时出错: {e}",
                exc_info=True,
            )
            return {
                "model_name": model_name,
                "error": str(e),
            }
    
    def _evaluate_reranker_model(
        self, model_config: Dict, dataset_name: str
    ) -> Dict[str, Any]:
        """
        Evaluate a single reranker model / 评估单个 reranker 模型
        
        Args:
            model_config: Reranker model configuration / Reranker 模型配置
            dataset_name: Dataset name / 数据集名称
            
        Returns:
            Evaluation results / 评估结果
        """
        model_name = model_config["name"]
        logger.info(
            f"\n{'='*60}\n"
            f"Evaluating reranker model / 评估 reranker 模型: {model_name}\n"
            f"Dataset / 数据集: {dataset_name}\n"
            f"{'='*60}\n"
        )
        
        try:
            reranker_model = self._create_reranker_model(model_config)
            
            evaluator = RAGEvaluator(
                reranker_model=reranker_model,
                batch_size=self.rag_eval_config["batch_size"],
                top_k_retrieval=self.rag_eval_config["top_k_retrieval"],
                top_k_rerank=self.rag_eval_config["top_k_rerank"],
            )
            
            # Evaluate on dataset / 在数据集上评估
            results = evaluator.evaluate_dataset(
                dataset_name,
                num_queries=100,
                num_documents=1000,
            )
            
            results["model_config"] = model_config
            results["model_name"] = model_name
            
            return results
        
        except Exception as e:
            logger.error(
                f"Error evaluating reranker model {model_name} / "
                f"评估 reranker 模型 {model_name} 时出错: {e}",
                exc_info=True,
            )
            return {
                "model_name": model_name,
                "error": str(e),
            }
    
    def _evaluate_combined_rag(
        self,
        embedding_config: Dict,
        reranker_config: Dict,
        dataset_name: str,
    ) -> Dict[str, Any]:
        """
        Evaluate combined RAG performance (embedding + reranker)
        评估组合 RAG 性能（embedding + reranker）
        
        Args:
            embedding_config: Embedding model configuration / Embedding 模型配置
            reranker_config: Reranker model configuration / Reranker 模型配置
            dataset_name: Dataset name / 数据集名称
            
        Returns:
            Combined evaluation results / 组合评估结果
        """
        logger.info(
            f"\n{'='*60}\n"
            f"Evaluating combined RAG / 评估组合 RAG\n"
            f"Embedding / Embedding: {embedding_config['name']}\n"
            f"Reranker / Reranker: {reranker_config['name']}\n"
            f"Dataset / 数据集: {dataset_name}\n"
            f"{'='*60}\n"
        )
        
        try:
            embedding_model = self._create_embedding_model(embedding_config)
            reranker_model = self._create_reranker_model(reranker_config)
            
            evaluator = RAGEvaluator(
                embedding_model=embedding_model,
                reranker_model=reranker_model,
                batch_size=self.rag_eval_config["batch_size"],
                top_k_retrieval=self.rag_eval_config["top_k_retrieval"],
                top_k_rerank=self.rag_eval_config["top_k_rerank"],
            )
            
            results = evaluator.evaluate_dataset(
                dataset_name,
                num_queries=100,
                num_documents=1000,
            )
            
            results["embedding_model"] = embedding_config["name"]
            results["reranker_model"] = reranker_config["name"]
            
            return results
        
        except Exception as e:
            logger.error(
                f"Error evaluating combined RAG / 评估组合 RAG 时出错: {e}",
                exc_info=True,
            )
            return {
                "embedding_model": embedding_config["name"],
                "reranker_model": reranker_config["name"],
                "error": str(e),
            }
    
    def run_evaluation(self):
        """
        Run complete RAG evaluation for all models / 运行所有模型的完整 RAG 评估
        """
        logger.info("Starting RAG evaluation / 开始 RAG 评估")
        logger.info(f"Results will be saved to / 结果将保存到: {self.results_dir}")
        
        all_results = {
            "config": self.config,
            "embedding_models": {},
            "reranker_models": {},
            "combined_rag": {},
            "summary": {},
        }
        
        # Evaluate embedding models / 评估 embedding 模型
        for dataset_config in self.rag_datasets_config[:1]:  # Limit to first dataset for demo
            dataset_name = dataset_config["name"]
            
            for embedding_config in self.embedding_models_config:
                model_name = embedding_config["name"]
                key = f"{model_name}_{dataset_name}"
                
                results = self._evaluate_embedding_model(
                    embedding_config, dataset_name
                )
                all_results["embedding_models"][key] = results
        
        # Evaluate reranker models / 评估 reranker 模型
        for dataset_config in self.rag_datasets_config[:1]:
            dataset_name = dataset_config["name"]
            
            for reranker_config in self.reranker_models_config:
                model_name = reranker_config["name"]
                key = f"{model_name}_{dataset_name}"
                
                results = self._evaluate_reranker_model(
                    reranker_config, dataset_name
                )
                all_results["reranker_models"][key] = results
        
        # Evaluate combined RAG (embedding + reranker) / 评估组合 RAG（embedding + reranker）
        for dataset_config in self.rag_datasets_config[:1]:
            dataset_name = dataset_config["name"]
            
            # Test all combinations / 测试所有组合
            for embedding_config in self.embedding_models_config:
                for reranker_config in self.reranker_models_config:
                    # Only test same-size combinations / 仅测试相同大小的组合
                    if embedding_config["size"] == reranker_config["size"]:
                        key = (
                            f"{embedding_config['name']}_"
                            f"{reranker_config['name']}_{dataset_name}"
                        )
                        
                        results = self._evaluate_combined_rag(
                            embedding_config, reranker_config, dataset_name
                        )
                        all_results["combined_rag"][key] = results
        
        # Compute summary / 计算摘要
        all_results["summary"] = self._compute_summary(all_results)
        
        # Save results / 保存结果
        results_file = self.results_dir / "rag_evaluation_results.json"
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Evaluation complete / 评估完成")
        logger.info(f"Results saved to / 结果已保存到: {results_file}")
        
        return all_results
    
    def _compute_summary(self, results: Dict) -> Dict[str, Any]:
        """
        Compute summary statistics / 计算摘要统计信息
        
        Args:
            results: Evaluation results / 评估结果
            
        Returns:
            Summary dictionary / 摘要字典
        """
        summary = {
            "embedding_comparison": {},
            "reranker_comparison": {},
            "combined_comparison": {},
        }
        
        # Compare embedding models / 比较 embedding 模型
        embedding_metrics = {}
        for key, result in results["embedding_models"].items():
            if "error" not in result and "retrieval" in result:
                model_name = result["model_name"]
                metrics = result["retrieval"]["metrics"]
                embedding_metrics[model_name] = metrics
        
        summary["embedding_comparison"] = embedding_metrics
        
        # Compare reranker models / 比较 reranker 模型
        reranker_metrics = {}
        for key, result in results["reranker_models"].items():
            if "error" not in result and "reranking" in result:
                model_name = result["model_name"]
                metrics = result["reranking"]["metrics"]
                reranker_metrics[model_name] = metrics
        
        summary["reranker_comparison"] = reranker_metrics
        
        return summary


def main():
    """Main entry point / 主入口点"""
    parser = argparse.ArgumentParser(
        description="Evaluate RAG performance for Qwen3 embedding and reranker models / "
                    "评估 Qwen3 embedding 和 reranker 模型的 RAG 性能"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/model_config.yaml"),
        help="Path to configuration file / 配置文件路径",
    )
    parser.add_argument(
        "--model-type",
        choices=["embedding", "reranker", "combined", "all"],
        default="all",
        help="Type of models to evaluate / 要评估的模型类型",
    )
    
    args = parser.parse_args()
    
    evaluator = RAGPerformanceEvaluator(args.config)
    
    try:
        results = evaluator.run_evaluation()
        logger.info("Evaluation completed successfully / 评估成功完成")
    except Exception as e:
        logger.error(f"Evaluation failed / 评估失败: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()


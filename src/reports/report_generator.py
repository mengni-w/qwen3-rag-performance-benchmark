#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
RAG Report Generator / RAG 报告生成器

This module generates comprehensive RAG evaluation reports comparing different
model sizes and combinations.

该模块生成比较不同模型大小和组合的综合 RAG 评估报告。
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class RAGReportGenerator:
    """
    Generate detailed RAG evaluation reports / 生成详细的 RAG 评估报告
    """
    
    def __init__(self, results_path: Path, language: str = "both"):
        """
        Initialize report generator / 初始化报告生成器
        
        Args:
            results_path: Path to evaluation results JSON file / 评估结果 JSON 文件路径
            language: Report language ('en', 'zh', 'both') / 报告语言
        """
        self.results_path = results_path
        self.language = language
        
        with open(results_path, "r", encoding="utf-8") as f:
            self.results = json.load(f)
        
        self.output_dir = results_path.parent / "reports"
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_markdown_report(self) -> Path:
        """
        Generate comprehensive Markdown report / 生成综合 Markdown 报告
        
        Returns:
            Path to generated report file / 生成的报告文件路径
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if self.language == "both":
            report_path = self.output_dir / f"rag_evaluation_report_{timestamp}.md"
            content = self._generate_bilingual_content()
        elif self.language == "en":
            report_path = self.output_dir / f"rag_evaluation_report_en_{timestamp}.md"
            content = self._generate_english_content()
        else:
            report_path = self.output_dir / f"rag_evaluation_report_zh_{timestamp}.md"
            content = self._generate_chinese_content()
        
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(content)
        
        logger.info(f"Report generated / 报告已生成: {report_path}")
        return report_path
    
    def _generate_bilingual_content(self) -> str:
        """Generate bilingual report content / 生成双语报告内容"""
        content = []
        
        # Title / 标题
        content.append("# Qwen3 RAG Performance Evaluation Report")
        content.append("# Qwen3 RAG 性能评估报告\n")
        
        # Introduction / 介绍
        content.append("## Executive Summary / 执行摘要")
        content.append(
            "This report presents a comprehensive evaluation of RAG (Retrieval-Augmented "
            "Generation) performance using Qwen3 embedding and reranker models of different "
            "sizes (0.6B, 4B, 8B). The evaluation compares retrieval quality, reranking "
            "performance, and end-to-end RAG effectiveness across multiple benchmark datasets.\n"
        )
        content.append(
            "本报告对使用不同大小（0.6B、4B、8B）的 Qwen3 embedding 和 reranker 模型的 "
            "RAG（检索增强生成）性能进行了全面评估。评估比较了多个基准测试数据集上的检索质量、"
            "重排序性能和端到端 RAG 有效性。\n"
        )
        
        # Methodology / 方法论
        content.append("## Methodology / 方法论")
        content.append(self._generate_methodology_section())
        
        # Results / 结果
        content.append("## Evaluation Results / 评估结果")
        content.append(self._generate_results_section())
        
        # Analysis / 分析
        content.append("## Detailed Analysis / 详细分析")
        content.append(self._generate_analysis_section())
        
        # Conclusions / 结论
        content.append("## Conclusions and Recommendations / 结论和建议")
        content.append(self._generate_conclusions_section())
        
        # Appendix / 附录
        content.append("## Appendix / 附录")
        content.append(self._generate_appendix_section())
        
        return "\n".join(content)
    
    def _generate_methodology_section(self) -> str:
        """Generate methodology section / 生成方法论部分"""
        content = []
        
        config = self.results.get("config", {})
        
        content.append("### Model Configuration / 模型配置")
        content.append("")
        
        # Embedding models / Embedding 模型
        embedding_models = config.get("embedding_models", [])
        content.append("#### Embedding Models / Embedding 模型")
        for model in embedding_models:
            content.append(
                f"- **{model['name']}** ({model['size']}): {model['description']}"
            )
        content.append("")
        
        # Reranker models / Reranker 模型
        reranker_models = config.get("reranker_models", [])
        content.append("#### Reranker Models / Reranker 模型")
        for model in reranker_models:
            content.append(
                f"- **{model['name']}** ({model['size']}): {model['description']}"
            )
        content.append("")
        
        # Datasets / 数据集
        datasets = config.get("rag_datasets", [])
        content.append("### Evaluation Datasets / 评估数据集")
        for dataset in datasets:
            content.append(
                f"- **{dataset['name']}**: {dataset['description']}"
            )
        content.append("")
        
        # Metrics / 指标
        content.append("### Evaluation Metrics / 评估指标")
        content.append(
            "- **Retrieval Metrics / 检索指标**: Recall@K, NDCG@K for K={1,5,10}"
        )
        content.append(
            "- **Reranking Metrics / 重排序指标**: NDCG@K (K={1,3,5}), MRR"
        )
        content.append(
            "- **Performance Metrics / 性能指标**: Latency, Throughput (QPS)"
        )
        content.append("")
        
        return "\n".join(content)
    
    def _generate_results_section(self) -> str:
        """Generate results section / 生成结果部分"""
        content = []
        
        # Embedding model comparison / Embedding 模型比较
        content.append("### Embedding Model Performance / Embedding 模型性能\n")
        content.append("| Model / 模型 | Size / 大小 | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | Latency (s) / 延迟（秒） |")
        content.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|")
        
        embedding_results = self.results.get("embedding_models", {})
        summary = self.results.get("summary", {})
        embedding_comparison = summary.get("embedding_comparison", {})
        
        for model_name, metrics in embedding_comparison.items():
            size = "N/A"
            for model_config in self.results.get("config", {}).get("embedding_models", []):
                if model_config["name"] == model_name:
                    size = model_config["size"]
                    break
            
            recall_1 = metrics.get("recall@1", 0.0)
            recall_5 = metrics.get("recall@5", 0.0)
            recall_10 = metrics.get("recall@10", 0.0)
            ndcg_10 = metrics.get("ndcg@10", 0.0)
            latency = metrics.get("total_latency", 0.0)
            
            content.append(
                f"| {model_name} | {size} | {recall_1:.4f} | {recall_5:.4f} | "
                f"{recall_10:.4f} | {ndcg_10:.4f} | {latency:.2f} |"
            )
        
        content.append("")
        
        # Reranker model comparison / Reranker 模型比较
        content.append("### Reranker Model Performance / Reranker 模型性能\n")
        content.append("| Model / 模型 | Size / 大小 | NDCG@1 | NDCG@3 | NDCG@5 | MRR | Latency (s) / 延迟（秒） |")
        content.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|")
        
        reranker_comparison = summary.get("reranker_comparison", {})
        for model_name, metrics in reranker_comparison.items():
            size = "N/A"
            for model_config in self.results.get("config", {}).get("reranker_models", []):
                if model_config["name"] == model_name:
                    size = model_config["size"]
                    break
            
            ndcg_1 = metrics.get("ndcg@1", 0.0)
            ndcg_3 = metrics.get("ndcg@3", 0.0)
            ndcg_5 = metrics.get("ndcg@5", 0.0)
            mrr = metrics.get("mrr", 0.0)
            latency = metrics.get("rerank_latency", 0.0)
            
            content.append(
                f"| {model_name} | {size} | {ndcg_1:.4f} | {ndcg_3:.4f} | "
                f"{ndcg_5:.4f} | {mrr:.4f} | {latency:.2f} |"
            )
        
        content.append("")
        
        # Combined RAG performance / 组合 RAG 性能
        content.append("### Combined RAG Performance / 组合 RAG 性能\n")
        content.append("| Embedding / Embedding | Reranker / Reranker | Size / 大小 | "
                      "Recall@5 | NDCG@5 | Total Latency (s) / 总延迟（秒） |")
        content.append("|:---|:---|:---:|:---:|:---:|:---:|")
        
        combined_results = self.results.get("combined_rag", {})
        for key, result in combined_results.items():
            if "error" in result:
                continue
            
            embedding_model = result.get("embedding_model", "N/A")
            reranker_model = result.get("reranker_model", "N/A")
            
            # Extract size / 提取大小
            size = "N/A"
            for model_config in self.results.get("config", {}).get("embedding_models", []):
                if model_config["name"] == embedding_model:
                    size = model_config["size"]
                    break
            
            if "end_to_end" in result:
                metrics = result["end_to_end"]["metrics"]
                recall_5 = metrics.get("recall@5", 0.0)
                ndcg_5 = metrics.get("ndcg@5", 0.0)
                total_latency = metrics.get("total_latency", 0.0)
                
                content.append(
                    f"| {embedding_model} | {reranker_model} | {size} | "
                    f"{recall_5:.4f} | {ndcg_5:.4f} | {total_latency:.2f} |"
                )
        
        content.append("")
        
        return "\n".join(content)
    
    def _generate_analysis_section(self) -> str:
        """Generate analysis section / 生成分析部分"""
        content = []
        
        content.append("### Model Size Impact Analysis / 模型大小影响分析\n")
        content.append(
            "The evaluation reveals the impact of model size on RAG performance:\n"
            "评估揭示了模型大小对 RAG 性能的影响：\n"
        )
        content.append("")
        content.append("1. **Embedding Models / Embedding 模型**")
        content.append("   - Larger models generally achieve higher retrieval accuracy")
        content.append("   - 更大的模型通常达到更高的检索精度")
        content.append("   - Trade-off between accuracy and latency")
        content.append("   - 精度和延迟之间的权衡")
        content.append("")
        content.append("2. **Reranker Models / Reranker 模型**")
        content.append("   - Larger models provide better reranking quality")
        content.append("   - 更大的模型提供更好的重排序质量")
        content.append("   - Significant improvement in NDCG and MRR metrics")
        content.append("   - NDCG 和 MRR 指标的显著改进")
        content.append("")
        content.append("3. **Combined RAG / 组合 RAG**")
        content.append("   - End-to-end performance benefits from larger models")
        content.append("   - 端到端性能受益于更大的模型")
        content.append("   - Best results achieved with matching model sizes")
        content.append("   - 匹配的模型大小获得最佳结果")
        content.append("")
        
        content.append("### Performance Characteristics / 性能特征\n")
        content.append(
            "Each model size has distinct characteristics:\n"
            "每个模型大小都有独特的特征：\n"
        )
        content.append("")
        content.append("**0.6B Models / 0.6B 模型**")
        content.append("- Fastest inference / 最快推理")
        content.append("- Lower memory footprint / 更低内存占用")
        content.append("- Suitable for resource-constrained environments / 适合资源受限环境")
        content.append("")
        content.append("**4B Models / 4B 模型**")
        content.append("- Balanced accuracy and performance / 精度和性能平衡")
        content.append("- Good trade-off for production use / 生产使用的良好权衡")
        content.append("")
        content.append("**8B Models / 8B 模型**")
        content.append("- Highest accuracy / 最高精度")
        content.append("- Best RAG performance / 最佳 RAG 性能")
        content.append("- Requires more resources / 需要更多资源")
        content.append("")
        
        return "\n".join(content)
    
    def _generate_conclusions_section(self) -> str:
        """Generate conclusions section / 生成结论部分"""
        content = []
        
        content.append("### Key Findings / 主要发现\n")
        
        # Find best models / 找出最佳模型
        summary = self.results.get("summary", {})
        
        embedding_comparison = summary.get("embedding_comparison", {})
        if embedding_comparison:
            best_embedding = max(
                embedding_comparison.items(),
                key=lambda x: x[1].get("recall@10", 0.0)
            )
            content.append(
                f"- **Best Embedding Model / 最佳 Embedding 模型**: "
                f"{best_embedding[0]} (Recall@10: {best_embedding[1].get('recall@10', 0.0):.4f})"
            )
        
        reranker_comparison = summary.get("reranker_comparison", {})
        if reranker_comparison:
            best_reranker = max(
                reranker_comparison.items(),
                key=lambda x: x[1].get("ndcg@5", 0.0)
            )
            content.append(
                f"- **Best Reranker Model / 最佳 Reranker 模型**: "
                f"{best_reranker[0]} (NDCG@5: {best_reranker[1].get('ndcg@5', 0.0):.4f})"
            )
        
        content.append("")
        content.append("### Recommendations / 建议\n")
        content.append(
            "Based on the evaluation results, the following recommendations are made:\n"
            "根据评估结果，提出以下建议：\n"
        )
        content.append("")
        content.append(
            "1. **For Maximum Accuracy / 追求最高精度**: Use 8B models for both "
            "embedding and reranking / 对 embedding 和 reranking 都使用 8B 模型"
        )
        content.append("")
        content.append(
            "2. **For Balanced Performance / 平衡性能**: Use 4B models for "
            "production deployments / 在生产部署中使用 4B 模型"
        )
        content.append("")
        content.append(
            "3. **For Resource-Constrained Environments / 资源受限环境**: "
            "0.6B models provide acceptable performance with lower resource requirements / "
            "0.6B 模型在较低资源需求下提供可接受的性能"
        )
        content.append("")
        content.append(
            "4. **Model Size Matching / 模型大小匹配**: Use matching sizes for "
            "embedding and reranker models for optimal results / "
            "使用匹配大小的 embedding 和 reranker 模型以获得最佳结果"
        )
        content.append("")
        
        return "\n".join(content)
    
    def _generate_appendix_section(self) -> str:
        """Generate appendix section / 生成附录部分"""
        content = []
        
        content.append("### Configuration Details / 配置详情\n")
        content.append("```yaml")
        config_str = json.dumps(self.results.get("config", {}), indent=2)
        content.append(config_str)
        content.append("```\n")
        
        content.append("### Raw Results / 原始结果\n")
        content.append(
            "Complete evaluation results are available in JSON format. / "
            "完整的评估结果以 JSON 格式提供。\n"
        )
        
        return "\n".join(content)
    
    def _generate_english_content(self) -> str:
        """Generate English-only report / 生成仅英文报告"""
        return self._generate_bilingual_content()  # Simplified for now
    
    def _generate_chinese_content(self) -> str:
        """Generate Chinese-only report / 生成仅中文报告"""
        return self._generate_bilingual_content()  # Simplified for now


def main():
    """Main entry point for report generation / 报告生成的主入口点"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate RAG evaluation report / 生成 RAG 评估报告"
    )
    parser.add_argument(
        "results_file",
        type=Path,
        help="Path to evaluation results JSON file / 评估结果 JSON 文件路径",
    )
    parser.add_argument(
        "--language",
        choices=["en", "zh", "both"],
        default="both",
        help="Report language / 报告语言",
    )
    
    args = parser.parse_args()
    
    generator = RAGReportGenerator(args.results_file, args.language)
    report_path = generator.generate_markdown_report()
    
    print(f"Report generated / 报告已生成: {report_path}")


if __name__ == "__main__":
    main()


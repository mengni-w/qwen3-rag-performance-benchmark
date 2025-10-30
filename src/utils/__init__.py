"""
Utility modules / 工具模块
"""

try:
    from src.utils.vllm_rag_utils import (
        EmbeddingModelWrapper,
        RerankerModelWrapper,
        LatencyCollector,
        compute_retrieval_metrics,
        compute_rerank_metrics,
        load_beir_dataset,
    )
except ImportError:
    from .vllm_rag_utils import (
        EmbeddingModelWrapper,
        RerankerModelWrapper,
        LatencyCollector,
        compute_retrieval_metrics,
        compute_rerank_metrics,
        load_beir_dataset,
    )

__all__ = [
    "EmbeddingModelWrapper",
    "RerankerModelWrapper",
    "LatencyCollector",
    "compute_retrieval_metrics",
    "compute_rerank_metrics",
    "load_beir_dataset",
]


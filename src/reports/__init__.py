"""
Report generation modules / 报告生成模块
"""

try:
    from src.reports.report_generator import RAGReportGenerator
except ImportError:
    from .report_generator import RAGReportGenerator

__all__ = ["RAGReportGenerator"]


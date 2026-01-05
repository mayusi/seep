"""
Face analysis module.

Provides embedding extraction, face parsing, and quality assessment.
"""
from .embedding import EmbeddingExtractor
from .parser import FaceParser
from .quality import FaceQualityAnalyzer

__all__ = ['EmbeddingExtractor', 'FaceParser', 'FaceQualityAnalyzer']

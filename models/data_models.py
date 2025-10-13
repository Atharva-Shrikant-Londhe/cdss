"""
Data models for the Medical CDSS system
"""

from dataclasses import dataclass
from typing import List, Optional

@dataclass
class Chunk:
    """Represents a text chunk with metadata"""
    text: str
    entities: List[str]
    chunk_id: int
    source_page: int
    chunk_type: str  # 'text' or 'table'
    source: Optional[str] = None  # PDF/book name

@dataclass
class RetrievalResult:
    """Represents a retrieval result"""
    chunk: Chunk
    score: float

@dataclass
class ClinicalRecommendation:
    """Structured clinical recommendation"""
    diagnosis: Optional[str] = None
    medication: Optional[str] = None
    lab_test: Optional[str] = None
    confidence: Optional[str] = None
    reasoning: Optional[str] = None
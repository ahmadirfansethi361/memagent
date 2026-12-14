"""memagent: long-term memory for LLM agents."""

from .extract import LLMExtractor, RuleExtractor
from .memory import Memory, Weights, answer_from
from .models import AddResult, Fact, Hit, MemoryItem

__all__ = [
    "Memory",
    "Weights",
    "Fact",
    "Hit",
    "MemoryItem",
    "AddResult",
    "RuleExtractor",
    "LLMExtractor",
    "answer_from",
]
__version__ = "0.1.0"

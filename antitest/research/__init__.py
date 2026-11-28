"""Research layer for Qwen-guided counterexample generation and prompt evaluation."""

from .client import MODEL, QwenAPI
from .engine import ResearchEngine
from .store import ResearchStore

__all__ = ["MODEL", "QwenAPI", "ResearchEngine", "ResearchStore"]

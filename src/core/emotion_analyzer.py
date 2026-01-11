"""Minimal EmotionAnalyzer stub to satisfy imports and basic runtime use"""
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class EmotionAnalyzer:
    """Simple stub that detects basic sentiment/emotion structure"""
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        logger.info("EmotionAnalyzer (stub) initialized")

    def analyze(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            return {"emotion_score": 0.0, "emotional_arcs": [], "sentiment_progression": []}

        # Lightweight heuristic: count positive/negative words
        pos = sum(1 for w in text.lower().split() if w in {"happy","joy","love","good","excellent","great"})
        neg = sum(1 for w in text.lower().split() if w in {"sad","hate","bad","angry","terrible","awful"})
        total = max(1, pos + neg)
        score = (pos - neg) / total

        return {
            "emotion_score": round(0.5 + 0.5 * score, 3),
            "emotional_arcs": [],
            "sentiment_progression": []
        }

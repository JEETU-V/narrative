"""Minimal EntityTracker stub to satisfy imports"""
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class EntityTracker:
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        logger.info("EntityTracker (stub) initialized")

    def track(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            return {"entities": []}

        # Very small heuristic: return words tagged as entities by capitalization
        words = [w.strip('.,;:\"\'') for w in text.split()]
        entities = [w for w in words if w and w[0].isupper() and len(w) > 1][:50]
        return {"entities": entities}

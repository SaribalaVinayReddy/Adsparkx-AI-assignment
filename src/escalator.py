from typing import List, Dict
from . import config


def check_escalation(user_query: str, retrieved: List[Dict]) -> (bool, str):
    # escalate when no context
    if not retrieved:
        return True, "No retrieved documents"

    best_score = max([r.get('score', 0.0) for r in retrieved]) if retrieved else 0.0
    if best_score < config.ESCALATION_CONFIDENCE_THRESHOLD:
        return True, f"Low retrieval confidence: {best_score}"

    # sensitive keywords
    q = user_query.lower()
    for kw in config.SENSITIVE_KEYWORDS:
        if kw in q:
            return True, f"Sensitive topic detected: {kw}"

    return False, ""

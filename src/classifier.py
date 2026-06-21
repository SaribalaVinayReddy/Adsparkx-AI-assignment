import re
from typing import Dict, Tuple

# Simple rule-based persona classifier. Returns (persona, confidence, reasoning)
PERSONAS = ["Technical Expert", "Frustrated User", "Business Executive"]

TECH_KEYWORDS = ["error", "stack trace", "api", "endpoint", "config", "log", "401", "500", "debug", "authentication"]
FRUSTRATED_KEYWORDS = ["not working", "nothing works", "please fix", "angry", "frustrat", "!", "again", "tried everything", "can't"]
EXEC_KEYWORDS = ["impact", "business", "uptime", "SLA", "timeline", "when will", "cost", "ROI", "announce"]


def classify_persona(message: str) -> Dict:
    msg = message.lower()
    scores = {p: 0 for p in PERSONAS}

    # simple keyword matching
    for kw in TECH_KEYWORDS:
        if kw in msg:
            scores["Technical Expert"] += 1
    for kw in FRUSTRATED_KEYWORDS:
        if kw in msg:
            scores["Frustrated User"] += 1
    for kw in EXEC_KEYWORDS:
        if kw in msg:
            scores["Business Executive"] += 1

    # punctuation and tone heuristics
    exclamations = message.count("!")
    if exclamations > 0:
        scores["Frustrated User"] += exclamations

    # length heuristic for executives (short, outcome-focused)
    if len(message.split()) <= 12 and any(w in msg for w in ["impact", "timeline", "when"]):
        scores["Business Executive"] += 1

    # choose best
    persona = max(scores, key=lambda k: scores[k])
    total = sum(scores.values())
    confidence = (scores[persona] / total) if total > 0 else 0.0

    # fallback if no signals
    if total == 0:
        persona = "Frustrated User"
        confidence = 0.5

    reasoning = f"keyword_scores={scores}"
    return {"persona": persona, "confidence": round(confidence, 2), "reasoning": reasoning}


# quick manual test
if __name__ == "__main__":
    examples = [
        "Our API returns 401 Unauthorized when using the bearer token",
        "I've tried everything and nothing works! Fix this now",
        "How does this outage impact our operations and ETA for fix?"
    ]
    for e in examples:
        print(e)
        print(classify_persona(e))
        print()

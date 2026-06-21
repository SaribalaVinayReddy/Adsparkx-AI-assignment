from typing import List, Dict
from .classifier import classify_persona
from .escalator import check_escalation


def generate_response(user_query: str, retrieved: List[Dict]) -> Dict:
    # classify persona first
    cls = classify_persona(user_query)
    persona = cls['persona']

    # check escalation
    escalated, reason = check_escalation(user_query, retrieved)
    if escalated:
        handoff = {
            "persona": persona,
            "issue": user_query,
            "retrieved_documents": [r['source'] for r in retrieved],
            "attempted_steps": [],
            "recommendation": reason
        }
        return {"escalated": True, "response": "Escalating to human agent.", "handoff_summary": handoff, "persona": cls}

    # build response purely from retrieved documents
    if not retrieved:
        return {"escalated": True, "response": "No relevant documentation found — escalating.", "handoff_summary": {"persona": persona, "issue": user_query}, "persona": cls}

    texts = [f"Source [{r['source']}]: {r['text']}" for r in retrieved]

    if persona == "Technical Expert":
        body = "\n\n".join(texts)
        response = f"Technical Response (sourced):\n\n{body}"
    elif persona == "Frustrated User":
        # empathetic + action bullets pulled from docs
        bullets = "\n".join([f"- {r['text'][:200].strip()}... (see {r['source']})" for r in retrieved])
        response = f"I understand how frustrating this is — let's fix it.\n\nSteps:\n{bullets}"
    else:  # Business Executive
        summary = " | ".join([f"{r['source']}: {r['text'][:120].strip()}..." for r in retrieved])
        response = f"Summary (impact & ETA): {summary}\nEstimated action: Route to ops team for resolution."

    return {"escalated": False, "response": response, "handoff_summary": None, "persona": cls}


if __name__ == "__main__":
    # quick manual test
    from .rag_pipeline import LocalRAGPipeline
    rp = LocalRAGPipeline()
    res = rp.retrieve("password reset not working")
    print(generate_response("I can't reset my password!", res))

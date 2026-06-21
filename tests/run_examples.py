import sys
from pathlib import Path
# ensure project root is on sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.rag_pipeline import LocalRAGPipeline
from src.generator import generate_response

EXAMPLES = [
    ("Where is the guide to clear cookies? It's been an hour and nothing is loading on your interface!", "Frustrated User"),
    ("What are the header parameter requirements for your bearer token auth implementation?", "Technical Expert"),
    ("Our operational uptime is decreasing. We need a timeline of when billing disputes are resolved.", "Business Executive"),
    ("I'm experiencing an issue with your database integration that's causing internal errors.", "Technical Expert"),
    ("My billing statement has unexpected duplicate charges. I demand an immediate refund!", "Frustrated User"),
]

if __name__ == '__main__':
    rp = LocalRAGPipeline()
    for q, expected in EXAMPLES:
        retrieved = rp.retrieve(q)
        out = generate_response(q, retrieved)
        print("---")
        print("Query:", q)
        print("Expected Persona:", expected)
        print("Detected Persona:", out['persona']['persona'], "(confidence", out['persona']['confidence'], ")")
        print("Retrieved sources:")
        for r in retrieved:
            print(f" - {r['source']} (score={r['score']})")
        print("Response:")
        print(out['response'])
        if out.get('escalated'):
            print("ESCALATED HANDOFF:")
            print(out.get('handoff_summary'))
        print("\n")

Persona-Adaptive Customer Support Agent — Prototype

This repository contains a lightweight, local prototype CLI implementation of the Persona-Adaptive Customer Support Agent assignment. It uses local embeddings (sentence-transformers) + ChromaDB for retrieval and a rule-based persona classifier. Responses are constructed from retrieved KB chunks only (no external LLM calls).

Quick start (Windows, PowerShell):

1. Create and activate a Python 3.11+ virtualenv

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Ingest documents into the vector DB

```powershell
python app.py ingest
```

3. Chat with the agent

```powershell
python app.py chat
```

What's included
- `src/` core modules: classifier, rag_pipeline, generator, escalator
- `data/` sample KB files (includes a PDF)
- CLI: `app.py` with `ingest` and `chat` commands

Notes
- This is a prototype focused on local reproducibility. For production, replace the response generator with an LLM and secure any API keys.

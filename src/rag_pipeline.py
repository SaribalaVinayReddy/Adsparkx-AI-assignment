import os
from typing import List, Dict
from pathlib import Path
from pypdf import PdfReader
import json
import numpy as np

from . import config

try:
    # prefer lightweight TF-IDF to avoid heavy torch installs in this environment
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    LIGHT_AVAILABLE = True
except Exception:
    LIGHT_AVAILABLE = False


class LocalRAGPipeline:
    """Lightweight RAG pipeline using TF-IDF vectors when sentence-transformers
    is not available. This avoids heavy dependencies and allows quick ingestion
    in constrained environments.
    """

    def __init__(self, db_dir: str = config.CHROMA_DB_DIR):
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)

        self.docs = []  # list of document texts
        self.meta = []  # corresponding metadata
        self.vectorizer = None
        self.tfidf_matrix = None

    def _read_file_text(self, path: Path) -> str:
        if path.suffix.lower() == ".pdf":
            try:
                reader = PdfReader(str(path))
                text = ""
                for pnum, page in enumerate(reader.pages, start=1):
                    page_text = page.extract_text() or ""
                    text += f"\n\n[Page {pnum}]\n" + page_text
                return text
            except Exception:
                # PDF parsing failed (corrupt or minimal PDF). Fallback to empty string
                return f"[UNREADABLE PDF: {path.name}]"
        else:
            return path.read_text(encoding="utf-8")

    def _chunk_text(self, text: str) -> List[str]:
        chunks = []
        size = config.CHUNK_SIZE
        overlap = config.CHUNK_OVERLAP
        start = 0
        while start < len(text):
            end = start + size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = max(end - overlap, end)
        return chunks

    def ingest_folder(self, folder: str = "./data") -> Dict:
        folder = Path(folder)
        results = {}
        all_texts = []
        all_meta = []

        for f in folder.glob("**/*"):
            if f.is_file() and f.suffix.lower() in [".md", ".txt", ".pdf"]:
                text = self._read_file_text(f)
                chunks = self._chunk_text(text)
                for i, c in enumerate(chunks):
                    all_texts.append(c)
                    all_meta.append({"source": f.name, "chunk_index": i})
                results[f.name] = len(chunks)

        # build TF-IDF index
        if LIGHT_AVAILABLE and all_texts:
            self.vectorizer = TfidfVectorizer()
            self.tfidf_matrix = self.vectorizer.fit_transform(all_texts)
            self.docs = all_texts
            self.meta = all_meta

            # persist minimal index and original chunks
            np.savez_compressed(self.db_dir / "light_index.npz", data=self.tfidf_matrix.toarray())
            with open(self.db_dir / "meta.json", "w", encoding="utf-8") as f:
                json.dump(self.meta, f, ensure_ascii=False, indent=2)
            with open(self.db_dir / "docs.json", "w", encoding="utf-8") as f:
                json.dump(self.docs, f, ensure_ascii=False, indent=2)
        else:
            # no vector backend available; store raw docs only
            self.docs = all_texts
            self.meta = all_meta

        return results

    def _ensure_index_loaded(self):
        # prefer reconstructing vectorizer from saved docs for reliable retrieval
        docs_file = self.db_dir / "docs.json"
        meta_file = self.db_dir / "meta.json"
        if docs_file.exists() and meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                self.meta = json.load(f)
            with open(docs_file, "r", encoding="utf-8") as f:
                self.docs = json.load(f)
            if LIGHT_AVAILABLE and self.docs:
                try:
                    self.vectorizer = TfidfVectorizer()
                    self.tfidf_matrix = self.vectorizer.fit_transform(self.docs)
                except Exception:
                    # fallback: try loading saved numeric matrix
                    if (self.db_dir / "light_index.npz").exists():
                        arr = np.load(self.db_dir / "light_index.npz")['data']
                        self.tfidf_matrix = arr

    def retrieve(self, query: str, top_k: int = config.TOP_K) -> List[Dict]:
        # ensure index available
        self._ensure_index_loaded()
        retrieved = []

        if LIGHT_AVAILABLE and self.vectorizer and self.tfidf_matrix is not None:
            q_vec = self.vectorizer.transform([query]).toarray()
            sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]
            idxs = sims.argsort()[::-1][:top_k]
            for i in idxs:
                retrieved.append({"text": self.docs[i], "source": self.meta[i].get('source', 'unknown'), "score": float(sims[i])})
        else:
            # fallback: simple substring match scoring
            q = query.lower()
            scored = []
            for i, d in enumerate(self.docs):
                score = 1.0 if q in d.lower() else 0.0
                scored.append((score, i))
            scored.sort(reverse=True)
            for score, i in scored[:top_k]:
                retrieved.append({"text": self.docs[i], "source": self.meta[i].get('source', 'unknown'), "score": float(score)})

        return retrieved


if __name__ == "__main__":
    rp = LocalRAGPipeline()
    print("Ingesting sample data...")
    print(rp.ingest_folder("../data"))
    print("Done")

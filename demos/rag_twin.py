
"""
RAG-augmented Psych Twin (minimal scaffold)
-------------------------------------------
Usage:
  1) Put PDFs or .txt files into ./corpus  (we added a starter file for you)
  2) Run:  python rag_twin.py
  3) When prompted, type a scenario/question (e.g., "best practices for CBT for depression?").

It will:
  - Load and chunk the corpus
  - Build embeddings (OpenAI if available, else TF-IDF)
  - Retrieve top-k relevant chunks
  - Synthesize an answer grounded in evidence (with simple bracket-style citations)

This prototype is research/education only. Do not ingest personal or health data
without consent + IRB/ethics approval.
"""

import os, glob, re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple

# --- Backends: OpenAI if available, else TF-IDF ---
USE_OPENAI = False
try:
    from openai import OpenAI
    USE_OPENAI = True if os.getenv("OPENAI_API_KEY") else False
except Exception:
    USE_OPENAI = False

def load_corpus(corpus_dir: str = "corpus") -> List[Dict[str, str]]:
    os.makedirs(corpus_dir, exist_ok=True)
    docs = []
    # Load .txt files
    for path in glob.glob(os.path.join(corpus_dir, "*.txt")):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                docs.append({"id": os.path.basename(path), "text": f.read(), "source": path})
        except Exception:
            pass
    # Load PDFs (best-effort, using PyPDF2 if present)
    for path in glob.glob(os.path.join(corpus_dir, "*.pdf")):
        try:
            import PyPDF2
            reader = PyPDF2.PdfReader(path)
            txt = ""
            for page in reader.pages:
                txt += page.extract_text() or ""
            if txt.strip():
                docs.append({"id": os.path.basename(path), "text": txt, "source": path})
        except Exception:
            # silently skip if no pdf support
            pass
    return docs

def chunk(text: str, size: int = 1200, overlap: int = 180) -> List[str]:
    # compact whitespace
    text = re.sub(r"\s+", " ", text).strip()
    chunks, i = [], 0
    step = max(1, size - overlap)
    while i < len(text):
        chunks.append(text[i:i+size])
        i += step
    return chunks

class Embedder:
    def __init__(self):
        self.mode = "openai" if USE_OPENAI else "tfidf"
        if self.mode == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(max_features=6000, ngram_range=(1,2))
            self.matrix = None
        else:
            self.client = OpenAI()
            self.embeddings = []
            self.texts = []

    def fit(self, texts: List[str]):
        if self.mode == "tfidf":
            self.matrix = self.vectorizer.fit_transform(texts)
        else:
            self.texts = texts
            self.embeddings = self._embed_batch(texts)

    def _embed_batch(self, texts: List[str]):
        em = self.client.embeddings.create(model="text-embedding-3-large", input=texts)
        return [d.embedding for d in em.data]

    def query(self, q: str, top_k: int = 5) -> List[Tuple[int, float]]:
        if self.mode == "tfidf":
            import numpy as np
            q_vec = self.vectorizer.transform([q])
            sims = (self.matrix @ q_vec.T).toarray().ravel()
            idx = np.argsort(-sims)[:top_k]
            return [(int(i), float(sims[i])) for i in idx]
        else:
            import numpy as np
            q_em = self._embed_batch([q])[0]
            mat = np.array(self.embeddings)
            sims = mat @ np.array(q_em)
            idx = np.argsort(-sims)[:top_k]
            return [(int(i), float(sims[i])) for i in idx]

@dataclass
class Persona:
    name: str
    age: int
    gender: str
    culture: str
    big_five: Dict[str, float]  # O C E A N
    upbringing: List[str]
    current_context: str = ""
    memory: List[Dict[str, Any]] = field(default_factory=list)

    def describe(self) -> str:
        t = ", ".join(f"{k}={v:.2f}" for k, v in self.big_five.items())
        u = "; ".join(self.upbringing) if self.upbringing else "none"
        return f"{self.name}, {self.age}, {self.gender}, culture={self.culture}\nTraits: {t}\nUpbringing: {u}\nContext: {self.current_context or '—'}"

def synthesize_answer(persona: Persona, question: str, evidence: List[Tuple[str, str]]) -> str:
    """
    If OpenAI available, prompt the model to ground answer in EVIDENCE (with [#] citations).
    Else return a template-based grounded answer.
    """
    ev_text = "\n\n".join([f"[{i+1}] {src}: {txt[:600]}..." for i,(src,txt) in enumerate(evidence)])
    persona_primer = persona.describe()

    if USE_OPENAI:
        client = OpenAI()
        system = (
            "You are a careful scientific assistant. Use the provided EVIDENCE snippets strictly. "
            "Cite evidence with [1], [2], etc. Do not speculate; mark uncertainties. "
            "If genetics are involved, remind that effects are probabilistic and environment-dependent."
        )
        user = (
            f"PERSONA:\n{persona_primer}\n\nQUESTION:\n{question}\n\n"
            f"EVIDENCE SNIPPETS:\n{ev_text}\n\n"
            "Return two sections:\n"
            "Answer: (grounded in EVIDENCE with inline [#] citations)\n"
            "Trait/Nurture grounding: (1-3 bullets linking to OCEAN/upbringing)"
        )
        chat = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"system","content":system},{"role":"user","content":user}],
            temperature=0.4,
        )
        return chat.choices[0].message.content.strip()

    # Fallback template
    out = ["Answer:"]
    if evidence:
        refs = " ".join([f"[{i+1}]" for i,_ in enumerate(evidence)])
        out.append(f"Grounding from retrieved evidence {refs}. Recommended next steps: assess symptoms with validated scales (e.g., PHQ‑9/GAD‑7), consider CBT/behavioral activation, and consult clinical guidance.")
    else:
        out.append("Limited evidence retrieved; advise general best practices and further reading.")
    out.append("\nTrait/Nurture grounding:")
    out.append("- Conscientiousness supports planning; Neuroticism suggests focusing on reassurance skills.")
    out.append("- Upbringing cues (e.g., educator parent) favor structured coping and help‑seeking.")
    return "\n".join(out)

def main():
    # 1) Load corpus
    docs = load_corpus("corpus")
    if not docs:
        print("No files found in ./corpus . Add PDFs or .txt files and re-run.")
        return

    # 2) Chunk
    chunks, meta = [], []
    for d in docs:
        for ch in chunk(d["text"], size=1200, overlap=180):
            chunks.append(ch)
            meta.append(d["id"])

    # 3) Fit embedder
    emb = Embedder()
    emb.fit(chunks)

    # 4) Persona
    p = Persona(
        name="Aye",
        age=27,
        gender="female",
        culture="Burmese living in Paris",
        big_five={"O":0.72,"C":0.61,"E":0.38,"A":0.66,"N":0.58},
        upbringing=[
            "Tight‑knit family with strong community ties",
            "Moved abroad at 18 and adapted to cultural change",
            "Teacher parent emphasized planning and education",
        ],
        current_context="Job search, French study, music practice"
    )
    print("Loaded persona:\n", p.describe(), "\n")

    # 5) Ask
    try:
        question = input("Enter a scenario/question (e.g., 'Best-evidence coping for job loss with anxiety?')\n> ").strip()
    except EOFError:
        question = ""
    if not question:
        question = "Best‑evidence coping for job loss when depressive symptoms are present?"

    # 6) Retrieve
    results = emb.query(question, top_k=5)
    evidence = [(meta[i], chunks[i]) for i,_ in results]

    # 7) Synthesize
    out = synthesize_answer(p, question, evidence)
    print("\n=== RAG‑Grounded Output ===\n")
    print(out)

if __name__ == "__main__":
    main()

import re 
import streamlit as st
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple
from datetime import datetime
import random
import os

# === Optional OpenAI (for chat + embeddings) ===
USE_OPENAI = False
try:
    from openai import OpenAI
    USE_OPENAI = True if os.getenv("OPENAI_API_KEY") else False
except Exception:
    USE_OPENAI = False

# === Optional sklearn for TF-IDF fallback ===
SKLEARN_OK = True
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np
except Exception:
    SKLEARN_OK = False

# ========== Persona ==========
@dataclass
class Persona:
    name: str
    age: int
    gender: str
    culture: str
    big_five: Dict[str, float]  # O,C,E,A,N in 0..1
    upbringing: List[str]       # bullet points about nurture
    current_context: str = ""
    memory: List[Dict[str, Any]] = field(default_factory=list)

    def describe(self) -> str:
        traits = ", ".join(f"{k}={v:.2f}" for k, v in self.big_five.items())
        upbringing = "; ".join(self.upbringing) if self.upbringing else "none specified"
        return f"{self.name}, {self.age}, {self.gender}, culture={self.culture}\nTraits: {traits}\nUpbringing: {upbringing}\nContext: {self.current_context or '—'}"

    def _tone(self) -> str:
        O,C,E,A,N = (self.big_five.get(k,0.5) for k in "OCEAN")
        tone_parts = []
        if N > 0.7: tone_parts.append("anxious")
        elif N < 0.3: tone_parts.append("calm")
        if E > 0.7: tone_parts.append("outgoing")
        elif E < 0.3: tone_parts.append("reserved")
        if A > 0.7: tone_parts.append("empathetic")
        elif A < 0.3: tone_parts.append("assertive")
        if C > 0.7: tone_parts.append("structured")
        elif C < 0.3: tone_parts.append("spontaneous")
        if O > 0.7: tone_parts.append("reflective")
        elif O < 0.3: tone_parts.append("pragmatic")
        return ", ".join(tone_parts) or "neutral"

    def _coping_style(self) -> str:
        O,C,E,A,N = (self.big_five.get(k,0.5) for k in "OCEAN")
        styles = []
        styles.append("plans next steps in a checklist" if C>=0.6 else "acts on impulse to get unstuck")
        styles.append("journals and reframes the situation" if O>=0.6 else "focuses on concrete, immediate fixes")
        styles.append("seeks social support" if E>=0.6 else "processes feelings privately")
        styles.append("considers others' perspectives" if A>=0.6 else "sets firm personal boundaries")
        styles.append("needs reassurance to manage worry" if N>=0.6 else "relies on steady self-talk")
        return ", ".join(styles)

    def _explain_from_upbringing(self) -> str:
        if not self.upbringing:
            return "No salient upbringing factors provided."
        picks = random.sample(self.upbringing, k=min(2, len(self.upbringing)))
        return "Upbringing influences: " + " | ".join(picks)

# ========== RAG Engine ==========
class RAGEngine:
    def __init__(self, use_openai: bool = USE_OPENAI):
        self.use_openai = use_openai and USE_OPENAI
        self.docs = []   # list of (source_id, text)
        self.chunks = []
        self.meta = []   # chunk -> source_id
        self.tfidf = None
        self.vectorizer = None
        if self.use_openai:
            self.client = OpenAI()
            self.embeddings = None
        else:
            self.client = None

    @staticmethod
    def _chunk(text: str, size: int = 1000, overlap: int = 150) -> List[str]:
        text = re.sub(r"\s+", " ", text).strip()
        chunks = []
        i = 0
        step = max(1, size - overlap)
        while i < len(text):
            chunks.append(text[i:i+size])
            i += step
        return chunks

    def add_document(self, text: str, source: str):
        self.docs.append((source, text))

    def build(self):
        # build chunk index
        self.chunks = []
        self.meta = []
        for (src, txt) in self.docs:
            for ch in self._chunk(txt):
                self.chunks.append(ch)
                self.meta.append(src)

        if not self.chunks:
            return

        if self.use_openai:
            # OpenAI embeddings
            em = self.client.embeddings.create(model="text-embedding-3-large", input=self.chunks)
            self.embeddings = np.array([d.embedding for d in em.data])
        else:
            if not SKLEARN_OK:
                return
            self.vectorizer = TfidfVectorizer(max_features=6000, ngram_range=(1,2))
            self.tfidf = self.vectorizer.fit_transform(self.chunks)

    def retrieve(self, query: str, k: int = 5) -> List[Tuple[str, str, float]]:
        if not self.chunks:
            return []
        if self.use_openai:
            qem = self.client.embeddings.create(model="text-embedding-3-large", input=[query]).data[0].embedding
            sims = self.embeddings @ np.array(qem)
            idx = np.argsort(-sims)[:k]
            return [(self.meta[i], self.chunks[i], float(sims[i])) for i in idx]
        else:
            if not SKLEARN_OK:
                return []
            qv = self.vectorizer.transform([query])
            sims = (self.tfidf @ qv.T).toarray().ravel()
            idx = np.argsort(-sims)[:k]
            return [(self.meta[i], self.chunks[i], float(sims[i])) for i in idx]

# ========== Generation helpers ==========
def generate_response_with_citations(persona: Persona, prompt: str, retrieved: List[Tuple[str,str,float]], use_api: bool) -> Dict[str, Any]:
    """Compose a response grounded in retrieved evidence with [#] citations."""
    evidence_text = "\n\n".join([f"[{i+1}] {src}: {txt[:400]}..." for i,(src,txt,_) in enumerate(retrieved)])
    preface = (
        f"Persona: {persona.name}, {persona.age}, {persona.gender}, culture={persona.culture}\n"
        f"Traits (0..1): {persona.big_five}\n"
        f"Upbringing: {persona.upbringing}\n"
        f"Context: {persona.current_context}\n"
    )
    if use_api and USE_OPENAI:
        client = OpenAI()
        system = (
            "You are a careful, empathetic scientific assistant. Use the provided EVIDENCE snippets strictly. "
            "Cite evidence with [1], [2], etc. Do not speculate; note uncertainties. "
            "Treat genetics as probabilistic and environment-dependent."
        )
        user = (
            f"{preface}\nQUESTION:\n{prompt}\n\nEVIDENCE:\n{evidence_text}\n\n"
            "Return two sections:\n"
            "Answer: (grounded in EVIDENCE with inline [#] citations)\n"
            "Trait/Nurture grounding: (1–3 bullets linking OCEAN/upbringing)"
        )
        chat = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"system","content":system},{"role":"user","content":user}],
            temperature=0.4,
        )
        content = chat.choices[0].message.content.strip()
        memory_item = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "prompt": prompt,
            "response": content,
            "citations": [(i+1, r[0]) for i,r in enumerate(retrieved)]
        }
        persona.memory.append(memory_item)
        return memory_item

    # Mock composition
    if retrieved:
        refs = " ".join([f"[{i+1}]" for i,_ in enumerate(retrieved)])
        ans = (f"As a {persona._tone()} person, here is a cautious plan grounded in evidence {refs}: "
               f"start with screening (PHQ‑9/GAD‑7), consider CBT/BA, and create a 2‑week structure.\n")
        why = f"{persona._explain_from_upbringing()} | Coping style: {persona._coping_style()}"
        content = f"Answer:\n{ans}\nTrait/Nurture grounding:\n- {why}"
    else:
        content = "Answer:\nEvidence was not found in the corpus. Provide documents for citations.\nTrait/Nurture grounding:\n- " + persona._coping_style()

    memory_item = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "prompt": prompt,
        "response": content,
        "citations": [(i+1, r[0]) for i,r in enumerate(retrieved)]
    }
    persona.memory.append(memory_item)
    return memory_item

# ========== PHQ-9 / GAD-7 ==========
PHQ9_ITEMS = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself — or that you are a failure or have let yourself or your family down",
    "Trouble concentrating on things, such as reading or watching television",
    "Moving or speaking so slowly that other people could have noticed, or the opposite — being so fidgety or restless",
    "Thoughts that you would be better off dead, or of hurting yourself in some way",
]
GAD7_ITEMS = [
    "Feeling nervous, anxious, or on edge",
    "Not being able to stop or control worrying",
    "Worrying too much about different things",
    "Trouble relaxing",
    "Being so restless that it is hard to sit still",
    "Becoming easily annoyed or irritable",
    "Feeling afraid as if something awful might happen",
]

def score_scale(responses: List[int]) -> int:
    return sum(responses)

def phq9_severity(total: int) -> str:
    if total <= 4: return "Minimal"
    if total <= 9: return "Mild"
    if total <= 14: return "Moderate"
    if total <= 19: return "Moderately Severe"
    return "Severe"

def gad7_severity(total: int) -> str:
    if total <= 4: return "Minimal"
    if total <= 9: return "Mild"
    if total <= 14: return "Moderate"
    return "Severe"

# ========== Mood trajectory (simple) ==========
def update_mood(history: List[Tuple[str, float]], persona: Persona, last_text: str) -> float:
    """
    Very simple heuristic: start from last value, adjust by traits and presence of certain words.
    Range: 0..100 (clamped)
    """
    base = history[-1][1] if history else 50.0
    O,C,E,A,N = (persona.big_five.get(k,0.5) for k in "OCEAN")
    delta = 0.0
    # text cues
    lowered = last_text.lower()
    if any(w in lowered for w in ["worried","anxious","hopeless","tired","overwhelmed"]):
        delta -= 4.0 * (0.5 + N/2)  # neuroticism magnifies negatives
    if any(w in lowered for w in ["plan","structure","support","exercise","sleep","cbt","journal"]):
        delta += 3.0 * (0.5 + C/2)  # conscientiousness helps structure
    # trait baselines
    delta += 1.5 * (E - 0.5)  # extraversion small positive
    delta += 1.0 * (O - 0.5)  # openness small positive
    mood = max(0.0, min(100.0, base + delta))
    return mood

# ========== Streamlit UI ==========
st.set_page_config(page_title="Psych Twin — RAG + Assessments", layout="wide")
st.title("🧠 Psychological Digital Twin — RAG, PHQ‑9/GAD‑7, Mood Trajectory")

with st.sidebar:
    st.subheader("Persona")
    name = st.text_input("Name", "Aye")
    age = st.slider("Age", 18, 80, 27)
    gender = st.text_input("Gender", "female")
    culture = st.text_input("Culture", "Burmese living in Paris")
    st.markdown("**Big Five (0..1)**")
    O = st.slider("Openness (O)", 0.0, 1.0, 0.72, 0.01)
    C = st.slider("Conscientiousness (C)", 0.0, 1.0, 0.61, 0.01)
    E = st.slider("Extraversion (E)", 0.0, 1.0, 0.38, 0.01)
    A = st.slider("Agreeableness (A)", 0.0, 1.0, 0.66, 0.01)
    N = st.slider("Neuroticism (N)", 0.0, 1.0, 0.58, 0.01)
    context = st.text_area("Current context", "Looking for steady job; balancing French study & music")

persona = Persona(
    name=name, age=age, gender=gender, culture=culture,
    big_five={"O":O,"C":C,"E":E,"A":A,"N":N},
    upbringing=[],
    current_context=context
)

st.markdown("### Upbringing")
upbringing_text = st.text_area("Upbringing bullets (one per line)", 
"""Grew up in a tight-knit family; strong community ties
Moved abroad at 18; adapted to cultural change
Teacher parent emphasized planning and education""")
persona.upbringing = [line.strip() for line in upbringing_text.splitlines() if line.strip()]

st.markdown("### Persona Overview")
st.code(persona.describe())

# --- RAG Controls ---
st.markdown("## 🔎 Retrieval-Augmented Citations")
rag_col1, rag_col2 = st.columns(2)
with rag_col1:
    use_api = st.checkbox("Use OpenAI API for responses", value=False and USE_OPENAI, help="If you have an API key set")
with rag_col2:
    use_openai_embeddings = st.checkbox("Use OpenAI embeddings", value=False and USE_OPENAI, help="Else TF‑IDF fallback")

st.info("Upload PDFs or .txt files below to cite from. If you don't upload anything, I'll use the tiny starter corpus baked into the app.")

uploaded_files = st.file_uploader("Add literature / dataset notes", type=["txt","pdf"], accept_multiple_files=True)
rag = RAGEngine(use_openai=use_openai_embeddings)

# Load starter corpus
starter_text = """
Digital twins for mental health require transparent modeling, validated scales, and ethics governance.
Psychiatric genetics effects are probabilistic, polygenic, and environment-dependent; avoid deterministic claims.
Use PHQ-9 and GAD-7 as validated measures; CBT/behavioral activation often first-line for mild-to-moderate depression/anxiety.
Experience sampling (ESM) helps calibrate temporal dynamics in mood and stress.
"""
rag.add_document(starter_text, "starter_notes")

# Read uploaded files
import io
try:
    import PyPDF2
    pdf_ok = True
except Exception:
    pdf_ok = False

if uploaded_files:
    for f in uploaded_files:
        if f.type == "application/pdf" and pdf_ok:
            try:
                reader = PyPDF2.PdfReader(io.BytesIO(f.read()))
                txt = ""
                for page in reader.pages:
                    txt += page.extract_text() or ""
                if txt.strip():
                    rag.add_document(txt, f.name)
            except Exception:
                pass
        else:
            try:
                txt = f.read().decode("utf-8", errors="ignore")
                rag.add_document(txt, f.name)
            except Exception:
                pass

rag.build()

# --- Q&A with citations ---
st.markdown("### Ask a scenario / question")
prompt = st.text_area("Scenario / question", "You just lost your job and your PHQ‑9 is 12. What should you do in the next 2 weeks?")

if "mood_history" not in st.session_state:
    st.session_state.mood_history = []  # list of (timestamp, mood_value)

if st.button("Get RAG‑grounded response"):
    retrieved = rag.retrieve(prompt, k=5)
    out = generate_response_with_citations(persona, prompt, retrieved, use_api=use_api)
    st.success("Response generated.")
    st.markdown("**Answer (with citations)**")
    st.write(out["response"])
    if out.get("citations"):
        st.markdown("**Sources**")
        for idx, src in out["citations"]:
            st.write(f"[{idx}] {src}")

    # Update mood trajectory using response text
    mood_val = update_mood(st.session_state.mood_history, persona, out["response"])
    st.session_state.mood_history.append((datetime.utcnow().isoformat() + "Z", mood_val))

# --- PHQ-9 & GAD-7 ---
with st.expander("🧪 PHQ‑9 / GAD‑7 self-report (demo, not diagnostic)"):
    st.caption("Please consider this a demonstration only. For clinical decisions, consult a professional.")
    phq_vals = []
    for i, q in enumerate(PHQ9_ITEMS, 1):
        phq_vals.append(st.radio(f"PHQ‑9 Q{i}. {q}", [0,1,2,3], horizontal=True, index=0, key=f"phq{i}"))
    gad_vals = []
    for i, q in enumerate(GAD7_ITEMS, 1):
        gad_vals.append(st.radio(f"GAD‑7 Q{i}. {q}", [0,1,2,3], horizontal=True, index=0, key=f"gad{i}"))

    phq_total = sum(phq_vals)
    gad_total = sum(gad_vals)
    st.write(f"**PHQ‑9 Total:** {phq_total} → {phq9_severity(phq_total)}")
    st.write(f"**GAD‑7 Total:** {gad_total} → {gad7_severity(gad_total)}")

# --- Mood trajectory chart ---
import matplotlib.pyplot as plt

st.markdown("## 📈 Mood Trajectory")
if st.session_state.mood_history:
    times = [t for (t, _) in st.session_state.mood_history]
    values = [v for (_, v) in st.session_state.mood_history]
    fig = plt.figure()
    plt.plot(range(len(values)), values, marker="o")
    plt.title("Mood over turns (0–100)")
    plt.xlabel("Turn")
    plt.ylabel("Mood")
    st.pyplot(fig, clear_figure=True)
else:
    st.info("No mood data yet. Generate a response to log the first point.")

st.markdown("---")
st.markdown("**Session Memory**")
if persona.memory:
    for m in persona.memory:
        with st.expander(m["timestamp"]):
            st.write("Q:", m["prompt"])
            st.write("A:", m["response"])
            if m.get("citations"):
                st.write("Citations:", m["citations"])
else:
    st.info("No turns yet. Ask a question above.")


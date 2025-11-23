# 🧠 Silicon Sampling: Psychological Digital Twin (Minimal Demo)

## 🌍 Project Overview

Silicon Sampling explores how artificial cognitive architectures can emulate aspects of human psychology by integrating nature (innate traits) and nurture (upbringing, culture, life history) into a unified computational model.

This minimal prototype demonstrates how a simulated persona—defined by Big Five traits, upbringing, and current context—responds to life events and mental-health prompts with grounded, explainable reasoning.

The project sits at the intersection of:

- Computational psychiatry
- Cognitive modeling & AI safety
- Digital twin and personalized well-being systems

It aims to pave the way toward responsible, interpretable, and ethically aligned mental-health simulations that help researchers, clinicians, and educators understand human decision-making dynamics.

---

## 🧩 How It Works

Each synthetic human agent (a “psych twin”) is parameterized by:

- Nature – Big Five personality traits (O, C, E, A, N)
- Nurture – Upbringing, cultural background, and formative experiences
- Context – Current environment, goals, and stressors

Given a real-world psychological scenario (e.g., “You just lost your job”), the model produces a response that includes:

- A natural-language reaction (how the persona thinks, feels, and acts)
- A grounding explanation linking output to traits and upbringing (e.g., “plans next steps because of high Conscientiousness and teacher parent influence”)

Two modes are available:

- Mock Mode (Offline) — lightweight, rule-based simulation

# 🧠 Silicon Sampling — Psychological Digital Twin (Demo)

## 🌍 Purpose

This repository contains a minimal prototype of a "psychological digital twin" — a small, explainable simulation that generates persona-based responses grounded in trait priors (Big Five), upbringing, and contextual prompts. It's intended for research, education, and responsible experimentation.

The canonical demo to run is `psych_twin_rag_app.py` at the repository root. Alternate demo variants and experimental scripts are in the `demos/` folder.

---

## Quick Highlights

- **Main demo:** `psych_twin_rag_app.py` (Streamlit app — recommended)
- **Demos folder:** `demos/` contains older or alternative demo scripts (`psych_twin_demo.py`, `rag_twin.py`, etc.)
- **RAG support:** Retrieval-augmented generation from `./corpus/` is supported; archived RAG README is in `demos/README_RAG.md`.

---

## Getting Started (Windows — PowerShell)

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
```

3. Run the main demo (Streamlit):

```powershell
streamlit run psych_twin_rag_app.py
```

If you prefer to run one of the alternate demos:

```powershell
streamlit run demos\psych_twin_demo.py
# or
python demos\rag_twin.py
```

### Optional: OpenAI API Mode

- Set your key in PowerShell (current session):

```powershell
$env:OPENAI_API_KEY = "sk-..."
```

- Or persist with `setx` and restart shell:

```powershell
setx OPENAI_API_KEY "sk-..."
```

Then enable "Use OpenAI API" in the app sidebar.

---

## RAG (Retrieval-Augmented Generation)

Place `.txt` or `.pdf` documents in `./corpus/` (a `starter_notes.txt` is included). The RAG variant (`rag_twin.py` and RAG-enabled Streamlit flows) can use OpenAI embeddings or a TF‑IDF fallback.

See `demos/README_RAG.md` for the original RAG notes and guidance.

---

## Structure

- `psych_twin_rag_app.py`: Main Streamlit app (recommended entry point)
- `corpus/`: Documents used by the RAG pipeline
- `counseling_schema.json`: Example de-identified counseling record schema
- `demos/`: Alternate demo scripts and archived READMEs

---

## Deploying to GitHub + Streamlit Cloud

1. Initialize git (if not already):

```powershell
git init
git add .
git commit -m "Initial cleanup: merged READMEs and demos README"
```

2. Create a GitHub repo (on the web) and add remote, then push:

```powershell
git remote add origin https://github.com/<your-username>/<repo-name>.git
git branch -M main
git push -u origin main
```

3. On Streamlit Cloud, create a new app and point it at your GitHub repository. Set the start command to:

```
streamlit run psych_twin_rag_app.py
```

And set the Python package requirements from `requirements.txt`.

---

## Ethics & Usage

- This project is a research/demo artifact — not clinical software.
- Use only de-identified data for any counseling examples; follow IRB and GDPR/HIPAA rules when working with real human data.

---

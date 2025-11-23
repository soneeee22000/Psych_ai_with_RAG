
# RAG-Augmented Psychological Twin

This folder contains a **retrieval-augmented generation (RAG)** scaffold that grounds your psych‑twin's
answers in recent/relevant literature you place in `./corpus`. It supports:
- **OpenAI embeddings** (if `OPENAI_API_KEY` is set) or **TF‑IDF fallback** (no internet required).
- Bracket-style inline citations [1], [2] tied to retrieved snippets.
- A de‑identified **counseling record schema** you can extend for synthetic or consented records.

## Quickstart

```bash
pip install scikit-learn openai PyPDF2
python rag_twin.py
```
- Add `.txt` or `.pdf` files into `./corpus/`. We included a `starter_notes.txt` file.
- When prompted, type a scenario/question (e.g., "Best-evidence CBT guidance for job loss & depression?").

## How it fits the Silicon Sampling vision

- **Nature (genetic/trait priors):** Keep using your Big‑Five + optional polygenic *summary* priors (never deterministic).
- **Nurture (upbringing, context):** Condition prompts on structured life-history & current stressors.
- **Grounding (RAG):** Retrieve literature/dataset notes to support answers with explicit citations.

## Sensitive Data Guardrails

- Use **de‑identified** counseling records only, aligned with the included JSON schema (`counseling_schema.json`).
- If you ever handle real health data, obtain **consent** and **IRB/ethics approval**, and comply with GDPR/HIPAA.
- Treat genetic associations as **probabilistic** and environmentally moderated.

## Next Improvements

- Add a **vector DB** (FAISS/Milvus) for scalability.
- Plug the RAG pipeline into your **Streamlit twin app** (retrieve → augment prompt → generate).
- Add **PHQ‑9/GAD‑7** prediction heads and **mood dynamics** charts.
- Implement dataset connectors (e.g., DAIC‑WOZ transcripts) via loaders with license checks.

— Built for rapid experimentation by Pyae Sone Kyaw.

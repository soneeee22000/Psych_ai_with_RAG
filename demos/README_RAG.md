````markdown
# RAG-Augmented Psychological Twin (archived)

This folder contains a **retrieval-augmented generation (RAG)** scaffold that grounds psych‑twin answers in documents placed in `./corpus`.

Features:
- OpenAI embeddings (if `OPENAI_API_KEY` is set) or TF‑IDF fallback
- Inline bracket-style citations tied to retrieved snippets
- De-identified `counseling_schema.json` for synthetic/consented records

Quickstart:

```powershell
pip install scikit-learn openai PyPDF2
python rag_twin.py
```

- Add `.txt` or `.pdf` files into `./corpus/` (a `starter_notes.txt` is included)
- When prompted, type a scenario or question (e.g., "Best-evidence CBT guidance for job loss & depression?")

Notes and guardrails:
- Use de-identified records only; get IRB/consent for real data
- Keep genetic associations probabilistic and context-aware

Next improvements:
- Add a vector DB (FAISS/Milvus)
- Plug RAG into the Streamlit app (retrieve → augment prompt → generate)
- Add PHQ-9/GAD-7 prediction and mood charts

— Built by Pyae Sone Kyaw

````

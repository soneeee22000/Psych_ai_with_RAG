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
- LLM Mode (API) — enhanced realism using GPT models (optional)

---

## ⚙️ Installation & Usage

Requirements

Install dependencies into a Python virtual environment. The app uses `streamlit` and optionally `openai` for API mode.

Create a virtual environment and install packages (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Activate the venv (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
# If ExecutionPolicy blocks the script, run once in this shell:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Run the app (after activating or using the venv python):

```powershell
streamlit run psych_twin_demo.py
# or without activating:
.\.venv\Scripts\python -m streamlit run psych_twin_demo.py
```

Optional — enable OpenAI API mode

- macOS / Linux:

```bash
export OPENAI_API_KEY="sk-..."
```

- Windows (PowerShell):

```powershell
setx OPENAI_API_KEY "sk-..."
# Then restart your PowerShell session or use $env:OPENAI_API_KEY for the current session:
$env:OPENAI_API_KEY = "sk-..."
```

Then, in the app sidebar, tick "Use OpenAI API" and supply the desired model.

---

## Controls & UI

When the app is running you can:

- Adjust the Big Five sliders (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism)
- Enter upbringing bullets and current context
- Type a scenario or question
- Click **Get response**

The interface displays:

- Persona summary
- Simulated response & grounding explanation
- Session memory of previous interactions

---

## 🧠 Example Output

**Scenario:** "You just lost your job. How do you respond?"

**Response:**

> "As a reflective person, I feel worried but try to stay grounded. I'll map my finances, reach out to contacts, and plan for two weeks."

**Explanation:**

> Upbringing influences: Teacher parent emphasized planning and education | Coping style: structured checklist, self-reflection, considers others.

---

## 🌱 Alignment with UN Sustainable Development Goals (SDGs)

| SDG | Goal | How the Project Contributes |
|---|---|---|
| SDG 3: Good Health and Well-Being | Ensure healthy lives and promote well-being for all at all ages | The psychological digital twin provides a safe simulation environment for exploring stress, coping, and intervention outcomes, contributing to preventive mental-health innovation and personalized well-being analytics. |
| SDG 4: Quality Education | Ensure inclusive and equitable quality education | The model serves as an interactive learning tool for psychology and AI students to visualize how nature and nurture interplay in mental processes—encouraging AI-literate mental-health education. |
| SDG 9: Industry, Innovation and Infrastructure | Build resilient infrastructure, promote inclusive and sustainable industrialization, and foster innovation | Demonstrates a responsible AI framework integrating explainability, ethics, and human-centric modeling—key to sustainable digital infrastructure for mental-health research. |
| SDG 16: Peace, Justice and Strong Institutions | Promote inclusive societies and build effective, accountable institutions | Encourages transparent, interpretable mental-health simulations that can inform ethical AI policy, reduce bias, and improve trust in computational social science systems. |
| SDG 17: Partnerships for the Goals | Strengthen global partnerships for sustainable development | The framework invites cross-disciplinary collaboration among AI researchers, clinicians, and policy experts toward ethical, data-driven mental-health innovation. |

---

## 🧬 Future Directions

- Integrate mood dynamics and PHQ-9/GAD-7 assessment modules
- Build population-scale synthetic mental-health datasets for safe experimentation
- Explore ethical AI governance frameworks for digital-twin psychology
- Partner with institutions for clinical validation and educational deployment

---

## ⚖️ Ethics & Disclaimer

- This system does not create consciousness or replicate real individuals.
- All simulations are synthetic and intended solely for research, education, and responsible AI prototyping.
- Use of any personal or sensitive data must comply with GDPR and local IRB/ethics review standards.
- Before any clinical or operational use, seek appropriate ethics approvals and domain expert validation.

---

## 👤 Author

Pyae Sone Kyaw — Paris, France

Dual M.Sc. in Data Science & Artificial Intelligence
Focus: Computational Social Science, AI Governance, and Digital-Human Modeling

---

## License

Please include a license of your choice (MIT, Apache-2.0, etc.) or add institutional terms if needed.

---

If you'd like, I can:
- add a short `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md`,
- pin package versions in `requirements.txt`, or
- run the app now and capture a screenshot of the UI for the README.

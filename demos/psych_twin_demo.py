
import streamlit as st
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any
from datetime import datetime
import random
import os

# Optional: OpenAI API if available; otherwise mock mode
USE_OPENAI = False
try:
    from openai import OpenAI
    USE_OPENAI = True
except Exception:
    USE_OPENAI = False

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

    def respond_mock(self, prompt: str) -> Dict[str, Any]:
        O,C,E,A,N = (self.big_five.get(k,0.5) for k in "OCEAN")
        base = f"As a {self._tone()} person, I hear this situation: {prompt.strip()} "
        if "lost your job" in prompt.lower():
            affect = "I'm worried but trying to stay grounded." if N >= 0.5 else "I feel challenged but optimistic."
            action = "I'll map my finances, reach out to 2 contacts, and set a 2-week plan." if C >= 0.5 else "I'll take a day to decompress, then look for low-hanging wins."
        elif "friend invites you out" in prompt.lower():
            affect = "I'm hesitant but curious." if E < 0.5 else "I could use the energy boost from being around people."
            action = "I'll go for a short time and leave if I feel overwhelmed." if N >= 0.6 else "I'll go and try to enjoy it, keeping tomorrow's schedule in mind."
        else:
            affect = "I'm evaluating options before reacting."
            action = "I'll list 3 options and pick one to try today."
        coping = self._coping_style()
        explanation = f"{self._explain_from_upbringing()} | Coping style: {coping}"
        text = f"{base}\n{affect} {action}"
        memory_item = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "prompt": prompt,
            "response": text,
            "explanation": explanation,
        }
        self.memory.append(memory_item)
        return memory_item

    def respond_openai(self, prompt: str, model_name: str = "gpt-4o-mini", system_preamble: str = "") -> Dict[str, Any]:
        if not USE_OPENAI:
            raise RuntimeError("OpenAI not available on this system. Use mock mode.")
        client = OpenAI()
        sys_msg = system_preamble or (
            "You are a psychological digital twin that must ground responses in supplied trait values "
            "and upbringing facts. Speak empathetically, cite which traits/upbringing influence key parts of your answer."
        )
        # Build persona preface
        preface = (
            f"Persona: {self.name}, {self.age}, {self.gender}, culture={self.culture}\n"
            f"Traits (0..1): {json.dumps(self.big_five)}\n"
            f"Upbringing bullets: {self.upbringing}\n"
            f"Current context: {self.current_context}\n"
        )
        messages = [
            {"role":"system", "content":sys_msg},
            {"role":"user", "content":preface + "\nUser scenario/question:\n" + prompt + "\n\nReturn two fields:\n- response\n- explanation (reference traits/upbringing explicitly)\n"}
        ]
        chat = client.chat.completions.create(model=model_name, messages=messages, temperature=0.7)
        content = chat.choices[0].message.content.strip()
        # naive parse
        response = content
        explanation = "Grounded in traits/upbringing as requested."
        memory_item = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "prompt": prompt,
            "response": response,
            "explanation": explanation
        }
        self.memory.append(memory_item)
        return memory_item

st.set_page_config(page_title="Psych Twin Demo", layout="wide")
st.title("🧠 Psychological Digital Twin — Minimal Demo")

st.sidebar.subheader("Persona")
name = st.sidebar.text_input("Name", "Aye")
age = st.sidebar.slider("Age", 18, 80, 27)
gender = st.sidebar.text_input("Gender", "female")
culture = st.sidebar.text_input("Culture", "Burmese living in Paris")

st.sidebar.markdown("**Big Five (0..1)**")
O = st.sidebar.slider("Openness (O)", 0.0, 1.0, 0.72, 0.01)
C = st.sidebar.slider("Conscientiousness (C)", 0.0, 1.0, 0.61, 0.01)
E = st.sidebar.slider("Extraversion (E)", 0.0, 1.0, 0.38, 0.01)
A = st.sidebar.slider("Agreeableness (A)", 0.0, 1.0, 0.66, 0.01)
N = st.sidebar.slider("Neuroticism (N)", 0.0, 1.0, 0.58, 0.01)

upbringing_text = st.sidebar.text_area("Upbringing bullets (one per line)", 
"""Grew up in a tight-knit family; strong community ties
Moved abroad at 18; adapted to cultural change
Teacher parent emphasized planning and education""")

context = st.sidebar.text_area("Current context", "Looking for steady job; balancing French study & music")

use_api = st.sidebar.checkbox("Use OpenAI API (if installed & key set)", value=False)
model_name = st.sidebar.text_input("OpenAI model (if API mode)", "gpt-4o-mini")

persona = Persona(
    name=name, age=age, gender=gender, culture=culture,
    big_five={"O":O,"C":C,"E":E,"A":A,"N":N},
    upbringing=[line.strip() for line in upbringing_text.splitlines() if line.strip()],
    current_context=context
)

st.markdown("### Persona Overview")
st.code(persona.describe())

st.markdown("### Ask a scenario / question")
prompt = st.text_area("Scenario / question", "You just lost your job. How do you respond in the next 48 hours?")
if st.button("Get response"):
    try:
        if use_api and USE_OPENAI:
            out = persona.respond_openai(prompt, model_name=model_name)
        else:
            out = persona.respond_mock(prompt)
        st.success("Response generated.")
        st.markdown("**Answer**")
        st.write(out["response"])
        st.markdown("**Why (grounding)**")
        st.write(out["explanation"])
    except Exception as e:
        st.error(f"Error: {e}")

st.markdown("---")
st.markdown("**Session Memory**")
if persona.memory:
    for m in persona.memory:
        with st.expander(m["timestamp"]):
            st.write("Q:", m["prompt"])
            st.write("A:", m["response"])
            st.write("Why:", m["explanation"])
else:
    st.info("No turns yet. Ask a question above.")

    
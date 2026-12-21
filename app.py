"""AI Study Pack Generator.

One file, two front-ends sharing the same AI logic:
  * Gradio    -> develop and test in Google Colab   (import app; app.launch_gradio())
  * Streamlit -> deploy on Streamlit Community Cloud (streamlit run app.py)
"""

import os
import tempfile

from groq import Groq

GROQ_MODEL = "openai/gpt-oss-120b"
MAX_NOTES_CHARS = 24000
LEVELS = ["Beginner", "Intermediate", "Advanced"]

# --------------------------------------------------------------------------- #
# Shared core logic
# --------------------------------------------------------------------------- #
def _ascii(value) -> str:
    """Strip non-ASCII characters so HTTP header encoding never crashes."""
    return "".join(ch for ch in str(value) if ord(ch) < 128).strip()


def get_api_key() -> str:
    """Find GROQ_API_KEY in: env var, Colab Secrets, then Streamlit secrets."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        try:
            from google.colab import userdata  # only exists inside Colab

            key = userdata.get("GROQ_API_KEY")
        except Exception:
            key = None
    if not key:
        try:
            import streamlit as st

            key = st.secrets["GROQ_API_KEY"]
        except Exception:
            key = None
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY not found. Add it to Colab Secrets, an environment "
            "variable, or Streamlit Secrets."
        )
    return _ascii(key)


def extract_pdf_text(source) -> str:
    """Read text from a PDF (file path or file-like object)."""
    from pypdf import PdfReader

    reader = PdfReader(source)
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages).strip()


SYSTEM_PROMPT = """You are an expert teacher and learning-science coach.
Create a complete STUDY PACK in clean Markdown. Use exactly these sections, in order:

# Study Pack: <topic>
## 1. Overview
A clear summary in 120-180 words, pitched at the requested level.
## 2. Key Concepts
8-12 bullets: **term** - plain-language definition (add a tiny example where useful).
## 3. Flashcards
Exactly N flashcards as:
**Q1:** question
**A1:** answer
(blank line between cards)
## 4. Practice Quiz
Exactly M multiple-choice questions, options A-D, no answers shown here.
## 5. Answer Key
For every quiz question: the correct letter and a one-line explanation.
## 6. Study Plan
A day-by-day plan for D days: what to study, what to practice, a 10-minute review.
## 7. Common Mistakes & Memory Tips
5 bullets.

Rules:
- If the user supplies notes, base everything on those notes and stay faithful to them.
- Be accurate. Do not invent facts. Keep wording simple and scannable.
- Output only the Markdown study pack, no preamble."""


def build_study_pack(topic, level, notes, n_cards, n_quiz, days) -> str:
    client = Groq(api_key=get_api_key())
    user_msg = (
        f"Topic: {topic}\nLevel: {level}\n"
        f"Flashcards (N): {n_cards}\nQuiz questions (M): {n_quiz}\nStudy plan days (D): {days}\n"
    )
    if notes:
        user_msg += f"\nStudent notes / source material:\n{notes[:MAX_NOTES_CHARS]}"
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.5,
        max_tokens=6000,
    )
    return (resp.choices[0].message.content or "").strip()


def generate(topic, level, notes, pdf_source, n_cards, n_quiz, days) -> str:
    """Validate inputs, merge optional PDF text, and build the pack."""
    topic = (topic or "").strip()
    if not topic:
        raise ValueError("Please enter a topic.")
    notes = (notes or "").strip()
    if pdf_source is not None:
        pdf_text = extract_pdf_text(pdf_source)
        if not pdf_text:
            raise ValueError("Could not read any text from that PDF (it may be scanned images).")
        notes = f"{notes}\n\n{pdf_text}".strip()
    return build_study_pack(topic, level, notes, int(n_cards), int(n_quiz), int(days))


# --------------------------------------------------------------------------- #
# Front-end 1: Gradio (Colab development)
# --------------------------------------------------------------------------- #
def launch_gradio(share: bool = True):
    import gradio as gr

    def _run(topic, level, notes, pdf_path, n_cards, n_quiz, days):
        try:
            pack = generate(topic, level, notes, pdf_path, n_cards, n_quiz, days)
        except Exception as exc:
            raise gr.Error(str(exc))
        out = os.path.join(tempfile.mkdtemp(), "study_pack.md")
        with open(out, "w", encoding="utf-8") as f:
            f.write(pack)
        return pack, out

    with gr.Blocks(title="AI Study Pack Generator") as demo:
        gr.Markdown("# 📚 AI Study Pack Generator\nTurn any topic or notes into a full study pack.")
        topic = gr.Textbox(label="Topic", placeholder="e.g. Photosynthesis, TCP/IP, French Revolution")
        with gr.Row():
            level = gr.Dropdown(LEVELS, value="Intermediate", label="Level")
            n_cards = gr.Slider(5, 30, value=10, step=1, label="Flashcards")
            n_quiz = gr.Slider(3, 20, value=5, step=1, label="Quiz questions")
            days = gr.Slider(1, 14, value=5, step=1, label="Study plan days")
        notes = gr.Textbox(label="Your notes (optional)", lines=6)
        pdf = gr.File(label="Upload a PDF (optional)", file_types=[".pdf"], type="filepath")
        btn = gr.Button("Generate Study Pack", variant="primary")
        output = gr.Markdown()
        download = gr.File(label="Download (.md)")
        btn.click(_run, [topic, level, notes, pdf, n_cards, n_quiz, days], [output, download])

    demo.launch(share=share, debug=True)


# --------------------------------------------------------------------------- #
# Front-end 2: Streamlit (deployment)
# --------------------------------------------------------------------------- #
def run_streamlit():
    import streamlit as st

    st.set_page_config(page_title="AI Study Pack Generator", page_icon="📚", layout="centered")
    st.title("📚 AI Study Pack Generator")
    st.caption("Turn any topic or notes into summary, flashcards, quiz and a study plan.")

    topic = st.text_input("Topic", placeholder="e.g. Photosynthesis, TCP/IP, French Revolution")
    c1, c2, c3, c4 = st.columns(4)
    level = c1.selectbox("Level", LEVELS, index=1)
    n_cards = c2.slider("Flashcards", 5, 30, 10)
    n_quiz = c3.slider("Quiz questions", 3, 20, 5)
    days = c4.slider("Plan days", 1, 14, 5)
    notes = st.text_area("Your notes (optional)", height=150)
    pdf = st.file_uploader("Upload a PDF (optional)", type=["pdf"])

    if st.button("Generate Study Pack", type="primary", use_container_width=True):
        with st.spinner("Building your study pack..."):
            try:
                st.session_state["pack"] = generate(topic, level, notes, pdf, n_cards, n_quiz, days)
            except Exception as exc:
                st.session_state.pop("pack", None)
                st.error(f"{type(exc).__name__}: {exc}")

    if st.session_state.get("pack"):
        st.divider()
        st.markdown(st.session_state["pack"])
        st.download_button(
            "Download study pack (.md)",
            st.session_state["pack"],
            file_name="study_pack.md",
            mime="text/markdown",
            use_container_width=True,
        )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def _in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


if _in_streamlit():
    run_streamlit()
elif __name__ == "__main__":
    launch_gradio()
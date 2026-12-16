"""
app.py - the chat page. Start it from the project folder with:

    streamlit run app.py

It opens in your browser. Type a question about the HDFC Bank annual reports; the answer comes with the
pages it was drawn from, any warnings from the automatic checks, a "How this was answered" panel, and
thumbs buttons. The sidebar shows what you have spent against the cap. All the work is done by src/ask.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import uuid

import streamlit as st

import chatlog
from ask import ABSTAINED, ANSWERED, BUDGET, DECLINED, DISCLAIMER, ERROR, NO_EVIDENCE, SetupError, build_asker

EXAMPLES = [
    "What is Liquidity Coverage Ratio for FY2026?"
    "What is HDFC Bank's total deposits in FY 2026?",
    "How did the deposits improve from FY2025 to FY2026",
    "What are they key milestones in FY2025",
]
PASSAGE_PREVIEW_CHARS = 700

st.set_page_config(page_title="HDFC Bank report analyst", page_icon="\U0001F3E6", layout="wide")

if st.session_state.get("ended"):
    st.title("Session ended")
    st.write("Thanks for trying the alpha version. You can now close this tab.")
    if st.button("Start a new session"):
        st.session_state.clear()
        st.rerun()
    st.stop()

def safe(text: str) -> str:
    """Streamlit treats $...$ as maths; escape it so amounts and prices print as written."""
    return text.replace("$", "\\$")


@st.cache_resource(show_spinner="Loading the search index (first time only)...")
def load_asker():
    return build_asker()


def get_asker():
    override = st.session_state.get("asker_override")          # tests and demos can supply their own
    return override if override is not None else load_asker()


def rate(asker, log_id: int, rating: int) -> None:
    chatlog.set_rating(asker.log_path, log_id, rating)
    st.session_state.rated[log_id] = rating


def cited_pages(answer) -> list[str]:
    seen: list[str] = []
    for year, page in answer.cited:
        label = f"FY{year} p.{page}"
        if label not in seen:
            seen.append(label)
    return seen


def render_details(answer) -> None:
    with st.expander("How this was answered"):
        st.markdown(safe(f"**Result:** {answer.outcome}" + (f" · flags: {', '.join(answer.flags)}" if answer.flags else "")))
        if answer.filters:
            years = ", ".join(f"FY{y}" for y in answer.filters.get("fiscal_year", []))
            st.markdown(f"**Fiscal-year filter:** {years}")
        if answer.sources:
            st.markdown("**Passages the model was given**")
            for source in answer.sources:
                label = source.section or source.heading or "no section label"
                st.markdown(safe(f"**{source.citation}** · {label} · found by {' + '.join(source.found_by)} · "
                                 f"similarity {source.dense_score:.2f} · keyword score {source.keyword_score:.1f}"))
                preview = source.text[:PASSAGE_PREVIEW_CHARS] + ("..." if len(source.text) > PASSAGE_PREVIEW_CHARS else "")
                st.text(preview)
        if answer.usage:
            u = answer.usage
            st.markdown(safe(f"**Model call:** {u['input_tokens']} tokens in, {u['output_tokens']} out, "
                             f"${u['cost_usd']:.5f} ({answer.model})"))
        t = answer.timings
        st.markdown(f"**Time:** {t['total']:.1f} s in total (search {t['search'] * 1000:.0f} ms, model {t['llm']:.1f} s)")
        if answer.log_error:
            st.caption(safe(f"Note: {answer.log_error}"))


def render_rating(asker, answer) -> None:
    if answer.log_id is None or asker.log_path is None:
        return
    if answer.log_id in st.session_state.rated:
        st.caption("Thanks for the feedback.")
        return
    up, down, _ = st.columns([1, 1, 12])
    up.button("\U0001F44D", key=f"up{answer.log_id}", on_click=rate, args=(asker, answer.log_id, 1))
    down.button("\U0001F44E", key=f"down{answer.log_id}", on_click=rate, args=(asker, answer.log_id, -1))


def render_answer(asker, answer) -> None:
    if answer.outcome in (BUDGET, ERROR):
        st.error(answer.text)
    elif answer.outcome in (DECLINED, NO_EVIDENCE):
        st.info(answer.text)
    else:
        st.markdown(safe(answer.text))
    for note in answer.warnings:
        st.warning(note)
    pages = cited_pages(answer)
    if pages and answer.outcome in (ANSWERED, ABSTAINED):
        st.caption("Pages cited: " + " · ".join(pages))
    render_details(answer)
    render_rating(asker, answer)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
try:
    asker = get_asker()
except SetupError as exc:
    st.title("HDFC Bank report analyst")
    st.caption("ALPHA · Study project · Not affiliated with HDFC Bank")
    st.info(
    "**Alpha version, built for learning and study.** This is an independent project and is "
    "**not associated with, endorsed by, or connected to HDFC Bank**. It reads the bank's public "
    "annual reports and can make mistakes, so check every figure against the cited page. "
    "Nothing here is investment advice.")
    st.error(f"Setup problem: {exc}")
    st.stop()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("rated", {})
st.session_state.setdefault("session_id", uuid.uuid4().hex[:12])

with st.sidebar:
    st.header("Annual Bank report analyst")
    st.caption(DISCLAIMER)
    years = asker.available_years()
    chosen = st.multiselect("Fiscal years (optional)", years, format_func=lambda y: f"FY{y}",
                            help="Leave empty to use any year named in your question, or search all years.")
    try:
        spent, cap = asker.spend()
        st.write(f"Spent so far: ${spent:.4f} of ${cap:.2f}".replace("$", "\\$"))
        st.progress(min(spent / cap, 1.0) if cap > 0 else 1.0)
    except (ValueError, RuntimeError) as exc:
        st.warning(str(exc))
    if st.button("New chat"):
        st.session_state.messages = []
        st.rerun()
    if st.button("End session"):
        st.session_state.clear()
        st.session_state.ended = True
        st.rerun()

st.title("HDFC Bank annual report analyst")
if years:
    st.caption(f"Ask about FY{years[0]} to FY{years[-1]}. Answers cite the report page they come from. Alpha version for study purposes only. Not affiliated with HDFC Bank. Answers come only from the indexed public annual reports and are not investment advice.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(safe(message["content"]))
        else:
            render_answer(asker, message["answer"])

if not st.session_state.messages:
    st.write("Try one of these:")
    for index, example in enumerate(EXAMPLES):
        if st.button(example, key=f"example{index}"):
            st.session_state.pending = example
            st.rerun()

prompt = st.chat_input("Ask about the HDFC Bank annual reports...") or st.session_state.pop("pending", None)
if prompt:
    with st.chat_message("user"):
        st.markdown(safe(prompt))
    with st.chat_message("assistant"):
        with st.spinner("Searching the reports..."):
            answer = asker.ask(prompt, session_id=st.session_state.session_id, fiscal_years=chosen or None)
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": answer.text, "answer": answer})
    st.rerun()

st.caption(DISCLAIMER)

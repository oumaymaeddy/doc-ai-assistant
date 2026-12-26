import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from agent import load_embeddings, build_vectorstore, build_agent
from langgraph.errors import GraphRecursionError
load_dotenv()


# ── 1. Page setup ──────────────────────────────────────────────
st.set_page_config(page_title="Doc AI Agent", page_icon="🤖")
st.title("🤖 Doc AI Agent")
st.caption("Upload a PDF. The agent decides when and how to search it.")


# ── 2. The memory drawer (survives every rerun) ────────────────
if "agent" not in st.session_state:
    st.session_state.agent = None      # the agent for the current PDF
    st.session_state.file_id = None    # which PDF is loaded
    st.session_state.messages = []     # the conversation (memory)


@st.cache_resource
def get_embeddings():
    # Loaded only once, even after many reruns
    return load_embeddings()


# ── 3. Sidebar: upload the PDF ─────────────────────────────────
with st.sidebar:
    st.header("📄 Your document")
    uploaded = st.file_uploader("Choose a PDF", type="pdf")

    # Build the agent only for a NEW file, not on every rerun
    if uploaded and uploaded.file_id != st.session_state.file_id:
        with st.spinner("Reading the PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getvalue())
                pdf_path = tmp.name

            vectorstore, n_pages, n_chunks = build_vectorstore(pdf_path, get_embeddings())
            os.unlink(pdf_path)

            st.session_state.agent = build_agent(vectorstore)
            st.session_state.file_id = uploaded.file_id
            st.session_state.messages = []
            st.session_state.stats = f"{n_pages} pages · {n_chunks} chunks"

    if st.session_state.agent:
        st.success(f"Ready: {st.session_state.stats}")


# ── 4. No PDF yet: stop here ───────────────────────────────────
if st.session_state.agent is None:
    st.info("👈 Upload a PDF to start.")
    st.stop()


# ── 5. Show the conversation so far ────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("steps"):
            with st.expander("🧠 Agent steps"):
                for step in msg["steps"]:
                    st.code(step)


# ── 6. A new question ──────────────────────────────────────────
question = st.chat_input("Ask a question about your document")

if question:
    # Write the question in the notebook (lesson 2)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # Send the WHOLE notebook to the agent (lesson 2)
    history = [(m["role"], m["content"]) for m in st.session_state.messages]

    with st.chat_message("assistant"):
        steps = []
        with st.spinner("Thinking..."):
            try:
                result = st.session_state.agent.invoke(
                    {"messages": history},
                    config={"recursion_limit": 10},
                )
                # The tools used for THIS question only
                new_messages = result["messages"][len(history):]
                steps = [
                    f"{call['name']}({call['args']})"
                    for m in new_messages
                    for call in getattr(m, "tool_calls", [])
                ]
                answer = result["messages"][-1].content

            except GraphRecursionError:
                # Guardrail: the agent took too many steps without answering
                answer = ("I searched several times without finishing. "
                          "Please ask a more specific question.")
            except Exception:
                # e.g. the AI service is busy (rate limit) or unreachable
                answer = "The AI service is busy right now. Please try again in a minute."

        st.write(answer)
    
    

    # Write the answer in the notebook (lesson 2)
    st.session_state.messages.append({"role": "assistant", "content": answer, "steps": steps})
# Doc AI Agent — Agentic RAG over your PDFs

An AI agent that answers questions about a PDF. Unlike a classic RAG app, the agent **decides** when to search the document, **which keywords** to use, and **how many times** to search, then answers with page citations.

## Live demo

👉 https://doc-ai-assistant-aniyhsuabmzz49fcr5tzt4.streamlit.app

> Please upload documents without personal data: retrieved passages are sent to the LLM provider (Groq) to write the answer.

## What makes it an agent

| | v1 — classic RAG (tag `v1`) | v2 — agentic RAG (current) |
|---|---|---|
| When it searches | Always, once per question | Only when needed (no search for "Hello") |
| Search keywords | The question as typed | Rewritten by the agent (query rewriting) |
| Number of searches | Exactly 1 | 0, 1 or several (e.g. one per topic in a comparison) |
| Tools | None | `search_document`, `get_current_time` |
| Conversation memory | Lost on every question | Kept, so follow-up questions work ("And at TELUS?") |
| Transparency | Answer only | Answer + **Agent steps** (tools and keywords used) |

## Features

- Upload a PDF and chat with it, in French or English
- The agent answers in the language of the question
- Page citations in every answer, like (p. 2)
- Says "the document does not contain this information" instead of inventing, after searching at least twice
- Remembers the conversation for follow-up questions
- Shows its reasoning steps in an expandable "Agent steps" panel

## How it works

```
1. Upload a PDF
   → load (PyPDF) → split into 500-character chunks → embed (all-MiniLM-L6-v2) → store in FAISS
   → built once per file, kept in st.session_state

2. Ask a question
   → the whole conversation is sent to the agent
   → the LLM decides: answer directly, or call a tool
   → search_document returns the 5 closest chunks with their page numbers
   → the LLM can search again with other keywords
   → when it has enough information, it writes the answer with citations
```

The agent loop (LLM decides → code runs the tool → result goes back to the LLM → repeat) is built with LangChain's `create_agent`, with a recursion limit as a guardrail against infinite loops.

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python |
| LLM | `openai/gpt-oss-120b` via the Groq API |
| Agent framework | LangChain `create_agent` (built on LangGraph) |
| Tool calling | `search_document`, `get_current_time` |
| PDF loading | PyPDF |
| Chunking | `RecursiveCharacterTextSplitter` (500 characters, 50 overlap) |
| Embeddings | Hugging Face `all-MiniLM-L6-v2` (sentence-transformers) |
| Vector store | FAISS (in memory) |
| Interface | Streamlit |
| Deployment | Streamlit Community Cloud, continuous deployment from `main` |

## Problems found and fixed

Testing on documents I know well showed real failure modes:

- **Streamlit reruns the whole script on every interaction.** In v1, the PDF was re-indexed on every question and the chat history was lost. Fix: the agent and the conversation live in `st.session_state`, and the index is rebuilt only when a new file is uploaded.
- **Subtle hallucination.** When comparing two jobs on a résumé, one chunk contained two positions, and the agent mixed their details. Fix: a system-prompt rule to use only facts written in the retrieved passages, with page citations.
- **False negative.** The same question about an appointment time was answered correctly once, and "not in the document" another time: the search used different keywords and the right chunk was not in the top 3. Fix: `k` raised from 3 to 5, and a rule to search at least twice before saying information is missing.
- **One test proves nothing.** LLMs are non-deterministic, so the next step is an automated evaluation set (questions with known answers) to measure reliability.

## Known limitations

- Answers can vary between runs (non-determinism).
- The index lives in memory: it is lost when the app restarts.
- Scanned PDFs (images only) are not supported, since there is no OCR.
- Retrieved passages are sent to Groq; sensitive documents would need a self-hosted model.

## Run locally

```bash
git clone https://github.com/oumaymaeddy/doc-ai-assistant
cd doc-ai-assistant
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file with your Groq API key (free at console.groq.com):

```
GROQ_API_KEY=your_key_here
```

Then start the app:

```bash
streamlit run app.py
```

## Project structure

```
doc-ai-assistant/
├── agent.py           # the brain: index, tools, system prompt, agent
├── app.py             # the interface: upload, chat, memory, agent steps
├── requirements.txt
├── README.md
└── .gitignore         # keeps .env and venv out of Git
```

## Roadmap

- [x] v1 — classic RAG (tag `v1`)
- [x] v2 — agentic RAG with tools, memory and agent steps
- [ ] Automated evaluation set to measure answer accuracy
- [ ] FastAPI endpoint
- [ ] Docker image

## Author

**Oumayma Oumouhou**
- GitHub: [@oumaymaeddy](https://github.com/oumaymaeddy)
- LinkedIn: https://www.linkedin.com/in/oumayma-oumouhou/

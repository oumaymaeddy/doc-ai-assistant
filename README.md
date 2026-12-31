# Doc AI Agent — Agentic RAG over your PDFs

An AI agent that answers questions about a PDF. Unlike a classic RAG app, the agent **decides** when to search the document, **which keywords** to use, and **how many times** to search, then answers with page citations.

It is available as a **Streamlit web app** and as a **REST API (FastAPI)**, packaged with **Docker**, and measured with an **automated evaluation script**.

## Live demo

👉 https://doc-ai-assistant-aniyhsuabmzz49fcr5tzt4.streamlit.app

> Please upload documents without personal data: retrieved passages are sent to the LLM provider (Groq) to write the answer.

## What makes it an agent

| | v1 — classic RAG (tag `v1`) | v2 — agentic RAG (current) |
|---|---|---|
| When it searches | Always, once per question | Only when needed (no search for "Hello") |
| Search keywords | The question as typed | Rewritten by the agent (query rewriting) |
| Number of searches | Exactly 1 | 0, 1 or several, capped at 3 per question |
| Tools | None | `search_document`, `get_current_time` |
| Conversation memory | Lost on every question | Kept, so follow-up questions work ("And at TELUS?") |
| Transparency | Answer only | Answer + **Agent steps** (tools and keywords used) |
| Interfaces | Streamlit only | Streamlit + REST API |

## Features

- Upload a PDF and chat with it, in French or English
- The agent answers in the language of the question
- Page citations in every answer, like (p. 2)
- Says "the document does not contain this information" instead of inventing, after searching at least twice
- Remembers the conversation for follow-up questions
- Shows its reasoning steps in an expandable "Agent steps" panel
- Handles errors gracefully: a clear message instead of a crash when the agent loops or the LLM service is busy

## How it works

```
1. Upload a PDF
   → load (PyPDF) → split into 500-character chunks → embed (all-MiniLM-L6-v2) → store in FAISS
   → built once per file

2. Ask a question
   → the whole conversation is sent to the agent
   → the LLM decides: answer directly, or call a tool
   → search_document returns the 5 closest chunks with their page numbers
   → the LLM can search again with other keywords (at most 3 searches)
   → when it has enough information, it writes the answer with citations
```

The agent loop (LLM decides → code runs the tool → result goes back to the LLM → repeat) is built with LangChain's `create_agent`. Two guardrails keep it safe: a prompt rule (soft) that caps searches at 3, and a recursion limit in the code (hard) that always stops a looping agent.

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
| Web interface | Streamlit |
| REST API | FastAPI, Pydantic, Uvicorn |
| Container | Docker |
| Evaluation | Custom Python script (keyword and behaviour checks, repeated runs) |
| Deployment | Streamlit Community Cloud, continuous deployment from `main` |

## Evaluation

`evals.py` is an automated exam for the agent: each test case has a question and success criteria, and each question is asked **3 times** because LLMs are non-deterministic.

| Check | Example |
|---|---|
| Keyword | The answer about AXA must contain "2017" |
| Missing information | The salary question must say the information is not in the document |
| Behaviour | At least 2 searches before saying "missing"; no search for "Hello" |

Results: the first run scored **92%**. Reading the failures showed one test was too strict (the agent was right, with different words), and one real agent error (a workplace confused with a school). After fixing the test, the latest run scored **100% (15/15)**. With few test cases, this is a good sign, not a proof: the next step is a larger and harder test set.

## Problems found and fixed

Testing on documents I know well, then in production, showed real failure modes:

- **Streamlit reruns the whole script on every interaction.** In v1, the PDF was re-indexed on every question and the chat history was lost. Fix: the agent and the conversation live in `st.session_state`, and the index is rebuilt only when a new file is uploaded.
- **Subtle hallucination.** When comparing two jobs on a résumé, one chunk contained two positions, and the agent mixed their details. Fix: a system-prompt rule to use only facts written in the retrieved passages, with page citations.
- **False negative.** The same question about an appointment time was answered correctly once, and "not in the document" another time: the search used different keywords and the right chunk was not in the top 3. Fix: `k` raised from 3 to 5, and a rule to search at least twice before saying information is missing.
- **Production crash.** On a short document, a broad question made the agent search again and again until it hit the recursion limit, and the uncaught error crashed the app. Fix: errors are caught and shown as clear messages, searches are capped at 3, broad questions use one wide search, and the recursion limit was tuned.
- **One test proves nothing.** LLMs are non-deterministic, so I built an automated evaluation script that repeats each question and gives a score.

## Known limitations

- Answers can vary between runs (non-determinism).
- The index lives in memory: it is lost when the app or the API restarts.
- The API keeps uploaded documents in memory, so `document_id` values are lost on restart.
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

Then start the web app:

```bash
streamlit run app.py
```

## REST API (FastAPI)

The same agent is also available as an API:

| Endpoint | Input | Output |
|---|---|---|
| `POST /upload` | A PDF file | A `document_id` |
| `POST /ask` | `document_id`, `question`, `history` | The answer and the agent steps |

Start it with:

```bash
uvicorn api:app --reload
```

The API is stateless: the client sends the conversation history with each question. Requests are validated with Pydantic, and errors return standard status codes (400, 404, 422, 503, 504). Interactive documentation is available at http://127.0.0.1:8000/docs.

## Run with Docker

```bash
docker build -t doc-ai-agent .
docker run -p 8000:8000 --env-file .env doc-ai-agent
```

Then open http://127.0.0.1:8000/docs.

- The image installs a CPU-only build of PyTorch to stay small, and downloads the embedding model at build time so the container starts fast.
- The API key is passed at runtime with `--env-file` and is never stored in the image.
- `.dockerignore` keeps `.env`, `venv` and PDF files out of the image.

## Project structure

```
doc-ai-assistant/
├── agent.py           # the brain: index, tools, system prompt, agent
├── app.py             # the web interface: upload, chat, memory, agent steps
├── api.py             # the REST API: /upload and /ask
├── evals.py           # automated evaluation: test cases x 3 runs
├── Dockerfile         # container image for the API
├── .dockerignore      # keeps .env, venv and PDFs out of the image
├── requirements.txt
├── README.md
└── .gitignore         # keeps .env and venv out of Git
```

## Roadmap

- [x] v1 — classic RAG (tag `v1`)
- [x] v2 — agentic RAG with tools, memory and agent steps
- [x] Automated evaluation script
- [x] Graceful error handling and guardrails
- [x] FastAPI endpoint
- [x] Docker image
- [ ] Cloud deployment of the API (AWS or Azure)
- [ ] CI/CD: run the evaluation on every push
- [ ] Persistent vector database
- [ ] Larger, harder evaluation set

## Author

**Oumayma Oumouhou**
- GitHub: [@oumaymaeddy](https://github.com/oumaymaeddy)
- LinkedIn: https://www.linkedin.com/in/oumayma-oumouhou/

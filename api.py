import os
import tempfile
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel

from agent import load_embeddings, build_vectorstore, build_agent

load_dotenv()


# ── 1. Create the API and load what is shared ──────────────────
app = FastAPI(title="Doc AI Agent API")
embeddings = load_embeddings()   # loaded once, when the API starts
agents = {}                      # "ticket" -> agent for that PDF (kept in memory)


# ── 2. Describe what a question request must contain ───────────
class Question(BaseModel):
    document_id: str
    question: str
    history: list[dict] = []     # [{"role": "user" or "assistant", "content": "..."}]


# ── 3. Door 1: upload a PDF, get a ticket ──────────────────────
@app.post("/upload")
def upload(file: UploadFile):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file.file.read())
        pdf_path = tmp.name

    vectorstore, n_pages, n_chunks = build_vectorstore(pdf_path, embeddings)
    os.unlink(pdf_path)

    document_id = uuid.uuid4().hex[:8]          # a short random ticket number
    agents[document_id] = build_agent(vectorstore)
    return {"document_id": document_id, "pages": n_pages, "chunks": n_chunks}


# ── 4. Door 2: ask a question about an uploaded PDF ────────────
@app.post("/ask")
def ask(request: Question):
    agent = agents.get(request.document_id)
    if agent is None:
        raise HTTPException(status_code=404, detail="Unknown document_id. Upload the PDF first.")

    # The client sends the history: the API remembers nothing (stateless)
    history = [(m["role"], m["content"]) for m in request.history]
    history.append(("user", request.question))

    try:
        result = agent.invoke({"messages": history}, config={"recursion_limit": 15})
    except GraphRecursionError:
        raise HTTPException(status_code=504, detail="The agent took too many steps. Ask a more specific question.")
    except Exception:
        raise HTTPException(status_code=503, detail="The AI service is busy. Try again in a minute.")

    new_messages = result["messages"][len(history):]
    steps = [
        f"{call['name']}({call['args']})"
        for m in new_messages
        for call in getattr(m, "tool_calls", [])
    ]
    return {"answer": result["messages"][-1].content, "steps": steps}
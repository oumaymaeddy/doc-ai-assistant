from datetime import datetime
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.agents import create_agent


SYSTEM_PROMPT = (
    "You are lumina, an assistant that answers questions about the user's PDF document.\n"
    "Rules:\n"
    "- For any question about the document, ALWAYS use search_document first. Never invent.\n"
    "- If the first search is not enough, search again with different keywords.\n"
    "- Use only facts written in the passages.\n"
    "- Before saying the answer is not in the document, search at least twice with different keywords.\n"
    "- If the document still does not contain the answer, say so clearly.\n"
    "- Never search more than 3 times for one question. Then answer with what you found.\n"
    "- For general questions about the whole document (topic, summary, main points), do ONE broad search and answer from it.\n"
    "- Cite the page in this exact format: (p. 2).\n"
    "- Answer in the same language as the question. Keep answers short."
)


# ── 1. The embedding model (loaded once by the app) ────────────
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


# ── 2. Read a PDF and build the search index (lesson 5A) ───────
def build_vectorstore(pdf_path, embeddings):
    pages = PyPDFLoader(pdf_path).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(pages)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, len(pages), len(chunks)


# ── 3. Build the agent for this PDF (lessons 5B + 6) ───────────
def build_agent(vectorstore):

    @tool
    def search_document(query: str) -> str:
        """Search the user's PDF document for passages related to the query.
        Use short, specific keywords. Returns passages with their page number."""
        results = vectorstore.similarity_search(query, k=5)
        return "\n\n".join(
            f"[page {doc.metadata['page'] + 1}] {doc.page_content}" for doc in results
        )

    @tool
    def get_current_time() -> str:
        """Get the current date and time on the user's computer."""
        return datetime.now().strftime("%A %d %B %Y, %H:%M")

    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    return create_agent(llm, tools=[search_document, get_current_time], system_prompt=SYSTEM_PROMPT)
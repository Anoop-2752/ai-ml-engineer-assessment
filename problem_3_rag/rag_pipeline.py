"""
HR Policy RAG Assistant using LangChain + ChromaDB + Groq.

The idea is simple — load the HR policy document, split it by sections,
embed and store in ChromaDB, then use Groq's LLaMA 3 to answer questions
based only on what's in the document.

One important design choice: we split on markdown headers (## Section Name)
instead of fixed character chunks. This way each policy section stays
intact as one chunk. Fixed-size chunking would cut mid-sentence and mix
unrelated policies together, which causes the retriever to fetch the
wrong context and the LLM to hallucinate.
"""

import os
import sys

from dotenv import load_dotenv
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from loguru import logger

load_dotenv()

# config
POLICY_FILE = "data/hr_policy.txt"
CHROMA_DIR = "chroma_db"
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.3-70b-versatile"
TOP_K = 4


def load_policy(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_document(text: str) -> list:
    # split on ## headers so each section is a self-contained chunk
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("##", "section")],
        strip_headers=False,
    )
    chunks = splitter.split_text(text)
    logger.info(f"Document split into {len(chunks)} chunks")
    return chunks


def build_vectorstore(chunks) -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
    )

    # reuse existing DB if already built — saves time on repeated runs
    if os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        logger.info("Loading existing ChromaDB...")
        return Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings,
        )

    logger.info("Building ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    logger.info("ChromaDB ready")
    return vectorstore


def build_rag_chain(vectorstore: Chroma):
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    # telling the LLM to only answer from context is the main
    # guardrail against hallucination
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an HR policy assistant for ACME Corporation.
Answer the employee's question using ONLY the context provided below.
If the answer is not in the context, say:
"I couldn't find that in the HR policy. Please contact HR directly."
Do not make up or infer anything not explicitly stated.

Context:
{context}"""),
        ("human", "{question}"),
    ])

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def check_confidence(vectorstore: Chroma, query: str) -> bool:
    """
    Quick check before hitting the LLM — if the top retrieved chunk
    has a high L2 distance it means nothing relevant was found.
    Better to return a fallback than send garbage context to the LLM.
    """
    results = vectorstore.similarity_search_with_score(query, k=1)
    if not results:
        return False
    _, score = results[0]
    logger.debug(f"Retrieval score: {score:.4f}")
    return score < 1.5  # L2 distance — lower means more similar


def ask(chain, vectorstore: Chroma, question: str) -> str:
    if not check_confidence(vectorstore, question):
        return "I couldn't find relevant information in the HR policy. Please contact HR directly."
    return chain.invoke(question)


def main():
    if not os.getenv("GROQ_API_KEY"):
        logger.error("GROQ_API_KEY not set. Add it to your .env file.")
        sys.exit(1)

    logger.info("Starting HR Policy Assistant...")

    policy_text = load_policy(POLICY_FILE)
    chunks = chunk_document(policy_text)
    vectorstore = build_vectorstore(chunks)
    chain = build_rag_chain(vectorstore)

    print("\n" + "="*50)
    print("HR Policy Assistant — ACME Corporation")
    print("Type 'quit' to exit")
    print("="*50 + "\n")

    while True:
        question = input("Your question: ").strip()

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        answer = ask(chain, vectorstore, question)
        print(f"\nAssistant: {answer}\n")
        print("-"*50 + "\n")


if __name__ == "__main__":
    main()


# ── FastAPI wrapper for Docker ─────────────────────────────────────────────────
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="HR Policy RAG Assistant",
    description="Ask questions about ACME Corporation HR policies.",
    version="1.0.0",
)

class QuestionRequest(BaseModel):
    question: str

class AnswerResponse(BaseModel):
    question: str
    answer: str

# initialize pipeline once at startup
@app.on_event("startup")
async def startup():
    global rag_chain, vectorstore_global
    policy_text = load_policy(POLICY_FILE)
    chunks = chunk_document(policy_text)
    vectorstore_global = build_vectorstore(chunks)
    rag_chain = build_rag_chain(vectorstore_global)
    logger.info("RAG pipeline ready")

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    answer = ask(rag_chain, vectorstore_global, request.question)
    return AnswerResponse(question=request.question, answer=answer)
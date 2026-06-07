
# AI/ML Engineer Assessment

**Author:** Anoop | [GitHub](https://github.com/Anoop-2752) · [Portfolio](https://anoop-portfolio-7w1u.vercel.app)  
**Stack:** Python 3.12 · Scikit-Learn · FastAPI · LangChain · ChromaDB · Groq LLaMA 3 · Docker

---

## Overview

This repository contains solutions to a 3-problem practical assessment covering core machine learning, production Python engineering, and GenAI/RAG systems.

| Problem | Topic | Key Technologies |
|---------|-------|-----------------|
| 1 | Predictive Maintenance ML Pipeline | Scikit-Learn, imbalanced-learn, SMOTE |
| 2 | Production Log Processor + API | FastAPI, Python Generators, OOP |
| 3 | Enterprise HR Policy RAG Assistant | LangChain, ChromaDB, Groq LLaMA 3 |

---

## Repository Structure
```
ai-ml-engineer-assessment/
│
├── problem_1_ml/
│   ├── pipeline.py          # dataset generation, SMOTE, model training
│   ├── evaluate.py          # PR-AUC, F2 score, threshold tuning
│   └── memo.md              # technical memo on metric selection
│
├── problem_2_api/
│   ├── log_processor.py     # refactored OOP log processor with generators
│   ├── main.py              # FastAPI async endpoint
│   ├── sample_logs.txt      # sample log file for testing
│   ├── requirements.txt
│   └── Dockerfile
│
├── problem_3_rag/
│   ├── rag_pipeline.py      # RAG pipeline + FastAPI wrapper
│   ├── data/
│   │   └── hr_policy.txt    # mock HR policy document
│   ├── requirements.txt
│   └── Dockerfile
│
├── docker-compose.yml       # runs both services together
├── .env.example             # environment variable template          
├── requirements.txt         # all dependencies pinned
└── README.md
```
---

## Prerequisites

| Tool | Version | Check |
|------|---------|-------|
| Python | 3.12.x | `python --version` |
| Conda | any | `conda --version` |
| Git | any | `git --version` |
| Docker Desktop | latest | `docker --version` |

---

## Local Setup

### 1. Clone the repository
```bash
git clone https://github.com/Anoop-2752/ai-ml-engineer-assessment.git
cd ai-ml-engineer-assessment
```

### 2. Create and activate the environment

** Conda (recommended)**
```bash
conda create -n aiml python=3.12 -y
conda activate aiml
```


### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up environment variables
```bash
cp .env.example .env
```

Open `.env` and add your Groq API key: GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxx

Get a free key at [console.groq.com](https://console.groq.com)

---

## Problem 1 — Predictive Maintenance ML Pipeline

### What it does
Builds an end-to-end classification pipeline on a highly imbalanced dataset
(100,000 sensor readings, 0.5% failure rate) to predict machine failures.

### Key decisions
- **SMOTE** inside an imblearn Pipeline — ensures SMOTE only runs during
  training, not at prediction time. Using sklearn's Pipeline would break this.
- **PR-AUC** as primary metric — accuracy is useless here. A model that
  predicts everything as normal gets 99.5% accuracy but catches zero failures.
- **F2 score** weights recall higher than precision — missing a failure is
  worse than a false alarm in a manufacturing context.
- **Threshold tuning** based on business cost — when FN cost = 100x FP cost,
  the optimal threshold shifts from 0.5 down to ~0.18 so the model catches
  more failures at the cost of more false alarms.

### Run it
```bash
cd problem_1_ml

# step 1 — train models
python pipeline.py

# step 2 — evaluate and tune threshold
python evaluate.py
```

### Expected output
```
PR-AUC  : 0.8x
ROC-AUC : 0.9x
F2 Score: 0.7x
Optimal threshold  : 0.1800
False Negatives    : 95
False Positives    : 1115
Total Business Cost: 10615
```

PR curves are saved to `problem_1_ml/artifacts/pr_curves.png`

---

## Problem 2 — Production Log Processor API

### What it does
Refactors a memory-inefficient log processor and exposes it as an async
FastAPI endpoint that handles large log file uploads of any size.

### What was wrong with the legacy code

```python
# legacy — crashes on large files
data = f.readlines()  # loads entire 50GB file into RAM → OOM
```

### How it was fixed

```python
# refactored — streams one line at a time
def _read_lines(self):
    with open(self.path, "r") as f:
        for line in f:       # lazy iterator — O(1) memory
            yield line.strip()
```

| | Legacy | Refactored |
|-|--------|------------|
| Time complexity | O(n) | O(n) |
| Space complexity | O(n) — full file in RAM | O(k) — flagged records only |

### Run it
```bash
cd problem_2_api
uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000/docs** and upload `sample_logs.txt` to the
`POST /analyze-logs` endpoint.

### Expected response
```json
{
  "total_flagged": 4,
  "flagged_transactions": [
    { "user": "user_002", "amount": 15000.0, "status": "flagged" },
    { "user": "user_005", "amount": 25000.0, "status": "flagged" },
    { "user": "user_007", "amount": 10001.0, "status": "flagged" },
    { "user": "user_009", "amount": 50000.0, "status": "flagged" }
  ]
}
```

---

## Problem 3 — Enterprise HR Policy RAG Assistant

### What it does
Answers employee questions about HR policies using a RAG pipeline.
Retrieves relevant policy sections from ChromaDB and generates accurate
answers using Groq LLaMA 3 — grounded only in the policy document.

### Architecture
```
HR Policy Document
↓
Header-aware chunking (one section per chunk)
↓
HuggingFace Embeddings (all-MiniLM-L6-v2)
↓
ChromaDB (local vector store)
↓
Similarity search + confidence check
↓
Groq LLaMA 3.3 70B (temperature=0)
↓
Answer
```
### Key decisions
- **Header-aware chunking** instead of fixed-size — each policy section
  stays intact so the retriever never mixes unrelated content together.
  Fixed-size chunking is the root cause of most RAG hallucinations.
- **Confidence guardrail** — checks similarity score before hitting the LLM.
  Returns a fallback message if no relevant chunk was found.
- **temperature=0** on the LLM — gives deterministic answers for policy questions.
- **System prompt guardrail** — explicitly tells the LLM to answer only
  from the retrieved context, not from its own training data.

### Run it

As a CLI:
```bash
cd problem_3_rag
python rag_pipeline.py
```

As an API:
```bash
uvicorn rag_pipeline:app --reload --port 8001
```

Open **http://localhost:8001/docs** and use the `POST /ask` endpoint.

### Example

```json
// Request
{ "question": "How many days of maternity leave am I entitled to?" }

// Response
{
  "question": "How many days of maternity leave am I entitled to?",
  "answer": "If you have completed at least 6 months of continuous service,
  you are entitled to 182 days (26 weeks) of paid maternity leave. If you
  have less than 6 months of service, you are entitled to 12 weeks of
  unpaid maternity leave."
}
```

---

## Running with Docker

Make sure Docker Desktop is running, then from the root folder:

```bash
# build and start both services
docker-compose up --build

# run in background
docker-compose up --build -d

# stop everything
docker-compose down
```

| Service | URL | Docs |
|---------|-----|------|
| Log Processor API | http://localhost:8000 | http://localhost:8000/docs |
| HR RAG Assistant | http://localhost:8001 | http://localhost:8001/docs |

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | ✅ Yes | Free at [console.groq.com](https://console.groq.com) |
| `LOG_LEVEL` | No | INFO / DEBUG (default: INFO) |
| `API_HOST` | No | default: 0.0.0.0 |
| `API_PORT` | No | default: 8000 |

---

## Troubleshooting

**`ModuleNotFoundError`** — activate the environment first: `conda activate aiml`

**`GROQ_API_KEY not set`** — copy `.env.example` to `.env` and add your key

**`Port already in use`** — kill the existing process or change the port

**ChromaDB errors on first run** — normal, it creates `chroma_db/` on first
run, just re-run and it will load the existing DB

**Docker: permission denied** — run with `sudo` on Linux or check Docker
Desktop is running on Windows

---

## Production Debugging — RAG Hallucination

> **Scenario:** The RAG system hallucinates when a user asks about
> "Maternity Leave" — the retriever fetches chunks about "Sick Leave"
> instead, causing the LLM to answer confidently but incorrectly.

### Step 1 — Diagnose what the retriever is actually returning

Before fixing anything, check what chunks are actually being retrieved:

```python
docs = retriever.get_relevant_documents("maternity leave policy")
for i, doc in enumerate(docs):
    print(f"[Chunk {i}] Content: {doc.page_content[:200]}")
```

If Sick Leave chunks are ranking above Maternity Leave chunks, it's a
chunking or embedding problem — not an LLM problem.

### Step 2 — Fix chunking strategy

Switch from fixed-size to header-aware chunking so each policy section
stays self-contained:

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("##", "section")],
    strip_headers=False,
)
chunks = splitter.split_text(policy_text)
```

### Step 3 — Check embedding similarity

If "maternity" and "sick" are too close in embedding space:

```python
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")
q    = model.encode("maternity leave")
sick = model.encode("sick leave")
print(util.cos_sim(q, sick))  # if > 0.85, embeddings too similar
```

Fix: switch to `BAAI/bge-base-en-v1.5` which is more domain-aware.

### Step 4 — Add a confidence guardrail

```python
def check_confidence(vectorstore, query, threshold=1.5):
    results = vectorstore.similarity_search_with_score(query, k=1)
    _, score = results[0]
    # L2 distance — lower means more similar
    if score > threshold:
        return "I couldn't find that in the HR policy. Please contact HR directly."
```

### Step 5 — Add a re-ranker

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
scores = reranker.predict([(query, doc.page_content) for doc in retrieved_docs])
best_doc = sorted(
    zip(retrieved_docs, scores), key=lambda x: x[1], reverse=True
)[0][0]
```

### Summary

| Problem | Fix |
|---------|-----|
| Wrong chunks retrieved | Header-aware chunking |
| Embeddings too similar | Upgrade to BAAI/bge-base-en-v1.5 |
| Low confidence retrieval | Similarity threshold guardrail |
| Wrong chunk ranking | Cross-encoder re-ranker |
| LLM still hallucinating | Prompt: "Answer ONLY from the context below" |

---

## Video Walkthrough

📹 Link: *(https://youtu.be/0XGv1gFpM7s)*

---

## Author

**Anoop** — AI Engineer  
[GitHub](https://github.com/Anoop-2752) · [Portfolio](https://anoop-portfolio-7w1u.vercel.app)

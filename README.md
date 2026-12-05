# RAG Q&A Bot

A document question-answering system that lets you upload PDFs, text, and markdown files into a persistent storage backend.
Ask questions in natural language through a Streamlit chat interface and receive grounded answers with inline citations.
Rigorously evaluated and benchmarked with a custom retrieval evaluation test harness using bootstrap statistical confidence intervals.

[![CI](https://github.com/mauryanaik/rag-document-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/mauryanaik/rag-document-qa/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/downloads/)

![App screenshot](docs/screenshot.png)

*Upload documents, ask questions, and get answers with citations and source passages.*

## Features

- **Multi-Format Ingestion**: Upload and parse `.pdf`, `.txt`, and `.md` files up to 20 MB with automatic deduplication via SHA-256.
- **Default Pipeline**: The default configuration is fixed 1000-character chunks with hybrid search (BM25 + embeddings fused with Reciprocal Rank Fusion), followed by the cross-encoder reranker, which can be switched off per request or with USE_RERANK in src/config.py. Dense search uses `BAAI/bge-small-en-v1.5` with Qdrant vector database, sparse search uses `BM25Okapi`, reranking uses `cross-encoder/ms-marco-MiniLM-L-6-v2`, and SQLite serves as the source of truth.
- **Grounded Answers with Citations**: Answers are strictly generated from retrieved document chunks using Gemini (`gemini-3.1-flash-lite`, with automatic fallback to `gemini-3.5-flash` and `gemini-3.7-flash`), complete with inline citations like `[1]` and source character offsets.
- **REST API & Web UI**: FastAPI backend with asynchronous file management and query endpoints, paired with an interactive Streamlit frontend with document filtering and live chat history.
- **Empirical Evaluation Suite**: Comprehensive test harness with 61 gold questions on lecture slides plus a 52-question held-out set on research papers, automated question generation, Hit@k, MRR metrics, and 95% bootstrap confidence intervals.

## Results at a glance

At the 0.50 relevance overlap threshold (5,000 bootstrap resamples, seed 0):

| Corpus | Dense MRR | Hybrid MRR | Paired Difference (hybrid - dense) | 95% Bootstrap CI |
|---|---|---|---|---|
| Lecture slides (61 questions) | 0.740 | 0.859 | +0.119 | [+0.057, +0.185] |
| Held-out papers (52 questions) | 0.438 | 0.607 | +0.169 | [+0.086, +0.253] |

- **Reranker on lecture slides**: At threshold 0.50, cross-encoder reranking changed fixed-chunk MRR from 0.859 to 0.791 on hybrid search (-0.068, 95% CI [-0.132, -0.008]) and from 0.740 to 0.790 on dense search (+0.051, 95% CI [-0.016, +0.112], not significant), with effects varying by threshold.
- **Reranker on held-out papers**: At threshold 0.50 on the 52 held-out questions, cross-encoder reranking improved hybrid MRR from 0.607 to 0.762 (+0.155, 95% CI [+0.067, +0.250]), showing that reranker benefit depends on document type.

Both test sets are small (61 and 52 questions) and use LLM-written questions that tend to share phrasing with the source passages, which favours keyword matching.

## Quick start

```bash
git clone https://github.com/mauryanaik/rag-document-qa.git
cd rag-document-qa
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your GEMINI_API_KEY to .env
```

Start the FastAPI backend in one terminal:

```bash
./.venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Start the Streamlit frontend in a second terminal:

```bash
./.venv/bin/streamlit run src/app.py
```

Open the web app at `http://localhost:8501` and the API docs at `http://127.0.0.1:8000/docs`.

## Architecture

The default configuration is fixed 1000-character chunks with hybrid search (BM25 + embeddings fused with Reciprocal Rank Fusion), followed by the cross-encoder reranker, which can be switched off per request or with USE_RERANK in src/config.py. Dense candidates are retrieved from a Qdrant vector database, while SQLite acts as the persistent source of truth and BM25 sparse search runs in-process. Answer generation tries the Gemini models first and then Groq models.

```mermaid
flowchart TD
    subgraph Frontend["Streamlit Frontend (src/app.py)"]
        UI["Web UI (Uploads, Chat, Filter)"]
    end

    subgraph Backend["FastAPI Backend (src/api.py)"]
        API["REST Endpoints (/documents, /ask, /health)"]
    end

    subgraph Ingestion["Document Ingestion Pipeline"]
        Upload["File Upload (.pdf, .txt, .md)"] --> Extract["Text Extraction (src/loader.py)"]
        Extract --> Chunk["Fixed Chunking (1000 chars, 200 overlap)"]
        Chunk --> Embed["Dense Embeddings (BAAI/bge-small-en-v1.5)"]
        Embed --> Store[("SQLite Source of Truth (src/store.py)")]
        Embed --> Qdrant[("Qdrant Vector DB (chunks)")]
    end

    subgraph Query["Retrieval & Generation Pipeline"]
        Question["User Question"] --> Dense["Dense: Top 50 (Qdrant)"]
        Question --> BM25["BM25: Top 50 (in-process)"]
        Qdrant -.-> Dense
        Store -.-> BM25
        Dense --> RRF["RRF Fusion (k=60)"]
        BM25 --> RRF
        RRF --> Top20["Top 20 Fused Candidates"]
        Top20 --> Rerank["Optional Cross-Encoder Rerank"]
        Rerank --> Top5["Top 5 Ranked Chunks"]
        Top5 --> Gemini["Gemini LLM (generate with citations)"]
        Gemini --> Response["Answer with Citations & Sources"]
    end

    UI <-->|"HTTP Requests"| API
    API --> Ingestion
    API --> Query
```

## Evaluation

### Methodology

The retrieval pipeline was evaluated on a corpus of 9 NLP course PDFs (mostly lecture slides) using a frozen ground-truth set of 61 questions (`eval/golden.jsonl`). Each question is tied to a 700-character gold passage identified by document name and character span (`start` to `end`), allowing evaluation labels to survive arbitrary chunking strategy modifications.

Questions were initially drafted by an LLM based on extracted passages, followed by automated and manual filtering to remove unanswerable or ambiguous prompts. A retrieved chunk is deemed relevant if it overlaps the gold passage by at least 50% of the shorter span:

$$\text{Overlap Ratio} = \frac{\min(\text{chunk}_{\text{end}}, \text{gold}_{\text{end}}) - \max(\text{chunk}_{\text{start}}, \text{gold}_{\text{start}})}{\min(\text{chunk}_{\text{length}}, \text{gold}_{\text{length}})} \ge 0.5$$

Evaluated metrics are **Hit@k** ($k \in \{1, 3, 5, 10\}$) and **Mean Reciprocal Rank (MRR)**. Confidence intervals (95%) and paired differences were computed using 5,000 bootstrap resamples (seed 0) across questions.

### Results

**MRR on 61 Questions:**

| Configuration | MRR | 95% Bootstrap CI |
|---|---|---|
| Fixed 1000-char chunks | 0.740 | [0.653, 0.820] |
| Fixed + Reranker | 0.790 | [0.710, 0.866] |
| Semantic chunking (percentile 90) | 0.648 | [0.556, 0.740] |
| Semantic + Reranker | 0.750 | [0.664, 0.832] |

**Paired Differences in MRR:**

| Comparison | Paired Difference in MRR | 95% Bootstrap CI | Significance |
|---|---|---|---|
| Reranker on fixed chunks | +0.051 | [-0.015, +0.118] | Not significant |
| Reranker on semantic chunks | +0.101 | [+0.021, +0.182] | Significant |
| Fixed vs. semantic without reranker | +0.091 | [-0.016, +0.204] | Not significant |
| Fixed+rerank vs. semantic+rerank | +0.041 | [-0.051, +0.136] | Not significant |

**Hybrid search (fixed 1000-char chunks, 61 questions):**

| Configuration | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR | ms per query |
|---|---|---|---|---|---|---|
| dense | 0.590 | 0.869 | 0.934 | 0.984 | 0.740 | 19.2 |
| hybrid | 0.770 | 0.934 | 0.967 | 1.000 | 0.859 | 16.0 |
| dense + rerank | 0.672 | 0.934 | 0.984 | 0.984 | 0.790 | 304.5 |
| hybrid + rerank | 0.672 | 0.934 | 0.967 | 1.000 | 0.791 | 281.4 |

**Paired Differences in MRR (Hybrid):**

| Comparison | Paired Difference in MRR | 95% Bootstrap CI | Significance |
|---|---|---|---|
| hybrid - dense | +0.119 | [+0.056, +0.186] | significant |
| hybrid+rerank - dense+rerank | +0.001 | [-0.002, +0.005] | not significant |
| dense+rerank - dense | +0.051 | [-0.016, +0.119] | not significant |
| hybrid+rerank - dense | +0.052 | [-0.016, +0.118] | not significant |

The hybrid-vs-dense comparison was planned in advance with fixed settings (RRF constant 60, pool 50, no tuning). The other comparisons are exploratory because many configurations were compared on the same 61 questions. Hybrid search was subsequently confirmed on held-out documents (see Confirmation on held-out documents).

### Latency and Conclusions

- **Latency**: About 15 ms per query without the reranker and about 275–350 ms with the cross-encoder reranker enabled.
- **Conclusions**:
  1. On the lecture-slide corpus the reranker helped most when chunks were noisy (yielding a statistically significant +0.101 MRR improvement on semantic chunks); under hybrid search on the slides it was neutral or negative depending on the relevance threshold (see Sensitivity to the relevance threshold); on the held-out research papers it added a significant gain under hybrid search at all three thresholds (see Confirmation on held-out documents); therefore its benefit depends on the document type, and enabling it by default is a judgment call based on the secondary, post-hoc finding.
  2. Semantic chunking gave no measurable improvement on this corpus compared to standard fixed-size chunking.
  3. The default configuration is fixed 1000-character chunks with hybrid search (BM25 + embeddings fused with Reciprocal Rank Fusion), followed by the cross-encoder reranker, which can be switched off per request or with USE_RERANK in src/config.py.

### Backend parity check

The application's retrieval path (Qdrant vector database for dense candidates, in-process BM25, Reciprocal Rank Fusion, SQLite as the source of truth) was run on the same 61 golden questions as the evaluation code and reproduced its results exactly (0 of 61 questions had a different first-relevant rank, for both dense and hybrid retrieval at relevance threshold 0.50).

| Configuration | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|---|
| Dense | 0.590 | 0.869 | 0.934 | 0.984 | 0.740 |
| Hybrid | 0.770 | 0.934 | 0.967 | 1.000 | 0.859 |

### Sensitivity to the relevance threshold

**Hit@1 and MRR across Relevance Thresholds (61 Questions):**

| Threshold | Configuration | Hit@1 | MRR |
|---|---|---|---|
| 0.25 | dense | 0.689 | 0.805 |
| 0.25 | hybrid | 0.820 | 0.889 |
| 0.25 | dense_rerank | 0.820 | 0.884 |
| 0.25 | hybrid_rerank | 0.820 | 0.886 |
| 0.50 | dense | 0.590 | 0.740 |
| 0.50 | hybrid | 0.770 | 0.859 |
| 0.50 | dense_rerank | 0.672 | 0.790 |
| 0.50 | hybrid_rerank | 0.672 | 0.791 |
| 0.75 | dense | 0.508 | 0.643 |
| 0.75 | hybrid | 0.656 | 0.743 |
| 0.75 | dense_rerank | 0.525 | 0.656 |
| 0.75 | hybrid_rerank | 0.525 | 0.657 |

**Paired Differences in Reciprocal Rank (5,000 bootstrap resamples, seed 0):**

| Threshold | Comparison | Paired Difference in MRR | 95% Bootstrap CI | Verdict |
|---|---|---|---|---|
| 0.25 | hybrid - dense | +0.083 | [+0.025, +0.144] | REAL |
| 0.25 | hybrid_rerank - hybrid | -0.003 | [-0.051, +0.041] | not significant |
| 0.25 | dense_rerank - dense | +0.079 | [+0.014, +0.143] | REAL |
| 0.50 | hybrid - dense | +0.119 | [+0.057, +0.185] | REAL |
| 0.50 | hybrid_rerank - hybrid | -0.068 | [-0.132, -0.008] | REAL |
| 0.50 | dense_rerank - dense | +0.051 | [-0.016, +0.112] | not significant |
| 0.75 | hybrid - dense | +0.100 | [+0.047, +0.161] | REAL |
| 0.75 | hybrid_rerank - hybrid | -0.086 | [-0.147, -0.028] | REAL |
| 0.75 | dense_rerank - dense | +0.013 | [-0.048, +0.072] | not significant |

Hybrid beat dense at every threshold; the reranker's effect on the lecture slides depended on the threshold (it helped dense retrieval only under lenient scoring and was neutral or negative on hybrid); at threshold 0.50, of the 12 questions where reranking lowered the rank under hybrid search, 8 had a top chunk partially overlapping the gold window (below the 50% line), 3 were from the same document without overlap, 1 was from a different document with duplicated content, so part of the loss is a labelling effect that the analysis cannot fully separate from real reranker errors.

### Confirmation on held-out documents

Evaluated on 5 arXiv papers (sources in `eval_holdout/sources.txt`) across 52 questions generated and filtered by a script before any result was seen and not edited afterwards; the primary test (hybrid vs dense at threshold 0.50) was fixed in advance.

**Holdout Retrieval Metrics (52 Questions):**

| Threshold | Configuration | Hit@1 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|---|
| 0.25 | dense | 0.365 | 0.673 | 0.846 | 0.500 |
| 0.25 | hybrid | 0.519 | 0.808 | 0.962 | 0.656 |
| 0.25 | hybrid_rerank | 0.731 | 0.962 | 0.981 | 0.831 |
| 0.50 | dense | 0.308 | 0.615 | 0.750 | 0.438 |
| 0.50 | hybrid | 0.462 | 0.750 | 0.962 | 0.607 |
| 0.50 | hybrid_rerank | 0.635 | 0.942 | 0.981 | 0.762 |
| 0.75 | dense | 0.288 | 0.538 | 0.635 | 0.389 |
| 0.75 | hybrid | 0.423 | 0.654 | 0.827 | 0.538 |
| 0.75 | hybrid_rerank | 0.558 | 0.808 | 0.846 | 0.659 |

**Paired Differences in Reciprocal Rank (5,000 bootstrap resamples, seed 0):**

| Threshold | Comparison | Paired Difference in MRR | 95% Bootstrap CI | Verdict |
|---|---|---|---|---|
| 0.50 (PRIMARY TEST) | hybrid - dense [PRIMARY] | +0.169 | [+0.086, +0.253] | REAL |
| 0.50 | hybrid_rerank - hybrid | +0.155 | [+0.067, +0.250] | REAL |
| 0.25 (Secondary Test) | hybrid - dense [secondary] | +0.156 | [+0.070, +0.236] | REAL |
| 0.25 | hybrid_rerank - hybrid | +0.175 | [+0.089, +0.268] | REAL |
| 0.75 (Secondary Test) | hybrid - dense [secondary] | +0.149 | [+0.074, +0.225] | REAL |
| 0.75 | hybrid_rerank - hybrid | +0.121 | [+0.042, +0.205] | REAL |

The hybrid gain was confirmed and significant at all three thresholds; the reranker added a significant gain on these research papers at all three thresholds, in contrast to the lecture slides, so its value depends on the document type; the reranker finding is secondary and post-hoc, and enabling it by default is a judgment call.

### Caveats

Both test sets are small (61 and 52 questions); the holdout covers 5 papers from one field; questions were written by an LLM that saw each passage and tend to share wording with it, which favours keyword matching, so real-world gains from hybrid search may be smaller; the first test set was edited once after its first results (see above) and then frozen. Gold labels are 700-character windows of the source documents, and a retrieved chunk counts as relevant only if it overlaps that window by at least 50% of the shorter span, so a chunk that contains the answer but sits mostly outside the window can be scored as a miss. Some lecture PDFs also contain overlapping content, so a correct retrieval from a duplicate source can be scored as a miss. Results can therefore depend on this overlap threshold.

## Setup and Usage

### Prerequisites
- Python 3.12+ (developed and tested on 3.13)
- A Google Gemini API key

### 1. Environment Setup

Clone the repository and create a virtual environment:

```bash
git clone <repo-url>
cd rag-qa-bot

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configuration

Copy `.env.example` to `.env` and set your Gemini API key:

```bash
cp .env.example .env
```

Edit `.env`:
```ini
GEMINI_API_KEY=

# Optional: Groq API key used as a fallback provider after Gemini models
# GROQ_API_KEY=

# Optional: connect to an external Qdrant server. By default, Qdrant runs embedded with data in storage/qdrant
# QDRANT_URL=http://localhost:6333
```
`GROQ_API_KEY` is optional and used as a fallback provider; the bot works with only a Gemini key. `QDRANT_URL` is optional; by default Qdrant runs embedded with data in `storage/qdrant`. Setting `QDRANT_URL` connects to a standalone Qdrant server instead.

### 3. Running the Backend and Frontend

Start the FastAPI backend server first in one terminal:

```bash
./.venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000
```
- Interactive Swagger docs will be available at `http://127.0.0.1:8000/docs`.

Start the Streamlit frontend in a second terminal:

```bash
./.venv/bin/streamlit run src/app.py
```
- The web interface will open at `http://localhost:8501`.

### 4. Running the Tests

Execute unit and integration tests across the test suite:

```bash
./.venv/bin/pytest tests/ -v
```

### 5. Re-running the Evaluation Suite

You can reproduce all benchmark experiments and statistical significance calculations:

```bash
# Run baseline retrieval evaluation
python src/evaluate.py

# Run chunking comparisons across configurations
python src/run_experiments.py

# Run evaluation with cross-encoder reranker
python src/run_rerank.py

# Compute bootstrap confidence intervals and paired significance
python src/significance.py

# Run hybrid search evaluation
python src/run_hybrid.py

# Run threshold sensitivity analysis and near-miss breakdown
python src/sensitivity.py

# Run backend parity check
python src/parity_check.py

# Extract holdout passages from arXiv papers
python src/holdout_make_passages.py

# Generate and filter holdout golden questions (needs a Gemini key)
python src/holdout_generate_questions.py

# Run holdout evaluation across thresholds
python src/holdout_eval.py
```

Note that `data_holdout/` is not committed and can be re-downloaded from the URLs in `eval_holdout/sources.txt`.
The passage files are generated locally by the make_passages scripts and are not committed, and eval/golden.jsonl already contains the questions and gold character spans used by the evaluation, which also need the original documents to be supplied.

### 6. Running with Docker

Note: this Docker setup has only been validated for YAML syntax; it has not yet been built or run end to end.

Copy `.env.example` to `.env` and fill in the keys:

```bash
cp .env.example .env
```

Start the services with Docker Compose:

```bash
docker compose up --build
```

Then open `http://localhost:8501` for the app and `http://localhost:8000/docs` for the API.

> [!NOTE]
> The first start downloads the embedding and reranker models. The compose setup runs Qdrant as a separate server and that the evaluation corpus in `data/` is not included in the repository (the course PDFs are not redistributed), so the evaluation scripts need the corpus to be supplied.

## Project Structure

```
rag-qa-bot/
├── data/                         # Evaluation document corpus (course lecture PDFs, not committed)
├── data_holdout/                 # Held-out evaluation document corpus (5 arXiv research PDFs)
├── eval/                         # Evaluation data, questions, passages, and results
│   ├── golden.jsonl              # 61 frozen gold question-passage pairs for evaluation
│   ├── questions.jsonl           # Initial drafted question set
│   ├── questions_b.jsonl         # Second batch of questions (24 items; golden set is the merge of questions.jsonl and questions_b.jsonl)
│   ├── questions_b_52.jsonl      # Backup of questions_b.jsonl before nine questions were restored (15 items)
│   ├── questions_b_all.jsonl     # Backup of raw generated questions
│   ├── questions_b_flagged.jsonl # Flagged low-quality questions from automated filtering
│   ├── questions_b_prereview.jsonl # Pre-manual-review question checkpoint
│   ├── results.csv               # Benchmark metrics recorded across experiments
│   └── sensitivity_output.txt    # Sensitivity analysis log and near-miss diagnostic output
├── eval_holdout/                 # Held-out evaluation benchmark (5 arXiv papers, 52 questions)
│   ├── golden.jsonl              # 52 frozen gold question-passage pairs for holdout evaluation
│   ├── output.txt                # Benchmark metrics and paired difference bootstrap outputs
│   └── sources.txt               # Source arXiv PDF URLs
├── src/                          # Application and pipeline source code
│   ├── analyze_hybrid.py         # Rank analysis and paired differences for hybrid search
│   ├── answer.py                 # Prompt construction and question answering with citations
│   ├── api.py                    # FastAPI REST API backend endpoints
│   ├── app.py                    # Streamlit web application frontend
│   ├── ask.py                    # Standalone CLI Q&A interface
│   ├── build_golden.py           # Compiles golden.jsonl from passages and questions
│   ├── chunking.py               # Fixed-size character chunking with overlap
│   ├── config.py                 # Configuration constants (models, top-k, chunk sizes)
│   ├── evaluate.py               # Evaluation harness computing Hit@k and MRR
│   ├── filter_questions_b.py     # Heuristic rule-based question filtering
│   ├── generate_questions_b.py   # LLM-based synthetic evaluation question generator
│   ├── holdout_eval.py           # Holdout evaluation runner across thresholds
│   ├── holdout_generate_questions.py # Synthetic question generator for holdout papers
│   ├── holdout_make_passages.py  # Passage extractor for holdout evaluation papers
│   ├── hybrid.py                 # BM25 and Reciprocal Rank Fusion hybrid retriever
│   ├── llm.py                    # LLM client handling Gemini and Groq providers with fallback
│   ├── loader.py                 # Text extraction from PDF, TXT, and Markdown files
│   ├── make_passages.py          # Passage extractor for evaluation question creation
│   ├── make_passages_b.py        # Secondary passage extractor
│   ├── parity_check.py           # Parity verification between storage backend and evaluation
│   ├── reranker.py               # Cross-encoder reranker using ms-marco-MiniLM-L-6-v2
│   ├── retriever.py              # In-memory vector retriever with BAAI/bge-small-en-v1.5
│   ├── run_experiments.py        # Evaluation runner across different chunking strategies
│   ├── run_hybrid.py             # Evaluation runner for hybrid retrieval
│   ├── run_rerank.py             # Evaluation runner with reranker enabled
│   ├── semantic_chunking.py      # Semantic sentence-boundary chunking implementation
│   ├── sensitivity.py            # Relevance threshold sensitivity analysis runner
│   ├── significance.py           # Bootstrap confidence intervals and statistical testing
│   ├── store.py                  # Persistent SQLite + Qdrant document storage layer
│   └── test_gemini.py            # Gemini API connectivity test script
├── storage/                      # Persistent runtime database and uploads (git-ignored)
│   ├── app.db                    # SQLite database storing documents and chunks
│   ├── qdrant/                   # Local embedded Qdrant vector database storage
│   └── uploads/                  # Storage directory for uploaded user files
├── tests/                        # Automated test suite
│   ├── test_api.py               # FastAPI integration tests
│   ├── test_core.py              # Unit tests for chunking, loader, prompt, and relevance
│   └── test_hybrid.py            # Unit tests for hybrid retriever and RRF logic
├── .dockerignore                 # Docker build ignore rules
├── .env.example                  # Environment template containing GEMINI_API_KEY
├── .gitignore                    # Git ignore file
├── docker-compose.yml            # Docker Compose configuration (Qdrant, API, UI)
├── Dockerfile                    # Container image definition for FastAPI and Streamlit
├── LICENSE                       # MIT License
├── requirements-docker.txt       # Docker Python package dependencies
└── requirements.txt              # Python package dependencies
```

## Limitations

- **Embedded Qdrant Process Concurrency**: Embedded Qdrant allows one process at a time because embedded local storage mode locks its storage folder. For concurrent multi-process access, configure `QDRANT_URL` to point to a shared standalone Qdrant server.
- **No OCR Support**: Scanned or image-only PDFs are not supported as text extraction requires readable text streams.
- **Single-User Architecture**: Built for single-user local deployment; does not feature user authentication or multi-tenant authorization.
- **Privacy Notice**: The free tier of the Gemini API may use prompts to improve Google products; do not upload sensitive or confidential documents.
- **LLM Availability**: The external LLM service may be temporarily unavailable or rate-limited; in such cases, the system returns retrieved passages directly instead of a synthesized answer.
- **Fallback Models and Privacy**: Fallback models may produce answers of different quality, free tiers are rate limited, and the document text is sent to whichever provider answers.
- **Small evaluation sets**: metrics come from 61 questions on 9 lecture-slide documents and a held-out set of 52 questions on 5 arXiv papers; both are small, cover a limited range of domains and use LLM-written questions, so results may not transfer to other documents.

## Roadmap

- **OCR Integration**: Add optical character recognition (e.g., Tesseract or Surya) to process scanned and visual documents.
- **Local LLM Support**: Provide optional offline local LLM inference via Ollama (e.g., Llama 3 or Mistral).
- Evaluate on user-written questions (not LLM-generated) and on more domains.
- Choose reranking automatically by document type.
- Evaluate answer quality (faithfulness to the retrieved sources), not only retrieval.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.


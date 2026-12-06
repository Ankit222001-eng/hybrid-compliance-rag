# Hybrid Compliance RAG

A local hybrid Retrieval-Augmented Generation (RAG) CLI for answering compliance questions from PDF or text circulars. It combines BM25 and dense-vector retrieval, cross-encoder reranking, as-of-date filtering, amendment-aware context expansion, Ollama generation, and claim-level citation verification.

> The built-in `DEMO-*` documents are fictional examples and are not real regulations.

## Features

- Hybrid keyword and dense retrieval with reciprocal rank fusion
- Cross-encoder reranking
- Effective-date filtering with `--as-of`
- Supersession and amendment-aware document expansion
- PDF and TXT document support
- Citation validation and claim-level source-support verification
- Explicit refusal for unanswered questions
- Built-in retrieval and answer evaluation harness
- Persistent Chroma dense-vector database with automatic corpus invalidation
- Groq API support with local Ollama fallback

## Requirements

- Python 3.10+
- Ollama with `llama3.2` available locally
- Internet access on the first run to download the embedding and reranking models

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Choose a language-model provider:

- Groq: set `GROQ_API_KEY` in the environment or `.env` file.
- Ollama: leave `GROQ_API_KEY` empty and run `ollama pull llama3.2`.

A `.env.example` file documents supported environment settings. The application reads `.env` only when it is loaded by a process launcher or framework; for PowerShell, set variables explicitly:

```powershell
$env:GROQ_API_KEY = "your-key"
$env:GROQ_MODEL = "llama-3.3-70b-versatile"
```

Dense embeddings are stored in a persistent Chroma collection under `.cache/chroma/` and rebuilt automatically when chunk content or the embedding model changes.

## Use the Fictional Example

```powershell
python compliance_rag.py "How often is KYC updated for low-risk customers?"
python compliance_rag.py "How often is KYC updated for low-risk customers?" --as-of 2022-06-01
python compliance_rag.py "What is the penalty for late KYC updates?" --as-of 2024-06-01
```

## Use Your Documents

Create a `docs` directory in the project root:

```text
docs/
  manifest.json
  circular-1.pdf
  circular-2.txt
```

Example `docs/manifest.json`:

```json
[
  {
    "id": "C1",
    "file": "circular-1.pdf",
    "effective": "2021-04-01",
    "supersedes": [],
    "amends": []
  },
  {
    "id": "C2",
    "file": "circular-2.txt",
    "effective": "2023-01-01",
    "supersedes": [],
    "amends": ["C1"]
  }
]
```

Do not commit private or sensitive source documents. The `docs/` directory is excluded by `.gitignore` by default.

## Included RBI Corpus

The workspace can include 32 official RBI source documents covering KYC, AML, customer due diligence, periodic KYC updation, money-mule controls, fraud-risk management, and related compliance topics. The files are stored in `docs/rbi_corpus/`, with provenance and effective dates in `docs/manifest.json`.

The corpus contains 730 text chunks and has a cacheable `(730, 384)` dense-vector index. Source URLs and circular identifiers are retained in the manifest for traceability.

## Evaluate

```powershell
python evaluate.py
python evaluate.py my-questions.json
```

Custom questions use this format:

```json
[
  {
    "q": "How often is KYC updated for low-risk customers?",
    "as_of": "2024-06-01",
    "gold": ["DEMO-1#1.1", "DEMO-2#1.1"],
    "expect": "eight"
  }
]
```

## Citation Verification

Every answer claim must include a retrieved chunk citation. Verification then asks the local LLM whether each cited claim is supported by only the cited source text. Missing citations, unknown IDs, unsupported claims, and verification failures are withheld rather than presented as answers.

Like all LLM-based judgment, support verification is probabilistic. High-stakes compliance decisions should include deterministic source review and human approval. Retrieval returns only documents effective on the requested `--as-of` date, and strict verification withholds missing or unknown citations.

## Run the Streamlit App

```powershell
streamlit run app.py
```

For Streamlit Community Cloud, set these secrets in the app dashboard:

```toml
GROQ_API_KEY = "your-groq-api-key"
GROQ_MODEL = "openai/gpt-oss-20b"
```

The public deployment includes the extracted RBI text corpus and manifest. Official PDF source links remain in the manifest.

## License

Add a license before making the repository public.

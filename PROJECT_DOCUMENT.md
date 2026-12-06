# Hybrid RBI Compliance RAG

## 1. Project Overview

This project is a hybrid Retrieval-Augmented Generation (RAG) system for answering RBI compliance questions. It retrieves source passages from a local corpus of RBI circulars and amendments, applies document-effective-date filtering, reranks relevant passages, sends a source-grounded prompt to a language model, and verifies that the response contains valid retrieved citations.

The implementation supports both a command-line interface and a Streamlit web interface. Groq is preferred when configured; local Ollama is used as a fallback.

## 2. Goals

- Retrieve RBI compliance information using both keyword and semantic search.
- Prevent sources that were not effective on the requested date from influencing answers.
- Preserve citation traceability for every factual claim.
- Detect unsupported, missing, and invented citations.
- Provide an interactive interface for compliance teams and developers.
- Evaluate context recall, context precision, temporal correctness, answer accuracy, faithfulness, and withholding behavior.

## 3. Corpus

The project contains 32 extracted RBI text documents from official RBI sources. The corpus covers topics including:

- KYC and periodic KYC updation
- Virtual-currency customer due diligence
- Money-mule controls and debit holds
- Fraud-risk management
- Minor deposit accounts
- Domestic money transfer
- V-CIP and digital/electronic KYC
- 2025 and 2026 KYC amendments

The corpus manifest is `docs/manifest.json`. Extracted text is stored under `docs/rbi_corpus/`. Official source URLs and PDF URLs are retained in the manifest, while PDF archives and the private `.env` file are excluded from GitHub.

## 4. Technical Workflow

### 4.1 Document Loading

1. Load the document manifest.
2. Validate unique document IDs.
3. Validate effective dates.
4. Validate amendment references.
5. Load extracted TXT or PDF text.

### 4.2 Chunking

The chunking process:

- Splits text around numbered clauses.
- Uses a maximum 250-word window.
- Uses a 40-word overlap.
- Assigns citation IDs in the form `RBI-DOCUMENT-ID#CHUNK.PART`.

### 4.3 Temporal Filtering

Only documents whose effective date is earlier than or equal to `--as-of` are considered. Documents declared superseded by another effective document are removed.

Amendment relationships are handled by linking amendment documents to their amended source documents. This supports amendment-aware retrieval but does not automatically prove that every old clause remains relevant.

### 4.4 Hybrid Retrieval

The retrieval pipeline combines:

1. **BM25 sparse retrieval**
   - Exact keyword and phrase matching.
   - Strong for circular numbers, regulation names, and repeated legal terms.

2. **Chroma dense retrieval**
   - Stores 730 embedded chunks.
   - Uses cosine similarity.
   - Uses the `BAAI/bge-small-en-v1.5` embedding model.
   - Applies document metadata filtering.

3. **Reciprocal Rank Fusion**
   - Combines sparse and dense rankings.
   - Uses the rank formula `1 / (60 + rank + 1)`.

4. **Cross-encoder reranking**
   - Uses `BAAI/bge-reranker-base`.
   - Produces the final highest-relevance passages.

5. **Amendment graph expansion**
   - Includes linked amendment chunks one hop from the reranked results.

### 4.5 Generation

The answer prompt includes:

- The selected as-of date.
- A statement that later amendments override amended text.
- The allowed citation IDs.
- Retrieved source text.
- The original question.
- A refusal instruction for unanswered questions.

Groq is used when `GROQ_API_KEY` is configured. Otherwise, the system falls back to local Ollama.

### 4.6 Citation Verification

Before returning an answer, the system:

- Splits the answer into claims.
- Extracts citation IDs.
- Rejects missing or unknown citations.
- Sends the cited claim and only the cited source text to the language model.
- Rejects claims judged unsupported.
- Retries malformed citation responses once.

The verifier is probabilistic. A `YES` verdict does not replace legal or compliance review.

## 5. Chroma Vector Database

Chroma provides persistent dense-vector storage at `.cache/chroma/`.

It stores:

- Chunk ID
- Chunk text
- Document ID
- Effective date
- Amendment metadata
- Dense embedding

The collection is automatically rebuilt when the corpus fingerprint or embedding model changes. A fresh test indexed all 730 chunks successfully, and a second Retriever reused the same collection.

## 6. Interfaces

### 6.1 CLI One-shot Mode

```powershell
python compliance_rag.py "What is periodic updation of KYC?" --as-of 2025-06-12
```

### 6.2 Interactive Mode

```powershell
python compliance_rag.py
```

The session remains open until `exit`, `quit`, `q`, `Ctrl+C`, or EOF.

### 6.3 Streamlit Interface

The app provides:

- A question text field.
- An effective-date selector.
- A cited answer.
- Retrieved evidence panels.
- Source chunk text and amendment metadata.

Local URL: `http://127.0.0.1:8501`

## 7. Evaluation Method

The `rbi_questions.json` suite contains 10 RBI compliance questions with:

- An as-of date.
- Gold chunk IDs.
- A minimum expected answer term.

Metrics:

- **Context Recall**: proportion of required gold chunks retrieved.
- **Context Precision**: proportion of retrieved chunks that belong to the gold set.
- **Temporal Correctness**: whether every retrieved document was effective on the requested date.
- **Answer Accuracy**: whether an answer was not withheld and contains the expected text.
- **Faithfulness**: whether each supported answer claim is verified against cited sources.
- **Refusal Accuracy**: whether unanswered questions receive the exact refusal.
- **Withheld Rate**: proportion of questions withheld for safety or verification reasons.

Run the suite:

```powershell
python evaluate.py rbi_questions.json
```

## 8. Measured Evaluation Results

Environment: 32 RBI documents, 730 chunks, Chroma persistent index, Groq generation with bounded retries.

| Metric | Result |
|---|---:|
| Context Recall | 0.700 |
| Context Precision | 0.138 |
| Temporal Correctness | 1.000 |
| Answer Accuracy | 0.400 |
| Faithfulness | 0.750 |
| Refusal Accuracy | N/A |
| Withheld Rate | 0.600 |

The suite had 10 questions. Six answers were withheld or unavailable, and four were judged answer-accurate.

## 9. Representative Accepted Answers

- Periodic KYC records may be carried out at any branch of the regulated entity with which the customer maintains an account.
- Aadhaar OTP-based e-KYC and V-CIP are permitted for KYC updation and periodic KYC updation.
- V-CIP is an alternate method of Customer Due Diligence through a live, secure, informed audiovisual interaction.
- A debit hold may be removed on the 31st day after enhanced due diligence if the bank is satisfied, or otherwise continued.

## 10. Advantages

- Combines exact keyword matching with semantic retrieval.
- Uses a reranker to improve top-k relevance.
- Prevents future documents from answering historical questions.
- Maintains amendment and supersession relationships.
- Stores embeddings persistently in Chroma.
- Verifies that citations belong to retrieved chunks.
- Supports Groq and Ollama providers.
- Includes CLI, interactive, Streamlit, unit, and evaluation interfaces.
- Retains RBI source URLs and circular IDs for traceability.

## 11. Limitations

- The corpus is not yet a complete RBI compliance library.
- Chunking is largely generic and may split detailed legal clauses inaccurately.
- Amendment handling is currently one-hop and does not resolve every historical amendment chain.
- Citation verification uses another LLM call and remains probabilistic.
- The faithfulness judge may disagree with valid answers.
- Groq rate limits can reduce answer and judge availability.
- Context precision is low in the current 10-question suite.
- The 730-chunk corpus is small enough for local cosine search but should be expanded before production use.
- PDF extraction quality varies for scanned or poorly formatted documents.
- `as_of` filtering is based on document effective dates, not every paragraph's specific commencement date.
- The system should not be used for legal decisions without human review.

## 12. Failure Modes Observed

- Provider `429` and temporary availability errors resulted in withheld answers.
- Valid answers were sometimes withheld by the support verifier.
- The verifier could fail if a model included uncited summary text or explanatory fragments.
- Relevant documents could be retrieved without containing the exact gold chunk.
- A broad question could retrieve multiple KYC passages with low ranking precision.

## 13. Recommended Improvements

1. Add stronger chunk metadata: section, paragraph, title, circular number, publication date, effective date, and regulator entity.
2. Replace generic chunk splitting with clause-aware legal parsing.
3. Add a separate 2025 KYC 2025 master direction and 2016 master-direction base documents.
4. Expand evaluation to at least 50 questions spanning all major RBI topics.
5. Add deterministic rules for numeric and date questions.
6. Use a structured citation format such as `[{cid}]` with a JSON citation parser.
7. Cache generated answers and faithfulness verdicts.
8. Add telemetry for retrieval latency, provider latency, 429 rates, and withheld reasons.
9. Replace LLM faithfulness judgment with a second supporting model only as an optional layer.
10. Add human legal review and disclaimer workflows for production use.

## 14. Security and Deployment

- Groq API keys remain in environment variables or Streamlit secrets.
- `.env`, PDF archives, virtual environments, caches, and local database files are excluded from GitHub.
- Public deployment uses extracted RBI text and a manifest containing official source URLs.
- Community Cloud should configure `GROQ_API_KEY` and `GROQ_MODEL` as secrets.

## 15. Run Instructions

Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

CLI:

```powershell
python compliance_rag.py
```

Streamlit:

```powershell
streamlit run app.py
```

Evaluation:

```powershell
python evaluate.py rbi_questions.json
```

## 16. Conclusion

The project is a functioning small-production prototype for hybrid RBI compliance retrieval. Its strongest features are temporal filtering, hybrid retrieval, persistent Chroma indexing, and citation withholding. Its primary remaining weaknesses are corpus completeness, retrieval precision, provider availability, and probabilistic claim verification.

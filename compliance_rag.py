"""Compliance copilot starter: hybrid retrieval + date/amendment awareness + citations.

Setup:
    pip install rank-bm25 sentence-transformers pypdf requests numpy
    Install Ollama (https://ollama.com), then: ollama pull llama3.2

Run:
    python compliance_rag.py "How often is KYC updated for low-risk customers?"
    python compliance_rag.py "Same question" --as-of 2022-06-01

Your own documents: put PDF/TXT files in ./docs with a ./docs/manifest.json:
    [{"id": "C1", "file": "c1.pdf", "effective": "2021-04-01",
      "supersedes": [], "amends": []}]
Without that folder, FICTIONAL sample circulars are used.
"""
import argparse
import hashlib
import json
import os
import re
import time
from datetime import date
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

load_dotenv()

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
LLM_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ".cache/chroma"))
REFUSAL = "I could not find this in the provided circulars."

# Invented for testing. These are NOT real regulations.
SAMPLE = [
    {"id": "DEMO-1", "effective": "2020-01-01", "supersedes": [], "amends": [],
     "text": "1. KYC records of low-risk customers shall be updated every ten years.\n"
             "2. KYC records of high-risk customers shall be updated every two years."},
    {"id": "DEMO-2", "effective": "2023-01-01", "supersedes": [], "amends": ["DEMO-1"],
     "text": "1. Clause 1 of DEMO-1 is amended: low-risk customer KYC shall be "
             "updated every eight years."},
]


def load_docs(folder="docs"):
    manifest = Path(folder) / "manifest.json"
    if not manifest.exists():
        print("[using fictional sample circulars]")
        return SAMPLE
    docs = json.loads(manifest.read_text(encoding="utf-8"))
    ids = [d["id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("manifest contains duplicate document IDs")

    known = set(ids)
    for d in docs:
        required = {"id", "file", "effective", "amends"}
        missing = required - d.keys()
        if missing:
            raise ValueError(f"manifest entry missing fields: {sorted(missing)}")
        date.fromisoformat(d["effective"])
        unknown_amendments = set(d.get("amends", [])) - known
        if unknown_amendments:
            raise ValueError(
                f"{d['id']} references unknown amendment IDs: {sorted(unknown_amendments)}"
            )
        path = Path(folder) / d["file"]
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            d["text"] = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        else:
            d["text"] = path.read_text(encoding="utf-8")
    return docs


def chunk(doc, max_words=250, overlap=40):
    """Split at numbered clauses; window any clause that is too long."""
    parts = re.split(r"\n(?=\s*\d+(?:\.\d+)*[.)]\s)", doc["text"])
    out = []
    for n, part in enumerate(p.strip() for p in parts if p.strip()):
        words = part.split()
        for i in range(0, len(words), max_words - overlap):
            out.append({
                "cid": f"{doc['id']}#{n + 1}.{i // (max_words - overlap) + 1}",
                "doc": doc["id"],
                "effective": doc["effective"],
                "amends": doc.get("amends", []),
                "text": " ".join(words[i:i + max_words]),
            })
            if i + max_words >= len(words):
                break
    return out


def active_docs(docs, as_of):
    """Documents in force on a date. 'supersedes' removes the old one entirely;
    'amends' keeps both, because only part of the old one changed."""
    live = [d for d in docs if date.fromisoformat(d["effective"]) <= as_of]
    dead = {old for d in live for old in d.get("supersedes", [])}
    return {d["id"] for d in live} - dead


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self, chunks, chroma_dir=CHROMA_DIR):
        import chromadb
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.chunks = chunks
        self.index_by_cid = {c["cid"]: i for i, c in enumerate(chunks)}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)

        Path(chroma_dir).mkdir(parents=True, exist_ok=True)
        self.chroma = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = self.chroma.get_or_create_collection(
            name="rbi_hybrid_chunks",
            metadata={"hnsw:space": "cosine"},
        )
        self._build_index()

    def _index_fingerprint(self):
        payload = json.dumps(
            [{"cid": c["cid"], "text": c["text"]} for c in self.chunks],
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(payload + EMBED_MODEL.encode("utf-8")).hexdigest()

    def _build_index(self):
        fingerprint = self._index_fingerprint()
        stored = self.collection.metadata or {}
        if stored.get("fingerprint") == fingerprint and self.collection.count() == len(self.chunks):
            return

        if self.collection.count():
            self.chroma.delete_collection("rbi_hybrid_chunks")
        self.collection = self.chroma.get_or_create_collection(
            name="rbi_hybrid_chunks",
            metadata={"hnsw:space": "cosine", "fingerprint": fingerprint},
        )

        vectors = self.embedder.encode(
            [c["text"] for c in self.chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.collection.add(
            ids=[c["cid"] for c in self.chunks],
            embeddings=vectors.tolist(),
            documents=[c["text"] for c in self.chunks],
            metadatas=[{
                "doc": c["doc"],
                "effective": c["effective"],
                "amends": json.dumps(c.get("amends", [])),
            } for c in self.chunks],
        )

    def search(self, query, allowed, k=5, pool=20):
        ids = [i for i, c in enumerate(self.chunks) if c["doc"] in allowed]
        if not ids:
            return []
        sparse = self.bm25.get_scores(tokenize(query))
        query_vector = self.embedder.encode(query, normalize_embeddings=True)
        dense_result = self.collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=min(pool, len(ids)),
            where={"doc": {"$in": sorted(allowed)}},
            include=["documents", "metadatas"] ,
        )
        dense_ids = dense_result["ids"][0]

        # Reciprocal rank fusion of the keyword and vector rankings
        fused = {i: 0.0 for i in ids}
        sparse_ranking = sorted(ids, key=lambda i: -sparse[i])
        dense_ranking = [
            self.index_by_cid[cid] for cid in dense_ids
            if cid in self.index_by_cid
        ]
        for ranking in (sparse_ranking, dense_ranking):
            for rank, i in enumerate(ranking):
                fused[i] += 1 / (60 + rank + 1)
        top = sorted(ids, key=lambda i: -fused[i])[:pool]

        rel = self.reranker.predict([(query, self.chunks[i]["text"]) for i in top])
        hits = [self.chunks[i] for i in np.array(top)[np.argsort(-rel)][:k]]

        # Follow the amendment graph both ways (one hop)
        found = {c["doc"] for c in hits}
        linked = {a for c in hits for a in c["amends"]}
        linked |= {c["doc"] for c in self.chunks if found & set(c["amends"])}
        seen = {c["cid"] for c in hits}
        hits += [c for c in self.chunks
                 if c["doc"] in linked & allowed and c["cid"] not in seen]
        return sorted(hits, key=lambda c: c["effective"])


def generate_text(prompt, temperature=0, timeout=300):
    """Generate text with Groq when configured, otherwise use local Ollama."""
    api_key = os.getenv("GROQ_API_KEY")
    last_error = None

    for attempt in range(3):
        try:
            if api_key:
                r = requests.post(GROQ_URL, timeout=timeout, headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }, json={
                    "model": GROQ_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                })
            else:
                r = requests.post(OLLAMA_URL, timeout=timeout, json={
                    "model": LLM_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": temperature},
                })

            if r.status_code in {429, 500, 502, 503, 504}:
                last_error = requests.HTTPError(
                    f"provider returned HTTP {r.status_code}", response=r
                )
                if attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
            r.raise_for_status()
            if api_key:
                return r.json()["choices"][0]["message"]["content"].strip()
            return r.json()["response"].strip()
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 ** attempt)

    raise last_error or requests.RequestException("language provider failed")


def answer(question, hits, as_of):
    if not hits:
        return REFUSAL
    context = "\n\n".join(
        f"[{c['cid']}] (effective {c['effective']}, amends {c['amends']})\n{c['text']}"
        for c in hits)
    allowed_citations = ", ".join(f"[{c['cid']}]" for c in hits)
    prompt = (
        f"Answer using ONLY the sources. The answer must be correct as of {as_of}.\n"
        "A later amendment overrides the text it amends.\n"
        "Cite every claim with exactly one source ID in square brackets after it.\n"
        "Example format: Periodic updation follows the revised KYC instructions [RBI-12865#1.1].\n"
        "Do not repeat the example citation unless it is in the SOURCES below.\n"
        f"Allowed citation IDs: {allowed_citations}. Use only these IDs.\n"
        "Do not add claims about citations, prompt instructions, or missing prompt text.\n"
        f"If the sources do not answer the question, reply exactly: {REFUSAL}\n\n"
        f"SOURCES:\n{context}\n\nQUESTION: {question}\nANSWER:")
    for attempt in range(2):
        try:
            text = generate_text(prompt)
        except (requests.RequestException, KeyError, json.JSONDecodeError, IndexError):
            return "Answer withheld: the language model was unavailable."

        result = verify(text, hits)
        if not result.startswith("Answer withheld: citations were missing or invalid."):
            return result

        prompt = (
            f"Return ONLY one factual sentence in this exact format: "
            f"CLAIM [CITATION]. Use exactly one citation from {allowed_citations}. "
            f"If the sources do not answer the question, return exactly: {REFUSAL}\n\n"
            f"SOURCES:\n{context}\n\nQUESTION: {question}\nANSWER:"
        )
    return "Answer withheld: the language model did not provide a valid citation."


def split_claims(text):
    """Split an answer into claims while keeping terminal citations attached."""
    text = re.sub(r"([.!?])\s+(\[[^\]]+\])", r"\1 \2", text.strip())
    claims = []
    for claim in re.split(r"(?<=[.!?])(?=\s+[^\[])|\n+", text):
        claim = claim.strip()
        if claim:
            claims.append(claim)
    return claims


def verify(text, hits):
    """Reject answers with missing, invented, or unsupported citations."""
    if text == REFUSAL:
        return text

    known = {c["cid"]: c for c in hits}
    claims = split_claims(text)
    if not claims:
        return "Answer withheld: citations were missing or invalid."

    for claim in claims:
        cited_ids = set(re.findall(r"\[([^\[\]]+#\d+\.\d+)\]", claim))
        if not cited_ids or cited_ids - set(known):
            return "Answer withheld: citations were missing or invalid."

        sources = "\n".join(
            f"[{cid}] {known[cid]['text']}" for cid in sorted(cited_ids)
        )
        prompt = (
            f"SOURCES:\n{sources}\n\n"
            f"CLAIM:\n{claim}\n\n"
            "Is every factual claim in the CLAIM supported by the cited SOURCES? "
            "Reply exactly YES or NO."
        )
        try:
            verdict = generate_text(prompt).strip().upper()
        except (requests.RequestException, KeyError, json.JSONDecodeError, IndexError):
            return "Answer withheld: source support could not be verified."
        if not verdict.startswith("YES"):
            return "Answer withheld: the answer was not supported by the cited sources."
    return text


def ask_question(retriever, docs, question, as_of):
    question = question.strip()
    if not question:
        return
    if len(question) > 4000:
        print("Question must be 4000 characters or fewer.")
        return

    hits = retriever.search(question, active_docs(docs, as_of))
    print(answer(question, hits, as_of))
    print("\nRetrieved:", ", ".join(c["cid"] for c in hits) or "nothing")


def run_interactive(retriever, docs, as_of):
    print("Compliance RAG is ready.")
    print("Type 'exit' or 'quit' to stop. Press Ctrl+C to exit.\n")
    while True:
        try:
            question = input("Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if question.lower() in {"exit", "quit", "q"}:
            print("Exiting.")
            break
        if not question:
            continue
        ask_question(retriever, docs, question, as_of)
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", help="One question; omit to start interactive mode")
    ap.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    args = ap.parse_args()

    docs = load_docs()
    retriever = Retriever([c for d in docs for c in chunk(d)])

    if args.question:
        ask_question(retriever, docs, args.question, args.as_of)
        return
    run_interactive(retriever, docs, args.as_of)


if __name__ == "__main__":
    main()

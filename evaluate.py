"""RAG evaluation for compliance_rag.py.

Run:  python evaluate.py            (built-in questions for the FICTIONAL sample)
      python evaluate.py my.json    (your own questions, same format)
"""
import json
import re
import sys
from datetime import date

import requests

import compliance_rag as rag

# gold: chunk IDs needed to answer. expect: text the answer must contain.
# An empty gold list means the system should refuse.
QUESTIONS = [
    {"q": "How often is KYC updated for low-risk customers?", "as_of": "2022-06-01",
     "gold": ["DEMO-1#1.1"], "expect": "ten"},
    {"q": "How often is KYC updated for low-risk customers?", "as_of": "2024-06-01",
     "gold": ["DEMO-1#1.1", "DEMO-2#1.1"], "expect": "eight"},
    {"q": "How often is KYC updated for high-risk customers?", "as_of": "2024-06-01",
     "gold": ["DEMO-1#2.1"], "expect": "two"},
    {"q": "What is the penalty for late KYC updates?", "as_of": "2024-06-01",
     "gold": [], "expect": ""},
]


def judge(answer, hits):
    """LLM-judged faithfulness: is every claim supported by the sources?"""
    for claim in rag.split_claims(answer):
        cited_ids = set(re.findall(r"\[([^\[\]]+#\d+\.\d+)\]", claim))
        if not cited_ids:
            return False
        known = {h["cid"]: h for h in hits}
        if cited_ids - set(known):
            return False
        sources = "\n".join(f"[{cid}] {known[cid]['text']}" for cid in sorted(cited_ids))
        prompt = (f"SOURCES:\n{sources}\n\nCLAIM:\n{claim}\n\n"
                  "Is every factual claim in the CLAIM supported by the cited SOURCES? "
                  "Reply YES or NO.")
        try:
            verdict = rag.generate_text(prompt, temperature=0, timeout=300)
        except requests.RequestException:
            return False
        if not verdict.strip().upper().startswith("YES"):
            return False
    return bool(answer)


def mean(values):
    return round(sum(values) / len(values), 3) if values else None


def evaluate(questions, docs, retriever):
    m = {k: [] for k in ("context_recall", "context_precision", "temporal_correctness",
                         "answer_accuracy", "faithfulness", "refusal_accuracy",
                         "withheld_rate")}
    effective = {d["id"]: date.fromisoformat(d["effective"]) for d in docs}
    for item in questions:
        as_of = date.fromisoformat(item["as_of"])
        hits = retriever.search(item["q"], rag.active_docs(docs, as_of))
        got, gold = {h["cid"] for h in hits}, set(item["gold"])
        out = rag.answer(item["q"], hits, as_of)
        withheld = out.startswith("Answer withheld")

        m["temporal_correctness"].append(all(effective[h["doc"]] <= as_of for h in hits))
        m["withheld_rate"].append(withheld)
        if not gold:
            m["refusal_accuracy"].append(out == rag.REFUSAL)
        else:
            m["context_recall"].append(len(got & gold) / len(gold))
            m["context_precision"].append(len(got & gold) / len(got) if got else 0)
            m["answer_accuracy"].append(
                not withheld and item["expect"].lower() in out.lower())
            if not withheld and out != rag.REFUSAL:
                m["faithfulness"].append(judge(out, hits))
        print(f"- {item['q']} ({as_of})\n  {out}")
    return {k: mean(v) for k, v in m.items()}


def main():
    questions = QUESTIONS
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            questions = json.load(f)
        docs = rag.load_docs()
    else:
        docs = rag.SAMPLE
    retriever = rag.Retriever([c for d in docs for c in rag.chunk(d)])
    scores = evaluate(questions, docs, retriever)
    print(f"\nScores on {len(questions)} questions:")
    for name, value in scores.items():
        print(f"  {name:22} {value}")


if __name__ == "__main__":
    main()

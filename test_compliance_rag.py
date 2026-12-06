import os
import shutil
import unittest
from unittest.mock import patch

import compliance_rag as rag


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.hits = [{
            "cid": "DEMO-1#1.1",
            "doc": "DEMO-1",
            "effective": "2020-01-01",
            "amends": [],
            "text": "Low-risk customer KYC records shall be updated every ten years.",
        }]

    def test_refusal_is_preserved(self):
        self.assertEqual(rag.verify(rag.REFUSAL, self.hits), rag.REFUSAL)

    def test_missing_citation_is_withheld(self):
        result = rag.verify("Low-risk KYC is updated every ten years.", self.hits)
        self.assertTrue(result.startswith("Answer withheld:"))

    def test_unknown_citation_is_withheld(self):
        result = rag.verify(
            "Low-risk KYC is updated every ten years [DEMO-1#9.9].", self.hits)
        self.assertTrue(result.startswith("Answer withheld:"))

    @patch("compliance_rag.generate_text", return_value="YES")
    def test_supported_claim_is_returned(self, _generate_text):
        answer = "Low-risk KYC is updated every ten years [DEMO-1#1.1]."
        self.assertEqual(rag.verify(answer, self.hits), answer)

    @patch("compliance_rag.generate_text", return_value="NO")
    def test_unsupported_claim_is_withheld(self, _generate_text):
        answer = "Low-risk KYC is updated every five years [DEMO-1#1.1]."
        result = rag.verify(answer, self.hits)
        self.assertTrue(result.startswith("Answer withheld:"))


class InteractiveTests(unittest.TestCase):
    @patch("builtins.input", side_effect=["What changed?", "exit"])
    @patch("compliance_rag.ask_question")
    def test_interactive_prompt_repeats_until_exit(self, ask_question, _input):
        rag.run_interactive(object(), [], rag.date.fromisoformat("2026-01-01"))
        ask_question.assert_called_once()

    @patch("builtins.input", side_effect=["quit"])
    def test_quit_stops_interactive_prompt(self, _input):
        rag.run_interactive(object(), [], rag.date.fromisoformat("2026-01-01"))


class ClaimTests(unittest.TestCase):
    def test_citation_after_period_stays_with_claim(self):
        claims = rag.split_claims(
            "The cycle is one year [DEMO-1#1.1]."
        )
        self.assertEqual(len(claims), 1)
        self.assertIn("[DEMO-1#1.1]", claims[0])


class AnswerRetryTests(unittest.TestCase):
    @patch("compliance_rag.verify")
    @patch("compliance_rag.generate_text", side_effect=["No citation", "A valid claim [DEMO-1#1.1]"])
    def test_answer_retries_after_missing_citation(self, generate_text, verify):
        verify.side_effect = [
            "Answer withheld: citations were missing or invalid.",
            "A valid claim [DEMO-1#1.1]",
        ]
        hits = [{
            "cid": "DEMO-1#1.1", "doc": "DEMO-1", "effective": "2020-01-01",
            "amends": [], "text": "Low-risk KYC is updated every ten years.",
        }]
        result = rag.answer("What is the cycle?", hits, rag.date.fromisoformat("2024-01-01"))
        self.assertEqual(result, "A valid claim [DEMO-1#1.1]")
        self.assertEqual(generate_text.call_count, 2)


class VectorIndexTests(unittest.TestCase):
    def test_chroma_collection_is_persistent_and_reused(self):
        chunks = [{
            "cid": "TEST#1.1", "doc": "TEST", "effective": "2025-01-01",
            "amends": [], "text": "Periodic KYC updation may be carried out at a branch.",
        }]
        directory = os.path.join(".cache", "chroma_test_unit")
        try:
            retriever = rag.Retriever(chunks, chroma_dir=directory)
            self.assertEqual(retriever.collection.count(), 1)
            hits = retriever.search("KYC updation at branch", {"TEST"})
            self.assertEqual(hits[0]["cid"], "TEST#1.1")
        finally:
            shutil.rmtree(directory, ignore_errors=True)


class CorpusTests(unittest.TestCase):
    def test_manifest_contains_at_least_twenty_documents(self):
        docs = rag.load_docs()
        self.assertGreaterEqual(len(docs), 20)

    def test_manifest_files_exist_and_extract_text(self):
        docs = rag.load_docs()
        for doc in docs:
            path = rag.Path("docs") / doc["file"]
            self.assertTrue(path.exists(), f"Missing corpus file: {path}")
            self.assertGreater(len(doc["text"]), 100)


class ProviderTests(unittest.TestCase):
    @patch("compliance_rag.requests.post")
    def test_groq_chat_response(self, post):
        post.return_value.raise_for_status.return_value = None
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": "Supported"}}]
        }
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=False):
            answer = rag.generate_text("Test prompt")
        self.assertEqual(answer, "Supported")
        self.assertEqual(post.call_args.args[0], rag.GROQ_URL)

    @patch("compliance_rag.requests.post")
    def test_ollama_fallback_response(self, post):
        post.return_value.raise_for_status.return_value = None
        post.return_value.json.return_value = {"response": "Local answer"}
        with patch.dict(os.environ, {}, clear=True):
            answer = rag.generate_text("Test prompt")
        self.assertEqual(answer, "Local answer")
        self.assertEqual(post.call_args.args[0], rag.OLLAMA_URL)


if __name__ == "__main__":
    unittest.main()

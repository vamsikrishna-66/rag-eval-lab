import io
import json
import unittest
from unittest.mock import patch

from rag import SearchIndex, evaluate, generate


class RetrievalTests(unittest.TestCase):
    def test_ranking_uses_stable_ids_to_break_ties(self):
        index = SearchIndex([
            {"id": "b", "text": "express shipping"},
            {"id": "a", "text": "express shipping"},
            {"id": "c", "text": "standard delivery"},
        ])
        self.assertEqual([row["id"] for row in index.retrieve("SHIPPING", 2)], ["a", "b"])

    def test_recall_and_no_match_rate(self):
        index = SearchIndex([
            {"id": "a", "text": "invoice"},
            {"id": "b", "text": "invoice"},
        ])
        result = evaluate(index, [
            {"query": "invoice", "relevant": ["a", "b"]},
            {"query": "unrelated", "relevant": []},
        ], 1)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["mrr"], 1.0)
        self.assertEqual(result["no_match_rate"], 1.0)


class CitationTests(unittest.TestCase):
    def test_generated_answer_requires_a_retrieved_citation(self):
        passages = [{"id": "shipping", "text": "Express delivery takes two days."}]
        for answer in ("Two days [shipping].", "Two days [missing].", "Two days."):
            with self.subTest(answer=answer):
                response = io.BytesIO(json.dumps({"message": {"content": answer}}).encode())
                with patch("rag.urlopen", return_value=response):
                    if answer == "Two days [shipping].":
                        self.assertEqual(generate("test", "When?", passages), answer)
                    else:
                        with self.assertRaises(ValueError):
                            generate("test", "When?", passages)

    @patch("rag.urlopen")
    def test_no_match_skips_ollama(self, request):
        self.assertEqual(generate("test", "When?", []), "No matching passages.")
        request.assert_not_called()


if __name__ == "__main__":
    unittest.main()

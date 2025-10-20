"""
Unit tests for the LLMABSA model (Aspect-Based Sentiment Analysis via local Ollama).

Usage:
pytest tests/test_llm_absa_unittest.py
or
python -m unittest tests/test_llm_absa_unittest.py
"""

import unittest
import requests
from src.llm_absa import LLMABSA

def ollama_available():
    """Return True if Ollama server is available locally."""
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=2)
        return resp.status_code == 200
    except Exception:
        return False

@unittest.skipUnless(ollama_available(), "Ollama must be running locally with a pulled model (e.g. llama3.1).")
class TestLLMABSA(unittest.TestCase):
    """Unit tests for LLMABSA behavior and consistency."""
    @classmethod
    def setUpClass(cls):
        cls.model = LLMABSA(model_name="llama3.1", temperature=0.0)

    def test_aspect_extraction_and_sentiment(self):
        """Ensure the model returns structured output with aspect/sentiment fields."""
        text = "The pizza was delicious but the service was terrible."
        results = self.model.analyze(text)
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0, "Model should return at least one aspect.")
        for item in results:
            self.assertTrue(hasattr(item, "aspect"))
            self.assertTrue(hasattr(item, "sentiment"))
            self.assertIn(item.sentiment, ["positive", "negative", "neutral"])

    def test_candidate_aspect_mode(self):
        """Check that candidate_aspects parameter limits analysis."""
        text = "The display is bright but the keyboard feels cheap."
        aspects = ["display", "keyboard"]
        results = self.model.analyze(text, candidate_aspects=aspects)
        aspect_names = [r.aspect.lower() for r in results]
        for expected in aspects:
            self.assertIn(expected, aspect_names, f"Expected aspect '{expected}' missing from output.")

    def test_confidence_values(self):
        """Ensure all confidence scores are valid floats in [0, 1]."""
        text = "Battery life is short but the camera quality is amazing."
        results = self.model.analyze(text)
        for r in results:
            self.assertIsInstance(r.confidence, float)
            self.assertGreaterEqual(r.confidence, 0.0)
            self.assertLessEqual(r.confidence, 1.0)

    def test_empty_text(self):
        """Empty input text should produce an empty result."""
        results = self.model.analyze("")
        self.assertEqual(results, [])


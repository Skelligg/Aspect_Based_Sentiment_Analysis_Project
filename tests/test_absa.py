import unittest
from src.lexicon_absa import LexiconABSA
from src.transformer_absa import ML_ABSA
from src.llm_absa import LLMABSA

MODELS = [LexiconABSA, ML_ABSA, LLMABSA]  # LLMABSA optional if Ollama is running

class TestUnifiedAPI(unittest.TestCase):
    def test_analyze_returns_aspect_sentiment(self):
        text = "The pizza was delicious but the service was terrible."
        for ModelClass in MODELS:
            model = ModelClass()
            results = model.analyze(text)
            self.assertIsInstance(results, list)
            for r in results:
                self.assertTrue(hasattr(r, "aspect"))
                self.assertTrue(hasattr(r, "sentiment"))
                self.assertTrue(hasattr(r, "confidence"))

    def test_empty_text_returns_empty_list(self):
        for ModelClass in MODELS:
            model = ModelClass()
            self.assertEqual(model.analyze(""), [])

if __name__ == "__main__":
    unittest.main()

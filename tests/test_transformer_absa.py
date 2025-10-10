import unittest
from src.transformer_absa import TransformerABSA

class TestTransformerAbsa(unittest.TestCase):

    def test_transformer_absa_basic(self):
        analyzer = TransformerABSA(model_name="yangheng/deberta-v3-base-absa-v1.1")
        text = "The laptop battery is terrible but the screen is great."
        aspects = ["battery", "screen"]
        out = analyzer.analyze(text, aspects)
        assert isinstance(out, list)
        assert len(out) == 2
        for item in out:
            assert item.sentiment in {"positive", "negative", "neutral"}
            assert 0.0 <= item.confidence <= 1.0



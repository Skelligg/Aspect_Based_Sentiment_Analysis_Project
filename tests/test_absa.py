# tests/test_absa.py
from src.lexicon_absa import LexiconABSA

# tests/test_absa.py
from src.lexicon_absa import LexiconABSA
def test_lexicon_absa_basic():
        analyzer = LexiconABSA()
        text = "The pizza was delicious but the service was terrible. I did not like the apples either."
        results = analyzer.analyze(text)

        # We expect at least 2 aspects
        assert len(results) >= 3
        # Find sentiment for the 'service' aspect

        service = next((r for r in results if "apples" in r.aspect.lower()), None)
        assert service is not None
        assert service.sentiment == "negative"

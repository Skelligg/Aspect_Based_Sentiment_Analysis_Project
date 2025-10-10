from typing import List
from dataclasses import dataclass

@dataclass
class AspectSentiment:
    """Data class for aspect-sentiment pairs"""
    aspect: str        # Aspect/feature mentioned
    sentiment: str     # Sentiment: 'positive', 'negative', 'neutral'
    confidence: float  # Confidence score (0.0 to 1.0)
    text_span: tuple   # Optional: (start, end) position

class ABSAAnalyzer:
    """Base class/interface for all ABSA implementations"""
    def analyze(self, text: str) -> List[AspectSentiment]:
        """
        Analyze text and extract aspect-sentiment pairs
        Args:
            text: Input text to analyze
        Returns:
            List of AspectSentiment objects
        """
        raise NotImplementedError



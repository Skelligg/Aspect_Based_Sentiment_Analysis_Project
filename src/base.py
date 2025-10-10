from typing import List
from dataclasses import dataclass
from typing import List, Optional, Tuple
from dataclasses import dataclass

@dataclass
class AspectSentiment:
    """Data class for aspect-sentiment pairs"""
    aspect: str        # Aspect/feature mentioned
    sentiment: str     # Sentiment: 'positive', 'negative', 'neutral'
    confidence: float  # Confidence score (0.0 to 1.0)
    text_span: Optional[Tuple[int, int]] = None

    def __str__(self):
        return (
            f"- Aspect: {self.aspect}, "
            f"  Sentiment: {self.sentiment}, "
            f"  Confidence: {self.confidence:.2f}"
        )
    def __repr__(self) -> str:
        """Compact representation for lists or debugging"""
        return f"AspectSentiment(aspect='{self.aspect}', sentiment='{self.sentiment}', confidence={self.confidence:.2f})"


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



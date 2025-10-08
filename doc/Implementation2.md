Results from first intent; 
```angular2html
AspectSentiment(aspect='pizza', sentiment='positive', confidence=0.9973093271255493, text_span=None)
AspectSentiment(aspect='service', sentiment='negative', confidence=0.993990957736969, text_span=None)

Sample 1: The laptop battery life is disappointing, but the display and keyboard are fantastic.

 - Aspect: The
   Sentiment: negative
   Confidence: 0.77
 - Aspect: laptop
   Sentiment: negative
   Confidence: 0.99
 - Aspect: battery
   Sentiment: negative
   Confidence: 1.00
 - Aspect: life
   Sentiment: negative
   Confidence: 1.00
 - Aspect: disappointing
   Sentiment: negative
   Confidence: 0.98

Sample 2: I love the food at this restaurant, but the service was painfully slow and the chairs were uncomfortable.

 - Aspect: love
   Sentiment: positive
   Confidence: 0.63
 - Aspect: the
   Sentiment: negative
   Confidence: 0.99
 - Aspect: food
   Sentiment: positive
   Confidence: 1.00
 - Aspect: this
   Sentiment: negative
   Confidence: 0.88
 - Aspect: restaurant
   Sentiment: neutral
   Confidence: 0.99

Sample 3: The new phone’s camera is outstanding, but the device overheats quickly and the battery drains too fast.

 - Aspect: The
   Sentiment: negative
   Confidence: 0.78
 - Aspect: new
   Sentiment: negative
   Confidence: 0.37
 - Aspect: phone’s
   Sentiment: positive
   Confidence: 0.94
 - Aspect: camera
   Sentiment: positive
   Confidence: 0.99
 - Aspect: outstanding
   Sentiment: positive
   Confidence: 0.95
```

We can see that it cannot detect properly the aspects and after the comma doesn't analyse more. To do with spacy.

Method to change; 

```python
def _naive_aspect_extraction(self, text: str) -> List[str]:
        # Placeholder: real pipeline should use spaCy dependency rules.
        tokens = [t.strip() for t in text.replace(",", " ").split() if len(t) > 2]
        # return top-N frequent nouns/words (very naive)
        return tokens[:5]
```
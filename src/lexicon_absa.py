import spacy
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from typing import List
from src.base import ABSAAnalyzer, AspectSentiment
from src.utils import expand_contractions

class LexiconABSA(ABSAAnalyzer):
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.sid = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> List[AspectSentiment]:
        text = expand_contractions(text)

        # print("After expand_contractions:", text)

        doc = self.nlp(text)
        results: List[AspectSentiment] = []
        aspect_scores = {}  # aspect_text -> list of sentiment scores

        for token in doc:
            # Skip tokens with no sentiment
            val = self.sid.polarity_scores(token.lemma_)["compound"]
            if abs(val) < 0.05:
                continue

            # Handle negation
            negated = any(
                t.dep_ == "neg" or t.lower_ in {"not", "no", "never"}
                for t in list(token.children) + list(token.lefts) + list(token.head.children)
            )
            if negated:
                val = -val

            # Find aspects related to this sentiment token
            aspects = []

            # adjectival modifier: "great pizza"
            if token.dep_ == "amod" and token.head.pos_ == "NOUN":
                aspects.append(token.head)

            # verb-object: "like the salad"
            if token.pos_ == "VERB":
                for child in token.children:
                    if child.dep_ in ("dobj", "pobj", "obj") and child.pos_ == "NOUN":
                        aspects.append(child)

            # subject-copula: "salad was not fresh"
            if token.dep_ in ("acomp", "attr", "oprd"):
                for child in token.head.children:
                    if child.dep_ in ("nsubj", "nsubjpass") and child.pos_ == "NOUN":
                        aspects.append(child)

            # fallback: nearby noun within 3 tokens
            if not aspects:
                for noun in [t for t in doc if t.pos_ == "NOUN"]:
                    if abs(noun.i - token.i) <= 3:
                        aspects.append(noun)

            # 4️⃣ Aggregate sentiment for each aspect
            for aspect in aspects:
                key = aspect.text.strip()
                if key not in aspect_scores:
                    aspect_scores[key] = []
                aspect_scores[key].append(val)

        # 5️⃣ Build AspectSentiment objects
        for aspect_text, scores in aspect_scores.items():
            avg_score = sum(scores) / len(scores)
            if avg_score > 0.05:
                sentiment = "positive"
            elif avg_score < -0.05:
                sentiment = "negative"
            else:
                sentiment = "neutral"

            confidence = min(1.0, abs(avg_score))
            results.append(
                AspectSentiment(
                    aspect=aspect_text,
                    sentiment=sentiment,
                    confidence=confidence,
                    text_span=(doc.text.find(aspect_text), doc.text.find(aspect_text) + len(aspect_text))
                )
            )
        return results

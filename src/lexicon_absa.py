# ---------------------------------------
# Implementation 1: Lexicon-Based Approach with spaCy
# ---------------------------------------
import spacy
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from typing import List, Optional
import nltk
from src.base import ABSAAnalyzer, AspectSentiment
from src.utils import expand_contractions, is_negated, custom_lexicon

class LexiconABSA(ABSAAnalyzer):
    def __init__(self):
        nltk.download('vader_lexicon', quiet=True)
        self.nlp = spacy.load("en_core_web_sm")
        self.sid = SentimentIntensityAnalyzer()
        self.sid.lexicon.update(custom_lexicon)
        nltk.download('stopwords', quiet=True)
        self.stopwords = set(stopwords.words("english"))
        self.articles = {"the", "a", "an"}

    def analyze(self, text: str, candidate_aspects: Optional[List[str]] = None) -> List[AspectSentiment]:
        text = expand_contractions(text)
        doc = self.nlp(text)
        results: List[AspectSentiment] = []
        aspect_scores = {}

        # Collect all noun chunks and named entities as potential aspect candidates
        aspect_candidates = {}

        # Add noun chunks
        for chunk in doc.noun_chunks:
            # Remove stopwords/articles
            chunk_tokens = [t for t in chunk if t.text.lower() not in self.stopwords | self.articles]
            if not chunk_tokens:
                continue
            # Remove leading adjectives
            while chunk_tokens and chunk_tokens[0].dep_ == "amod":
                chunk_tokens = chunk_tokens[1:]
            if not chunk_tokens:
                continue
            clean_text = " ".join([t.text for t in chunk_tokens])
            aspect_candidates[clean_text] = chunk

        # Add named entities
        for ent in doc.ents:
            ent_tokens = [t for t in ent if t.text.lower() not in self.stopwords | self.articles]
            if not ent_tokens:
                continue
            # Remove leading adjectives from entity if any
            while ent_tokens and ent_tokens[0].dep_ == "amod":
                ent_tokens = ent_tokens[1:]
            clean_text = " ".join([t.text for t in ent_tokens])
            if clean_text:
                aspect_candidates[clean_text] = ent

        # Map sentiment tokens to aspects
        for token in doc:
            val = self.sid.polarity_scores(token.lemma_)["compound"]
            if abs(val) < 0.05:
                continue

            # Handle negations
            negated = any(
                t.dep_ == "neg" or t.lower_ in {"not", "no", "never"}
                for t in list(token.children) + list(token.lefts) + list(token.head.children)
            )

            if is_negated(token):
                val = -val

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

            # fallback: nearest noun chunk
            if not aspects:
                for chunk in doc.noun_chunks:
                    if abs(chunk.start - token.i) <= 5 or abs(chunk.end - token.i) <= 5:
                        aspects.append(chunk.root)

            # Assign sentiment to each matching chunk/entity
            for aspect in aspects:
                chunk_text = None
                for text_candidate, chunk_obj in aspect_candidates.items():
                    if aspect in chunk_obj:
                        chunk_text = text_candidate
                        break
                if not chunk_text:
                    chunk_text = aspect.text

                if chunk_text not in aspect_scores:
                    aspect_scores[chunk_text] = []
                aspect_scores[chunk_text].append(val)

        # Assign sentiments (default neutral if no sentiment found)
        for aspect_text, chunk in aspect_candidates.items():
            scores = aspect_scores.get(aspect_text, [])
            if scores:
                avg_score = sum(scores) / len(scores)
            else:
                avg_score = 0.0  # neutral by default

            if avg_score > 0.05:
                sentiment = "positive"
            elif avg_score < -0.05:
                sentiment = "negative"
            else:
                sentiment = "neutral"

            confidence = min(1.0, abs(avg_score))
            start = chunk.start_char
            end = chunk.end_char

            results.append(
                AspectSentiment(
                    aspect=aspect_text,
                    sentiment=sentiment,
                    confidence=confidence,
                    text_span=(start, end),
                )
            )

        return results

# ---------------------------------------
# Fast Implementation 2: Pre-trained ABSA Model (Optimized)
# ---------------------------------------

from typing import List, Optional
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import spacy
from src.base import ABSAAnalyzer, AspectSentiment

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}


class ML_ABSA(ABSAAnalyzer):
    def __init__(self, model_name: str = "yangheng/deberta-v3-base-absa-v1.1", device: Optional[int] = None):
        # Load tokenizer/model once
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(
            f"cuda:{device}" if device >= 0 else "cpu"
        )
        self.model.to(self.device)
        self.model.eval()

        # Load SpaCy pipeline once.
        # Keep parser enabled so noun_chunks works. Disable ner to save a bit.
        try:
            self.nlp = spacy.load("en_core_web_sm", disable=["ner"])
        except Exception as e:
            # If model not installed or load fails, raise a clear error
            raise RuntimeError("Failed to load spaCy model 'en_core_web_sm'. "
                               "Run: python -m spacy download en_core_web_sm") from e

        # precompute whether dependency parser is available
        self._has_parser = True
        try:
            self._has_parser = self.nlp.has_annotation("DEP")
        except Exception:
            self._has_parser = False

    def analyze(self, text: str, candidate_aspects: Optional[List[str]] = None) -> List[AspectSentiment]:
        if not candidate_aspects:
            candidate_aspects = self._naive_aspect_extraction(text)
        return self._predict_batch(text, candidate_aspects)

    def _predict_batch(self, text: str, aspects: List[str]):
        if not aspects:
            return []

        pairs = [f"{text} [SEP] {a}" for a in aspects]
        enc = self.tokenizer(
            pairs,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=256
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**enc)
            logits = outputs.logits.cpu().numpy()

        probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)

        pred_idxs = probs.argmax(axis=1)
        results = []
        for i, aspect in enumerate(aspects):
            label = LABEL_MAP.get(int(pred_idxs[i]), str(pred_idxs[i]))
            confidence = float(probs[i, pred_idxs[i]])
            results.append(AspectSentiment(aspect=aspect, sentiment=label, confidence=confidence))
        return results


    def _naive_aspect_extraction(self, text: str) -> List[str]:
        """
        Prefer noun_chunks when parser is available. Fallback to token POS-based extraction if not.
        Deduplicate and return up to 10 candidates.
        """
        doc = self.nlp(text)

        aspects = []
        if self._has_parser:
            # safe noun_chunks usage
            for chunk in doc.noun_chunks:
                cand = chunk.root.text.strip().lower()
                if len(cand) > 2 and chunk.root.pos_ in {"NOUN", "PROPN"} and cand not in self.nlp.Defaults.stop_words:
                    aspects.append(cand)
        else:
            # Fallback: use tokens with NOUN/PROPN tags
            for token in doc:
                if token.is_alpha and token.pos_ in {"NOUN", "PROPN"} and len(token.text) > 2 and not token.is_stop:
                    aspects.append(token.text.lower())

        # dedupe preserving order
        seen = set()
        filtered = []
        for a in aspects:
            if a not in seen:
                seen.add(a)
                filtered.append(a)
        return filtered[:10]

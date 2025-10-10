# ---------------------------------------
# TRANSFORMER ABSA - implementation 2
# ---------------------------------------
#  recommended model:
# yangheng/deberta-v3-base-absa-v1.1
# ---------------------------------------

from typing import List, Optional
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from src.base import ABSAAnalyzer, AspectSentiment

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}  # depends on the model; confirm with model card

class TransformerABSA(ABSAAnalyzer):
    def __init__(self, model_name: str = "yangheng/deberta-v3-base-absa-v1.1", device: Optional[int] = None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(f"cuda:{device}" if device >= 0 else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def _predict_one(self, text: str, aspect: str):
        """
        Run the model for one (text, aspect) pair. Returns (label, confidence).
        Input formatting might vary per model; this one uses "[text] [SEP] [aspect]".
        """
        # Two common formats: f"{text} [SEP] {aspect}" or f"{aspect} [SEP] {text}".
        input_str = f"{text} [SEP] {aspect}"

        encoding = self.tokenizer(
            input_str,
            truncation=True,
            padding=True,
            return_tensors="pt",
            max_length=256
        )
        # Move tensors to device
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits.squeeze(0).cpu().numpy()

        # softmax for probabilities
        probs = np.exp(logits - np.max(logits)) / np.sum(np.exp(logits - np.max(logits)))
        pred_idx = int(np.argmax(probs))
        label = LABEL_MAP.get(pred_idx, str(pred_idx))
        confidence = float(probs[pred_idx])
        return label, confidence

    def analyze(self, text: str, candidate_aspects: Optional[List[str]] = None) -> List[AspectSentiment]:
        """
        If candidate_aspects is provided, loop over them and predict sentiment per-aspect.
        If not provided, this implementation will attempt a naive auto-extraction (noun chunks).
        """
        results = []

        if not candidate_aspects:
            # simple fallback: extract nouns via tokenizer heuristics or a small rule.
            # In production, prefer to obtain aspects from lexicon or spaCy pipeline.
            # Here we do a naive approach: split on punctuation and take short tokens - placeholder.
            candidate_aspects = self._naive_aspect_extraction(text)

        for aspect in candidate_aspects:
            label, conf = self._predict_one(text, aspect)
            results.append(
                AspectSentiment(
                    aspect=aspect,
                    sentiment=label,
                    confidence=conf,
                    text_span=None  # if you want span, integrate spaCy to find location
                )
            )

        return results

    def _naive_aspect_extraction(self, text: str) -> List[str]:
        # Placeholder: real pipeline should use spaCy dependency rules.
        tokens = [t.strip() for t in text.replace(",", " ").split() if len(t) > 2]
        # return top-N frequent nouns/words (very naive)
        return tokens[:5]


import json

cls = TransformerABSA
analyzer = cls("yangheng/deberta-v3-base-absa-v1.1")
text = "The pizza was delicious but the service was terrible."
candidate_aspects = ["pizza", "service"]
results = analyzer.analyze(text, candidate_aspects)
print(text)
for r in results:
    print(r)

# Load JSON file
with open("../data/test_samples.json", "r") as f:
    samples = json.load(f)

# Initialize model
analyzer = TransformerABSA(model_name="yangheng/deberta-v3-base-absa-v1.1")

# Loop over each text
for i, sample in enumerate(samples, start=1):
    text = sample["text"]
    print(f"\nSample {i}: {text}\n")
    results = analyzer.analyze(text)
    for r in results:
        print(r)

from typing import List, Optional, Dict, Any
import json
import re
import logging
import ollama
from src.base import ABSAAnalyzer, AspectSentiment

# Optional json5 parser
try:
    import json5
    _HAS_JSON5 = True
except Exception:
    _HAS_JSON5 = False

# Optional spaCy for mapping aspect spans
try:
    import spacy
    _HAS_SPACY = True
    _SPACY_NLP = spacy.load("en_core_web_sm", disable=["ner"])  # faster
except Exception:
    _HAS_SPACY = False
    _SPACY_NLP = None

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

_FEW_SHOT_EXAMPLES = [
    {"text": "The pizza was delicious but the service was terrible.",
     "aspects": [{"aspect": "pizza", "sentiment": "positive"},
                 {"aspect": "service", "sentiment": "negative"}]},
    {"text": "Battery life is short but the camera quality is amazing.",
     "aspects": [{"aspect": "battery life", "sentiment": "negative"},
                 {"aspect": "camera", "sentiment": "positive"}]}
]

_DEFAULT_MODEL = "llama3.1"

class LLMABSA(ABSAAnalyzer):
    def __init__(self, model_name: str = _DEFAULT_MODEL, temperature: float = 0.0,
                 max_retries: int = 3, backoff_seconds: float = 1.0):
        self.model_name = model_name
        self.temperature = temperature
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    def _build_prompt(self, text: str, candidate_aspects: Optional[List[str]] = None) -> str:
        examples = "\n\n".join(
            f"Text: {ex['text']}\nOutput: [{', '.join([json.dumps(a) for a in ex['aspects']])}]"
            for ex in _FEW_SHOT_EXAMPLES
        )
        if candidate_aspects:
            cand_str = ", ".join(candidate_aspects)
            instruction = (f"You will be given a TEXT and a list of ASPECTS: {cand_str}. "
                           "Return JSON array with sentiment (positive/neutral/negative) and confidence 0.0-1.0.")
        else:
            instruction = ("You will be given a TEXT. Extract aspects and return JSON array with fields: "
                           '"aspect","sentiment","confidence"')
        prompt = (
            "You are an ABSA assistant. Return ONLY a JSON array (no extra text).\n\n"
            f"{examples}\n\nTEXT: {text}\n\n{instruction}"
        )
        return prompt

    def _call_ollama(self, prompt: str) -> str:
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = ollama.chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": float(self.temperature)},
                )
                content = resp.get("message", {}).get("content") if isinstance(resp, dict) else str(resp)
                if content:
                    return content
            except Exception as e:
                last_err = e
                logger.warning("Ollama call failed (%d/%d): %s", attempt, self.max_retries, e)
        raise RuntimeError(f"Ollama failed after {self.max_retries} attempts") from last_err

    def _extract_json(self, text: str) -> Optional[List[Dict[str, Any]]]:
        text = text.strip()
        try:
            data = json.loads(text)
            return data if isinstance(data, list) else [data]
        except Exception:
            if _HAS_JSON5:
                try:
                    return json5.loads(text)
                except Exception:
                    pass
            # fallback: extract first bracketed array
            match = re.search(r"\[.*?\]", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except Exception:
                    pass
        return None

    def _map_text_span(self, text: str, aspect_text: str) -> Optional[tuple]:
        if not _HAS_SPACY:
            return None
        doc = _SPACY_NLP(text)
        aspect_lower = aspect_text.lower()
        for chunk in doc.noun_chunks:
            if aspect_lower in chunk.text.lower():
                return (chunk.start_char, chunk.end_char)
        # fallback to string search
        idx = text.lower().find(aspect_lower)
        return (idx, idx + len(aspect_text)) if idx >= 0 else None

    def analyze(self, text: str, candidate_aspects: Optional[List[str]] = None) -> List[AspectSentiment]:
        if not text.strip():
            return []

        raw = self._call_ollama(self._build_prompt(text, candidate_aspects))
        parsed = self._extract_json(raw)

        if parsed is None:
            logger.warning("LLM output not JSON, returning empty result.")
            return []

        results = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            aspect = str(item.get("aspect", "")).strip()
            sentiment = str(item.get("sentiment", "neutral")).strip().lower()
            confidence = float(item.get("confidence", 0.75))

            if sentiment.startswith("pos"):
                sentiment = "positive"
            elif sentiment.startswith("neg"):
                sentiment = "negative"
            elif sentiment.startswith("neu"):
                sentiment = "neutral"
            else:
                sentiment = "neutral"

            span = self._map_text_span(text, aspect)
            results.append(AspectSentiment(aspect=aspect, sentiment=sentiment, confidence=confidence, text_span=span))

        return results

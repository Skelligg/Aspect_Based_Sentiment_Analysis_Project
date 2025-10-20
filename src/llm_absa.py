# ---------------------------------------
# Implementation 3: Local LLM with Ollama
# ---------------------------------------
# Requires:
#   pip install ollama
#   Ollama app running locally (e.g., `ollama serve`)
#   Model pulled locally: ollama pull llama3.1
# ---------------------------------------
""""
LLM-based ABSA implementation using a locally-running Ollama model.

Requirements:
- Ollama daemon running locally, and a model pulled (e.g. `ollama pull llama3.1`)
- Python package `ollama` installed (pip install ollama)
- Optional: `json5` for lenient JSON parsing (pip install json5)
- Optional: spaCy for text_span mapping (pip install spacy && python -m spacy download en_core_web_sm)
"""

from typing import List, Optional, Dict, Any
import json
import time
import re
import logging

import ollama
from src.base import ABSAAnalyzer, AspectSentiment

# Optional lenient JSON parser
try:
    import json5
    _HAS_JSON5 = True
except Exception:
    _HAS_JSON5 = False

# Optional spaCy for mapping aspect text to character spans (not required)
try:
    import spacy
    _HAS_SPACY = True
    _SPACY_NLP = spacy.load("en_core_web_sm", disable=["ner"])  # keep light
except Exception:
    _HAS_SPACY = False
    _SPACY_NLP = None

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Few-shot examples to stabilize LLM outputs (customize for your domain)
_FEW_SHOT_EXAMPLES = [
    {
        "text": "The pizza was delicious but the service was terrible.",
        "aspects": [
            {"aspect": "pizza", "sentiment": "positive"},
            {"aspect": "service", "sentiment": "negative"},
        ],
    },
    {
        "text": "Battery life is short but the camera quality is amazing.",
        "aspects": [
            {"aspect": "battery life", "sentiment": "negative"},
            {"aspect": "camera", "sentiment": "positive"},
        ],
    },
]

_DEFAULT_MODEL = "llama3.1"  # change to the model you pulled locally


class LLMABSA(ABSAAnalyzer):
    """
    LLM-backed ABSA analyzer using Ollama (local LLM).

    analyze(text, candidate_aspects=None) -> List[AspectSentiment]
    If candidate_aspects is provided, the LLM will only evaluate those.
    If none provided, the LLM will extract aspects and label them.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        temperature: float = 0.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        request_timeout: int = 60,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.request_timeout = request_timeout

    # -------------------------
    # Prompting
    # -------------------------
    def _build_prompt(self, text: str, candidate_aspects: Optional[List[str]] = None) -> str:
        """
        Compose a strongly-constrained prompt:
        - few-shot examples
        - clear instructions to return ONLY a JSON array
        - if candidate_aspects provided, instruct LLM to ONLY evaluate those aspects
        """
        examples = ""
        for ex in _FEW_SHOT_EXAMPLES:
            items = ", ".join([f'{{"aspect":"{a["aspect"]}","sentiment":"{a["sentiment"]}"}}' for a in ex["aspects"]])
            examples += f"Text: {ex['text']}\nOutput: [{items}]\n\n"

        if candidate_aspects:
            cand_str = ", ".join(candidate_aspects)
            instruction = (
                "You will be given a TEXT and an explicit list of ASPECTS. "
                "For EACH provided aspect, return one object describing its sentiment "
                "using the labels: 'positive', 'neutral', 'negative', and a numeric confidence 0.0-1.0. "
                f"Evaluate only these aspects: {cand_str}."
            )
        else:
            instruction = (
                "You will be given a TEXT. Extract important aspect terms (short nouns/phrases) "
                "that a user might ask about, and for each aspect return an object with fields: "
                '"aspect" (string), "sentiment" ("positive","neutral","negative"), "confidence" (0.0-1.0).'
            )

        # Strong enforcement for JSON-only output
        prompt = (
            "You are an assistant that performs Aspect-Based Sentiment Analysis (ABSA).\n"
            "IMPORTANT: Return ONLY valid JSON (an array of objects). Do NOT include explanation or any additional text.\n\n"
            f"{examples}\n"
            f"TEXT: {text}\n\n"
            f"{instruction}\n\n"
            'Return only the JSON array. Example item: {"aspect":"battery","sentiment":"negative","confidence":0.92}'
        )
        return prompt

    # -------------------------
    # Ollama call with retries
    # -------------------------
    def _call_ollama(self, prompt: str) -> str:
        """
        Call ollama.chat with retries/backoff. Uses options for temperature.
        Returns the text content (string) from the model on success, raises after retries.
        """
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = ollama.chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": float(self.temperature)},
                )
                # The new API returns {"message":{"content": "..."}}
                if isinstance(resp, dict):
                    content = resp.get("message", {}).get("content")
                    if content is not None:
                        return content
                    # fallback: str of resp
                    return str(resp)
                return str(resp)
            except Exception as e:
                last_err = e
                logger.warning("Ollama chat failed (attempt %d/%d): %s", attempt, self.max_retries, e)
                time.sleep(self.backoff_seconds * attempt)
        raise RuntimeError("Ollama chat failed after %d attempts" % self.max_retries) from last_err

    # -------------------------
    # Robust JSON extraction
    # -------------------------
    def _extract_json_from_text(self, text: str) -> Optional[List[Dict[str, Any]]]:
        """
        Try multiple strategies to extract a list-of-dicts from free text:
        1) json.loads(text) if clean
        2) regex find first [...] and clean single quotes/trailing commas
        3) try json5 if available
        Returns None if extraction fails.
        """
        if not text:
            return None

        s = text.strip()

        # 1) direct JSON
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                return [parsed]
        except Exception:
            pass

        # 2) find bracket groups and try to clean them
        candidates = re.findall(r"\[.*?\]", s, flags=re.DOTALL)
        for cand in candidates:
            cleaned = cand
            # common fixes
            cleaned = cleaned.replace("'", '"')
            cleaned = re.sub(r",\s*}", "}", cleaned)
            cleaned = re.sub(r",\s*]", "]", cleaned)
            cleaned = cleaned.replace("\n", " ")
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                if _HAS_JSON5:
                    try:
                        parsed = json5.loads(cleaned)
                        if isinstance(parsed, list):
                            return parsed
                    except Exception:
                        pass
                continue

        # 3) attempt to salvage by finding JSON-like objects and reconstruct (last resort)
        # This is intentionally conservative; return None if not confident.
        return None

    # -------------------------
    # Optional text_span mapping
    # -------------------------
    def _map_text_span(self, text: str, aspect_text: str) -> Optional[tuple]:
        """Return (start_char, end_char) of the first occurrence of aspect_text in text if spaCy present."""
        if not _HAS_SPACY:
            return None
        # naive search first
        idx = text.lower().find(aspect_text.lower())
        if idx >= 0:
            return (idx, idx + len(aspect_text))
        # fallback to spaCy phrase matching via token text
        doc = _SPACY_NLP(text)
        for chunk in doc.noun_chunks:
            if aspect_text.lower() in chunk.text.lower():
                return (chunk.start_char, chunk.end_char)
        return None

    # -------------------------
    # Main analyze
    # -------------------------
    def analyze(self, text: str, candidate_aspects: Optional[List[str]] = None) -> List[AspectSentiment]:
        if not text or not text.strip():
            return []

        prompt = self._build_prompt(text, candidate_aspects)
        raw = self._call_ollama(prompt)
        parsed = self._extract_json_from_text(raw)

        # fallback: stronger enforcement prompt asking to return ONLY JSON
        if parsed is None:
            logger.warning("LLM output not parseable as JSON. Retrying with strict JSON instruction.")
            fallback = (
                "You MUST return ONLY valid JSON (no text). Return an array of objects with fields: "
                '"aspect","sentiment","confidence". Reformat the following content into valid JSON array:\n\n'
                f"{raw}"
            )
            raw2 = self._call_ollama(fallback)
            parsed = self._extract_json_from_text(raw2)

        if parsed is None:
            logger.error("Failed to parse JSON from LLM after fallback. Returning empty result.")
            return []

        results: List[AspectSentiment] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            aspect = item.get("aspect")
            sentiment = item.get("sentiment", "")
            confidence = item.get("confidence", None)

            if aspect is None or sentiment is None:
                continue

            # normalize sentiment label
            sentiment = str(sentiment).strip().lower()
            if sentiment.startswith("pos"):
                sentiment = "positive"
            elif sentiment.startswith("neg"):
                sentiment = "negative"
            elif sentiment.startswith("neu"):
                sentiment = "neutral"
            else:
                # if unknown, default to neutral
                sentiment = "neutral"

            # normalize confidence
            try:
                confidence = float(confidence) if confidence is not None else 0.75
            except Exception:
                confidence = 0.75

            span = self._map_text_span(text, aspect) if _HAS_SPACY else None
            results.append(AspectSentiment(aspect=str(aspect), sentiment=sentiment, confidence=confidence, text_span=span))

        return results

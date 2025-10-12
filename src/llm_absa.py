# ---------------------------------------
# Implementation 3: Local LLM with Ollama
# ---------------------------------------
# Requires:
#   pip install ollama
#   Ollama app running locally (e.g., `ollama serve`)
#   Model pulled locally: ollama pull llama3.1
# ---------------------------------------

from typing import List, Optional
import json
import time
import re
import logging

import ollama
from src.base import ABSAAnalyzer, AspectSentiment

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Few-shot examples to guide the LLM
FEW_SHOT_EXAMPLES = [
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

DEFAULT_MODEL = "llama3.1"


class LLMABSA(ABSAAnalyzer):
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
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

    # -----------------------------
    # PROMPT BUILDING
    # -----------------------------
    def _build_prompt(self, text: str, candidate_aspects: Optional[List[str]] = None) -> str:
        examples_text = ""
        for ex in FEW_SHOT_EXAMPLES:
            ex_aspects = ", ".join(
                [f'{{"aspect":"{a["aspect"]}","sentiment":"{a["sentiment"]}"}}' for a in ex["aspects"]]
            )
            examples_text += f"Text: {ex['text']}\nOutput: [{ex_aspects}]\n\n"

        if candidate_aspects:
            cand_str = ", ".join(candidate_aspects)
            instruction = (
                f"Given the text and explicit aspect terms, return a JSON array of objects "
                f"with fields: aspect (string), sentiment ('positive','neutral','negative'), and confidence (0.0-1.0). "
                f"Only evaluate these aspects: {cand_str}."
            )
        else:
            instruction = (
                "Extract aspect terms (short nouns or phrases) from the text and classify each aspect’s sentiment. "
                "Output valid JSON (array of objects) with: aspect, sentiment, confidence (0.0-1.0)."
            )

        prompt = (
            "You are an assistant that performs aspect-based sentiment analysis. "
            "Always output valid JSON only, following the examples below.\n\n"
            f"{examples_text}"
            f"TEXT: {text}\n\n"
            f"{instruction}\n\n"
            "Example item format: {\"aspect\": \"battery\", \"sentiment\": \"negative\", \"confidence\": 0.92}"
        )
        return prompt

    # -----------------------------
    # OLLAMA CHAT CALL
    # -----------------------------
    def _call_ollama(self, prompt: str) -> str:
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = ollama.chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": self.temperature},
                )
                return response["message"]["content"]
            except Exception as e:
                last_err = e
                logger.warning("Ollama chat failed (attempt %d/%d): %s", attempt, self.max_retries, e)
                time.sleep(self.backoff_seconds * attempt)
        raise RuntimeError(f"Ollama chat failed after {self.max_retries} attempts") from last_err

    # -----------------------------
    # JSON PARSING
    # -----------------------------
    def _extract_json_from_text(self, text: str) -> Optional[List[dict]]:
        text = text.strip()
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, list) else [parsed]
        except Exception:
            match = re.search(r"(\[.*\])", text, flags=re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1))
                except Exception:
                    pass
        return None

    # -----------------------------
    # MAIN ANALYSIS METHOD
    # -----------------------------
    def analyze(self, text: str, candidate_aspects: Optional[List[str]] = None) -> List[AspectSentiment]:
        prompt = self._build_prompt(text, candidate_aspects)
        raw = self._call_ollama(prompt)
        parsed = self._extract_json_from_text(raw)

        if parsed is None:
            logger.warning("LLM did not return valid JSON. Retrying with JSON enforcement.")
            fallback_prompt = (
                "Please output only a JSON array in the form "
                "[{\"aspect\":\"...\",\"sentiment\":\"...\",\"confidence\":...}]. "
                f"Reformat the following content into valid JSON: {raw}"
            )
            raw2 = self._call_ollama(fallback_prompt)
            parsed = self._extract_json_from_text(raw2)
            if parsed is None:
                raise RuntimeError("Failed to parse JSON from Ollama responses.")

        results: List[AspectSentiment] = []
        for item in parsed:
            try:
                aspect = item.get("aspect")
                sentiment = item.get("sentiment", "").lower()
                confidence = float(item.get("confidence", 0.75))

                if sentiment not in {"positive", "neutral", "negative"}:
                    if sentiment.startswith("pos"):
                        sentiment = "positive"
                    elif sentiment.startswith("neg"):
                        sentiment = "negative"
                    else:
                        sentiment = "neutral"

                results.append(AspectSentiment(aspect, sentiment, confidence, None))
            except Exception as e:
                logger.debug("Invalid item: %s (%s)", item, e)
        return results

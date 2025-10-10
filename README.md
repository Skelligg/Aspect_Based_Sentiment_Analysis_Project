# Aspect-Based Sentiment Analysis Project

**Course:** Applied Computer Science – Data & AI 6  
**Team Size:** 2 students  
**Deadline:** 2025-10-28 23:59h  

---

## Project Overview
In this project, you will develop a comprehensive **Aspect-Based Sentiment Analysis (ABSA)** system that can identify aspects (features, attributes) mentioned in text and determine the sentiment expressed toward each aspect. You will implement **three different approaches** and expose them through a **unified API**.

---

## What is Aspect-Based Sentiment Analysis?
Unlike traditional sentiment analysis that determines overall sentiment, ABSA identifies specific aspects mentioned in text and the sentiment toward each.

**Example:**
- Input:  
  `"The pizza was delicious but the service was terrible."`
- Output:  
  - Aspect: `pizza` → Sentiment: **POSITIVE**  
  - Aspect: `service` → Sentiment: **NEGATIVE**

---

## Learning Objectives
By completing this project, you will:
- Understand different approaches to sentiment analysis (rule-based, ML-based, and LLM-based)  
- Gain hands-on experience with NLP libraries and frameworks  
- Learn to work with pre-trained transformer models  
- Explore local LLM deployment and prompting strategies  
- Design and implement a unified API interface  
- Compare and evaluate different AI/ML approaches  

---

## Project Requirements

### Implementation 1: Lexicon-Based Approach with spaCy
Implement a rule-based NLP solution using:
- **spaCy** for text processing (tokenization, POS tagging, dependency parsing)  
- A **sentiment lexicon** (e.g., VADER, SentiWordNet, or AFINN)  

**Approach Options:**
1. Aspect → Opinion: Identify aspects first, then find related opinion words  
2. Opinion → Aspect: Identify sentiment words first, then map them to aspects  

**Required Components:**
- Preprocessing pipeline with spaCy  
- Aspect extraction via linguistic rules  
- Opinion word identification with lexicon  
- Sentiment aggregation per aspect  
- Handling of negations/modifiers  

---

### Implementation 2: Pre-trained ABSA Model
Use a transformer-based ABSA model from Hugging Face.  

**Recommended Model:**  
- `yangheng/deberta-v3-base-absa-v1.1` (or similar)  

**Required Components:**
- Model loading & initialization  
- Input preprocessing in expected format  
- Post-processing predictions  
- Proper handling of aspect-sentiment pairs  

---

### Implementation 3: Local LLM with Ollama
Implement ABSA using a locally running LLM via **Ollama**.  

**Requirements:**
- Run a local LLM (e.g., Llama 3, Mistral)  
- Effective prompts for aspect extraction & sentiment classification  
- Structured output parsing (e.g., JSON format)  
- Error handling and retry logic  

**Considerations:**
- Prompt engineering is critical  
- Few-shot prompting is encouraged  
- Balance performance vs. model size  

---

## Unified API Design
All implementations must follow a **single, unified API** for easy comparison.

```python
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


class AspectSentiment:
    """Data class for aspect-sentiment pairs"""
    aspect: str        # Aspect/feature mentioned
    sentiment: str     # Sentiment: 'positive', 'negative', 'neutral'
    confidence: float  # Confidence score (0.0 to 1.0)
    text_span: tuple   # Optional: (start, end) position
```

## Concrete Implementations:

* LexiconABSA(ABSAAnalyzer)
* ML_ABSA(ABSAAnalyzer)
* LLMABSA(ABSAAnalyzer)

## Technical Requirements

* Python 3.8+
* spaCy (en_core_web_sm or larger)
* transformers + torch
* ollama-python
* Sentiment lexicon library (e.g., vaderSentiment, nltk)
* Additional: pandas, numpy, etc.

---

## Resources

* [spaCy Documentation](https://spacy.io)
* [Hugging Face Transformers](https://huggingface.co/docs/transformers)
* [Ollama Documentation](https://ollama.ai)
* [VADER Sentiment](https://github.com/cjhutto/vaderSentiment)
* [SemEval ABSA](https://alt.qcri.org/semeval2016/task5/)

---
```
project/
├── README.md
├── requirements.txt
├── doc/
│ └── report.pdf            # Unit tests
├── notebooks/
│ ├── exploration.ipynb     # Data exploration
│ └── comparison.ipynb      # Model comparison
├── data/
│ ├── test_samples.json
│ └── evaluation_data.json (optional)
├── src/
│ ├── __init__.py
│ ├── base.py               # Base classes and interfaces
│ ├── lexicon_absa.py       # Implementation 1
│ ├── transformer_absa.py   # Implementation 2
│ ├── llm_absa.py           # Implementation 3
│ └── utils.py              # Helper functions
└── tests/
└── test_absa.py            # Unit tests
```

# Notes for implementation 1


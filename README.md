# **Aspect-Based Sentiment Analysis (ABSA) Project**

### By Michael Lukyanov and Anna Mestres

---

## **Project Overview**

This project implements **Aspect-Based Sentiment Analysis (ABSA)**, which extracts **aspects** mentioned in text and assigns a **sentiment** (positive, neutral, negative) with a confidence score.

The project includes **three implementations**:

1. **LexiconABSA** – Rule-based using **NLTK VADER** and **spaCy**.
2. **ML_ABSA** – Transformer-based, using a **pretrained DeBERTa model**.
3. **LLMABSA** – Large Language Model-based, using **Ollama local LLM**.

All implementations conform to a **unified API** for easy switching and testing.

---

## **Setup Instructions**

### **Step 0: Create a Python environment**

1. Install Python 3.12 (if not installed).
2. Create a virtual environment:

```bash
python3.12 -m venv absa_env
```

3. Activate the environment:

*Linux/macOS:*

```bash
source absa_env/bin/activate
```

*Windows:*

```bash
absa_env\Scripts\activate
```

4. Upgrade pip:

```bash
pip install --upgrade pip
```

---

### **Step 1: Install dependencies**

Install packages from `requirements.txt`:

```bash
pip install -r requirements.txt
```

**Notes on packages:**

* **spacy** – NLP parsing (noun chunks, POS tags)
* **nltk** – LexiconABSA sentiment analysis (VADER + stopwords)
* **numpy, torch, transformers** – Required for ML_ABSA
* **ollama** – LLMABSA local inference
* **tqdm, pandas, matplotlib, seaborn** – Utilities and visualization
* **pytest** – Unit testing

---

### **Step 2: Download NLP resources**

1. **NLTK resources**:

```bash
python -m nltk.downloader vader_lexicon stopwords
```

2. **spaCy model**:

```bash
python -m spacy download en_core_web_sm
```

---

### **Step 3: Set up Ollama (for LLMABSA)**

1. Install Ollama app locally: [https://ollama.com/download](https://ollama.com/download)
2. Pull your model:

```bash
ollama pull llama3.1
```

3. Start the server:

```bash
ollama serve
```

> Without this, `LLMABSA` will hang.

4. Optional: Install `json5` for robust JSON parsing:

```bash
pip install json5
```

---

## **API Documentation**

The API allows users to submit text and receive sentiment analysis for specific aspects mentioned in that text. It supports:
* Single-text analysis (/analyze)
* Batch analysis (/batch-analyze)
* Model introspection (/models)
* Health checks (/health, /)
```bash
python -m src.api
```
http://127.0.0.1:8000/docs#/

4. Endpoints  

/ (GET)  
    
    Returns API status, available models, and endpoint list.

/health (GET) 

    Confirms models are loaded and API is healthy.

/models (GET) 

    Lists all available models with descriptions.

/analyze (POST)

    Accepts a single text input.
    Runs ABSA using the selected model.
    Returns structured sentiment results.

/batch-analyze (POST)

    Accepts multiple texts.
    Returns sentiment results for each text.

## Usage Example API
Request:
```JSON
{
  "model": "transformer",
  "text": "The laptop's display is stunning but the keyboard feels mushy."
}
```
![img.png](doc/img/img.png)

Response:
```JSON
{
  "text": "The laptop's display is stunning but the keyboard feels mushy.",
  "modelName": "transformer",
  "results": [
    {
      "aspect": "laptop",
      "sentiment": "positive",
      "confidence": 0.9822613000869751,
      "text_span": null
    },
    {
      "aspect": "display",
      "sentiment": "positive",
      "confidence": 0.9970734119415283,
      "text_span": null
    },
    {
      "aspect": "keyboard",
      "sentiment": "negative",
      "confidence": 0.996193528175354,
      "text_span": null
    }
  ]
}
```
![img_1.png](doc/img/img_1.png)

---

All three models are implementing a **unified interface** via the `ABSAAnalyzer` base class.

```python
from src.base import ABSAAnalyzer, AspectSentiment
```

### **Unified Method**

```python
analyze(text: str, candidate_aspects: Optional[List[str]] = None) -> List[AspectSentiment]
```

* **text**: Input text to analyze.
* **candidate_aspects** *(optional)*: List of aspects to evaluate (LLM and ML models can use this).
* **Returns**: List of `AspectSentiment` objects:

```python
@dataclass
class AspectSentiment:
    aspect: str
    sentiment: str        # 'positive', 'neutral', 'negative'
    confidence: float    # 0.0-1.0
    text_span: Optional[Tuple[int,int]] = None
```

## **Usage Examples Code**

#### **LexiconABSA (rule-based)**

```python
from src.lexicon_absa import LexiconABSA

model = LexiconABSA()
results = model.analyze("The pizza was delicious but the service was terrible.")
for r in results:
    print(r)
```
Result:
- Aspect: pizza,   Sentiment: positive,   Confidence: 0.57
- Aspect: service,   Sentiment: negative,   Confidence: 0.48
#### **ML_ABSA (transformer-based)**

```python
from src.transformer_absa import ML_ABSA

model = ML_ABSA(device=-1)  # CPU only
results = model.analyze("The pizza was delicious but the service was terrible.")
for r in results:
    print(r)
```
Result:
- Aspect: pizza,   Sentiment: positive,   Confidence: 1.00
- Aspect: service,   Sentiment: negative,   Confidence: 0.99

#### **LLMABSA (LLM-based)**

```python
from src.llm_absa import LLMABSA

model = LLMABSA()
results = model.analyze("The pizza was delicious but the service was terrible.")
for r in results:
    print(r)
```
Result:
- Aspect: pizza,   Sentiment: positive,   Confidence: 0.80
- Aspect: service,   Sentiment: negative,   Confidence: 0.90

---

## **Unit Testing**

1. Install `pytest` if not already installed:

```bash
pip install pytest
```

2. Run tests:

```bash
python -m pytest -q tests/test_absa.py
```

All tests should pass. If `LexiconABSA` fails, verify Step 2 (VADER lexicon downloaded).

---

## **Design Decisions and Rationale**

1. **Unified API** – All models implement `ABSAAnalyzer` with the `analyze()` method.
2. **Separation of concerns** – Models are independent, allowing easy replacement.
3. **Fallback strategies** –

   * `LexiconABSA`: Rule-based extraction + negation handling
   * `ML_ABSA`: Uses noun_chunks + fallback token extraction
   * `LLMABSA`: Robust JSON parsing, retries, optional candidate aspects
4. **Error handling** – All models gracefully handle empty text or parsing failures.
5. **Extensibility** – Adding new models requires only implementing `ABSAAnalyzer`.

---

## **Optional GPU Support (ML_ABSA)**

```python
from src.transformer_absa import ML_ABSA

ml_model = ML_ABSA(device=0)  # GPU 0
```

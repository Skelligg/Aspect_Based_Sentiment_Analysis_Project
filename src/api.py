from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from typing import List, Optional, Literal
from src.lexicon_absa import LexiconABSA
from src.transformer_absa import ML_ABSA
from src.llm_absa import LLMABSA

registry = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown"""
    # Startup
    global registry
    registry = ModelRegistry()
    print(f"Available models: {list(registry.models.keys())}")
    yield
    # Shutdown (cleanup if needed)
    print("Shutting down API")

app = FastAPI(
    title="ABSA API",
    description="Aspect-Based Sentiment Analysis API supporting multiple models",
    version="1.0.0",
    lifespan=lifespan
)

# Pydantic models for request/response
class AspectSentimentResponse(BaseModel):
    aspect: str
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    text_span: Optional[List[int]] = None  # [start, end]

    class Config:
        json_schema_extra = {
            "example": {
                "aspect": "battery life",
                "sentiment": "positive",
                "confidence": 0.85,
                "text_span": [15, 27]
            }
        }


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    model: Literal["lexicon", "transformer", "llm"] = Field(
        default="lexicon",
        description="Model to use for analysis"
    )
    candidate_aspects: Optional[List[str]] = Field(
        default=None,
        description="Optional list of aspects to look for"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "text": "The laptop's display is stunning but the keyboard feels mushy.",
                "model": "transformer",
                "candidate_aspects": None
            }
        }


class AnalyzeResponse(BaseModel):
    text: str
    modelName: str
    results: List[AspectSentimentResponse]

    class Config:
        json_schema_extra = {
            "example": {
                "text": "The laptop's display is stunning but the keyboard feels mushy.",
                "model_used": "transformer",
                "results": [
                    {
                        "aspect": "display",
                        "sentiment": "positive",
                        "confidence": 0.92,
                        "text_span": [13, 20]
                    },
                    {
                        "aspect": "keyboard",
                        "sentiment": "negative",
                        "confidence": 0.78,
                        "text_span": [44, 52]
                    }
                ]
            }
        }


# Model registry - initialize your models here
class ModelRegistry:
    def __init__(self):
        self.models = {}
        self._initialize_models()

    def _initialize_models(self):
        """Initialize all ABSA models on startup"""
        try:
            self.models["lexicon"] = LexiconABSA()
            self.models["transformer"] = ML_ABSA()
            self.models["llm"] = LLMABSA()

            print("Models initialized successfully")
        except Exception as e:
            print(f"Error initializing models: {e}")
            raise

    def get_model(self, model_name: str):
        """Retrieve a model by name"""
        if model_name not in self.models:
            raise HTTPException(
                status_code=400,
                detail=f"Model '{model_name}' not found. Available models: {list(self.models.keys())}"
            )
        return self.models[model_name]

class BatchAnalyzeRequest(BaseModel):
    texts: List[str] = Field(..., max_items=100)
    model: Literal["lexicon", "transformer", "llm"] = "lexicon"


@app.get("/")
async def root():
    """API health check and info"""
    return {
        "message": "ABSA API is running",
        "available_models": list(registry.models.keys()),
        "endpoints": {
            "analyze": "/analyze",
            "docs": "/docs",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": list(registry.models.keys())
    }


@app.get("/models")
async def list_models():
    """List all available models"""
    return {
        "models": [
            {
                "name": "lexicon",
                "description": "Fast rule-based approach using spaCy and VADER"
            },
            {
                "name": "transformer",
                "description": "Neural network approach using BERT/RoBERTa"
            },
            {
                "name": "llm",
                "description": "Large language model approach using Ollama"
            }
        ]
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_sentiment(request: AnalyzeRequest):
    """
    Analyze aspect-based sentiment in text

    - **text**: The input text to analyze (required)
    - **model**: Model to use - 'lexicon', 'transformer', or 'llm' (default: lexicon)
    - **candidate_aspects**: Optional list of specific aspects to look for
    """
    try:
        # Get the requested model
        model = registry.get_model(request.model)

        # Perform analysis
        results = model.analyze(
            text=request.text,
            candidate_aspects=request.candidate_aspects
        )

        # Convert to response format
        response_results = [
            AspectSentimentResponse(
                aspect=r.aspect,
                sentiment=r.sentiment,
                confidence=r.confidence,
                text_span=list(r.text_span) if r.text_span else None
            )
            for r in results
        ]

        return AnalyzeResponse(
            text=request.text,
            model_used=request.model,
            results=response_results
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(e)}"
        )




@app.post("/batch-analyze")
async def batch_analyze(request: BatchAnalyzeRequest):
    """
    Analyze multiple texts in batch
    """
    try:
        analyzer = registry.get_model(request.model)

        results = []
        for text in request.texts:
            analysis = analyzer.analyze(text)
            results.append({
                "text": text,
                "aspects": [
                    {
                        "aspect": r.aspect,
                        "sentiment": r.sentiment,
                        "confidence": r.confidence
                    }
                    for r in analysis
                ]
            })

        return {
            "model_used": request.model,
            "count": len(request.texts),
            "results": results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch analysis failed: {str(e)}")



if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
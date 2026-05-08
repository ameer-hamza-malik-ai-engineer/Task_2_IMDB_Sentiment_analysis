import re
import string
from pathlib import Path

import joblib
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ── Load pipeline once at startup ────────────────────────────────────────────
MODEL_PATH = Path(__file__).parent / "sentiment_pipeline.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found at '{MODEL_PATH}'. "
        "Run the training notebook cell first to generate it."
    )

_pipeline = joblib.load(MODEL_PATH)
print(f"Pipeline loaded from '{MODEL_PATH}'")


# ── Text cleaning (must match preprocessing used during training) ─────────────
def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)          # strip HTML tags
    text = text.lower()
    text = text.translate(
        str.maketrans("", "", string.punctuation + string.digits)
    )
    return re.sub(r"\s+", " ", text).strip()


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="IMDB Sentiment API",
    description="Predicts sentiment (positive / negative) for movie reviews.",
    version="1.0.0",
)


class ReviewRequest(BaseModel):
    text: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"text": "This film was an absolute masterpiece!"}
            ]
        }
    }


class PredictionResponse(BaseModel):
    label: str
    confidence: float


@app.post("/predict", response_model=PredictionResponse)
def predict(request: ReviewRequest) -> PredictionResponse:
    """
    Predict sentiment for a movie review.

    - **label**: `"positive"` or `"negative"`
    - **confidence**: probability of the predicted class (0 – 1)
    """
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=422, detail="'text' must not be empty.")

    cleaned = _clean(request.text)
    prob = _pipeline.predict_proba([cleaned])[0]   # [P(negative), P(positive)]
    label = "positive" if prob[1] >= 0.5 else "negative"
    confidence = float(round(max(prob), 4))

    return PredictionResponse(label=label, confidence=confidence)


@app.get("/health")
def health() -> dict:
    """Liveness check."""
    return {"status": "ok", "model": MODEL_PATH.name}


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)

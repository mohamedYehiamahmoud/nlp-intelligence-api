from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.inference.classifier import classify_text
from src.inference.summarizer import summarize_text

app = FastAPI(title="Real-Time NLP Intelligence API")


class TextRequest(BaseModel):
    # Reject empty and oversized inputs before they reach a model
    text: str = Field(min_length=1, max_length=20_000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify")
def classify(request: TextRequest):
    return classify_text(request.text)


@app.post("/summarize")
def summarize(request: TextRequest):
    return summarize_text(request.text)

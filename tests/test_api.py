import sys
import types

from fastapi.testclient import TestClient

# Replace the summarizer so tests do not download t5-small
stub = types.ModuleType("src.inference.summarizer")
stub.summarize_text = lambda text: {"summary": "stub"}
sys.modules["src.inference.summarizer"] = stub

from app import app  # noqa: E402
from src.models.train_classifier import weak_label  # noqa: E402

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_classify_returns_label_and_confidence():
    body = client.post("/classify", json={"text": "New software chip announced"}).json()
    assert set(body) == {"label", "confidence"}
    assert 0 <= body["confidence"] <= 1


def test_empty_text_is_rejected():
    assert client.post("/classify", json={"text": ""}).status_code == 422


def test_keywords_match_whole_words_only():
    assert weak_label("He said it would rain") == "general"
    assert weak_label("A new AI model") == "technology"

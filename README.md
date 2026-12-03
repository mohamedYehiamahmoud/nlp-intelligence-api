---
title: Real-Time NLP Intelligence API
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 8000
---

# Real-Time NLP Intelligence API
Text classification and summarization API with /health, /classify, and /summarize endpoints.
Stack: Python, FastAPI, scikit-learn (TF-IDF + logistic regression), Hugging Face Transformers (T5-small), Docker.
Run: docker build -t nlp-intelligence-api . then docker run --rm -p 8000:8000 nlp-intelligence-api

## Tests

    pip install -r requirements.txt -r requirements-dev.txt
    python -m pytest

## Known limitations

- The classifier is a placeholder, not a usable topic model. It was trained on 17 weakly labelled headlines and predicts only `general` or `technology`.
- Its training labels came from substring matching (for example, "ai" inside other words). The labelling code is fixed, but the committed model has not been retrained.
- No evaluation metrics are reported. Next step: retrain on a labelled dataset such as AG News and publish macro-F1 on a held-out set.

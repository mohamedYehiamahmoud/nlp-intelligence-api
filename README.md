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

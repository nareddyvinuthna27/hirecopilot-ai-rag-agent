# HireCopilot AI — RAG-Based HR Screener & Workflow Agent

A lightweight full-stack HR Automation & AI Copilot built with **Python, FastAPI, SQLite, HTML/CSS/JavaScript, TF-IDF RAG, and Google Gemini API** (with an automatic deterministic fallback for offline testing).

## Features
- **4-Step Autonomous Screening Agent (`POST /api/screen`):**
  1. Extracts & normalizes technical skills from job descriptions and candidate resumes.
  2. Retrieves matching hiring rubric sections via **TF-IDF + Cosine Similarity RAG** (`app/rag.py`).
  3. Evaluates candidate fit (`0–100`), assigns `SHORTLIST` / `REVIEW` / `REJECT`, and generates 3 tailored interview questions using **Google Gemini API** (`app/llm_client.py`) with offline deterministic fallback.
  4. Persists structured screening records and audit logs to **SQLite** (`app/database.py`).
- **HR Policy RAG Copilot (`POST /api/ask-rag`):** Answers internship, leave, onboarding, and AI governance questions strictly grounded in retrieved policy chunks with similarity scores.
- **Interactive Web Dashboard (`GET /`):** Clean HTML5/CSS3/Vanilla JavaScript UI backed by FastAPI REST endpoints and Swagger docs (`/docs`).

## Project Structure
```text
acevector-hr-copilot/
├── app/
│   ├── agent.py          # 4-step HR screening agent + RAG Q&A orchestrator
│   ├── database.py       # SQLite schema & parameterized CRUD operations
│   ├── llm_client.py     # Gemini 2.5 Flash REST client + offline fallback
│   ├── main.py           # FastAPI endpoints & HTML UI server
│   └── rag.py            # Document chunking + TF-IDF cosine similarity retriever
├── data/
│   └── hr_knowledge_base.txt
├── static/
│   └── index.html
├── tests/
│   └── verify_app.py
└── requirements.txt
```

## Run Locally
```bash
pip install -r requirements.txt
# Optional: set your Gemini key for live LLM mode (works offline in fallback mode too)
set GEMINI_API_KEY=your_key_here
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000` (UI) or `http://127.0.0.1:8000/docs` (Swagger API docs).

## Run Verification Tests
```bash
python tests/verify_app.py
```

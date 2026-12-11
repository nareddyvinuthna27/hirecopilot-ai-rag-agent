"""FastAPI application exposing the HireCopilot AI screening agent and HR RAG endpoints."""

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.agent import answer_hr_question, run_hiring_agent
from app.database import init_db, list_screenings

BASE_DIR = Path(__file__).resolve().parent.parent
UI_PATH = BASE_DIR / "static" / "index.html"

app = FastAPI(
    title="HireCopilot AI — HR Screening Agent & RAG Copilot",
    description="FastAPI + SQLite + TF-IDF RAG + Gemini LLM agent workflow for ATS screening and HR Q&A.",
    version="1.0.0",
)


class ScreenRequest(BaseModel):
    candidate_name: str = Field(..., min_length=1, max_length=120)
    role_title: str = Field(default="AI Software Developer", min_length=1, max_length=120)
    job_description: str = Field(..., min_length=10)
    resume_text: str = Field(..., min_length=10)


class RagQuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    if not UI_PATH.exists():
        raise HTTPException(status_code=404, detail="UI file not found.")
    return HTMLResponse(UI_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "hirecopilot-ai"}


@app.post("/api/screen")
def screen_candidate(payload: ScreenRequest) -> dict:
    return run_hiring_agent(
        candidate_name=payload.candidate_name,
        role_title=payload.role_title,
        job_description=payload.job_description,
        resume_text=payload.resume_text,
    )


@app.post("/api/ask-rag")
def ask_rag(payload: RagQuestionRequest) -> dict:
    return answer_hr_question(payload.question)


@app.get("/api/candidates")
def get_candidates(limit: int = 20) -> dict:
    records = list_screenings(limit=max(1, min(100, limit)))
    return {"count": len(records), "candidates": records}

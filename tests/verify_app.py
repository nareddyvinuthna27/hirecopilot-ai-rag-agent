"""End-to-end verification tests for HireCopilot AI FastAPI routes, RAG, Agent, and SQLite."""

import json
import sys
import tempfile
from pathlib import Path
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app.agent as agent_mod
import app.database as db_mod
import app.main as main_mod
from app.agent import answer_hr_question, run_hiring_agent


def run_all_checks() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = Path(tmpdir) / "test_hirecopilot.db"
        orig_db_mod_path = db_mod.DB_PATH
        orig_agent_db_path = agent_mod.DB_PATH
        orig_save = agent_mod.save_screening
        orig_list = db_mod.list_screenings

        db_mod.DB_PATH = tmp_db
        agent_mod.DB_PATH = tmp_db
        agent_mod.save_screening = lambda rec, db_path=tmp_db: orig_save(rec, db_path=tmp_db)
        main_mod.init_db = lambda db_path=tmp_db: db_mod.init_db(db_path=tmp_db)
        main_mod.list_screenings = lambda limit=20, db_path=tmp_db: orig_list(limit=limit, db_path=tmp_db)

        try:
            # 1. Agent strong vs weak candidate + SQLite persistence
            res_strong = run_hiring_agent(
                candidate_name="Nareddy Vinuthna",
                role_title="AI Software Developer",
                job_description="Python, FastAPI, REST APIs, SQL, LLMs, Gemini, RAG, AI Agents, Git",
                resume_text=(
                    "B.Tech CSE engineer experienced in Python, FastAPI, REST APIs, SQL, MySQL, "
                    "Gemini LLM integration, RAG pipelines, AI Agents, HTML, CSS, JavaScript, and Git."
                ),
                db_path=tmp_db,
            )
            assert res_strong["match_score"] >= 75
            assert res_strong["decision"] == "SHORTLIST"
            assert len(res_strong["workflow_trace"]) == 4
            assert len(res_strong["rag_evidence"]) >= 1
            assert len(res_strong["interview_questions"]) == 3

            res_weak = run_hiring_agent(
                candidate_name="Sample Applicant",
                role_title="AI Software Developer",
                job_description="Python, FastAPI, REST APIs, SQL, LLMs, Gemini, RAG, AI Agents, Git",
                resume_text="Worked on Python scripts and basic SQL queries.",
                db_path=tmp_db,
            )
            assert res_weak["decision"] in ("REVIEW", "REJECT")

            rag_direct = answer_hr_question("What is the academic exam leave policy for interns?")
            assert len(rag_direct["citations"]) >= 1
            assert "exam leave" in rag_direct["answer"].lower() or "7 days" in rag_direct["answer"].lower()

            # 2. FastAPI endpoint & Pydantic validation checks
            home_resp = main_mod.serve_ui()
            assert home_resp.status_code == 200
            assert "HireCopilot AI" in home_resp.body.decode("utf-8")

            assert main_mod.health()["status"] == "ok"

            scr_payload = main_mod.ScreenRequest(
                candidate_name="Vinuthna API Test",
                role_title="AI Software Developer",
                job_description="Python, FastAPI, REST APIs, SQL, LLMs, Gemini, RAG, AI Agents, Git",
                resume_text="Built FastAPI services, SQLite databases, Gemini LLM prompts, RAG pipelines, AI Agents, Git.",
            )
            scr_out = main_mod.screen_candidate(scr_payload)
            assert scr_out["decision"] == "SHORTLIST"

            rag_payload = main_mod.RagQuestionRequest(
                question="What are the ATS resume screening score thresholds?"
            )
            rag_out = main_mod.ask_rag(rag_payload)
            assert len(rag_out["citations"]) >= 1

            hist_out = main_mod.get_candidates(limit=10)
            assert hist_out["count"] == 3

            # Verify Pydantic validation rejects short question (< 3 chars)
            rejected = False
            try:
                main_mod.RagQuestionRequest(question="hi")
            except ValidationError:
                rejected = True
            assert rejected, "Expected ValidationError for too-short RAG question"

            # Verify OpenAPI schema generation works cleanly
            openapi = main_mod.app.openapi()
            assert "/api/screen" in openapi["paths"]
            assert "/api/ask-rag" in openapi["paths"]
            assert "/api/candidates" in openapi["paths"]

            print("ALL VERIFICATION CHECKS PASSED:", json.dumps({
                "strong_score": res_strong["match_score"],
                "strong_decision": res_strong["decision"],
                "weak_score": res_weak["match_score"],
                "weak_decision": res_weak["decision"],
                "api_screen_score": scr_out["match_score"],
                "rag_policy_chunk": rag_out["citations"][0]["title"],
                "rag_cosine": rag_out["citations"][0]["similarity"],
                "sqlite_saved_rows": hist_out["count"],
                "openapi_routes": len(openapi["paths"]),
            }))
        finally:
            db_mod.DB_PATH = orig_db_mod_path
            agent_mod.DB_PATH = orig_agent_db_path


if __name__ == "__main__":
    run_all_checks()

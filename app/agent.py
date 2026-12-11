"""Multi-step HR AI Agent orchestrating skill parsing, RAG retrieval, LLM scoring, and SQL logging."""

import re
from pathlib import Path
from typing import Any

from app.database import DB_PATH, save_screening
from app.llm_client import call_gemini_json, call_gemini_text
from app.rag import KB_PATH, RetrievedChunk, retrieve_top_chunks

KNOWN_SKILLS = [
    "python",
    "javascript",
    "java",
    "sql",
    "mysql",
    "postgresql",
    "sqlite",
    "fastapi",
    "flask",
    "django",
    "rest api",
    "rest apis",
    "html",
    "css",
    "llm",
    "llms",
    "gemini",
    "openai",
    "claude",
    "rag",
    "langchain",
    "ai agents",
    "prompt engineering",
    "git",
    "docker",
    "scikit-learn",
    "pandas",
]


SKILL_IMPLICATIONS: dict[str, list[str]] = {
    "mysql": ["sql"],
    "postgresql": ["sql"],
    "sqlite": ["sql"],
    "fastapi": ["python", "rest api"],
    "flask": ["python"],
    "django": ["python"],
    "gemini": ["llm"],
    "openai": ["llm"],
    "claude": ["llm"],
}


def _normalize_skill(skill: str) -> str:
    aliases = {"rest apis": "rest api", "llms": "llm"}
    return aliases.get(skill.lower(), skill.lower())


def extract_skills(text: str) -> list[str]:
    """Extract normalized technical keywords (and clear parent skills) from text."""
    lowered = text.lower()
    found: list[str] = []
    seen: set[str] = set()

    def _add(skill_name: str) -> None:
        if skill_name not in seen:
            seen.add(skill_name)
            found.append(skill_name)

    for skill in KNOWN_SKILLS:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, lowered):
            norm = _normalize_skill(skill)
            _add(norm)
            for parent in SKILL_IMPLICATIONS.get(norm, []):
                _add(parent)
    return found


def _chunks_to_dicts(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": c.chunk_id,
            "title": c.title,
            "similarity": c.similarity,
            "snippet": c.content[:240] + ("..." if len(c.content) > 240 else ""),
        }
        for c in chunks
    ]


def _decide_bucket(score: int) -> str:
    if score >= 75:
        return "SHORTLIST"
    if score >= 50:
        return "REVIEW"
    return "REJECT"


def _build_local_questions(matched: list[str], missing: list[str]) -> list[str]:
    questions = []
    if "rag" in matched or "llm" in matched:
        questions.append(
            "How do you prevent LLM hallucinations when grounding answers with retrieved RAG chunks?"
        )
    if "fastapi" in matched or "rest api" in matched:
        questions.append(
            "How did you structure validation, error handling, and database persistence in your FastAPI endpoints?"
        )
    if "sql" in matched or "sqlite" in matched or "mysql" in matched:
        questions.append(
            "Write a SQL query to rank top candidates per role and filter scores above the shortlist threshold."
        )
    if missing:
        questions.append(
            f"We noticed limited hands-on mention of {', '.join(missing[:3])}; how would you integrate them into this workflow?"
        )
    while len(questions) < 3:
        questions.append(
            "Walk us through a debugging or latency bottleneck you solved in a recent Python project."
        )
    return questions[:3]


def run_hiring_agent(
    candidate_name: str,
    role_title: str,
    job_description: str,
    resume_text: str,
    db_path: Path = DB_PATH,
    kb_path: Path = KB_PATH,
) -> dict[str, Any]:
    """Execute the 4-step HR screening agent workflow and persist the result in SQLite."""
    # Step 1: Parse skills from Job Description and Candidate Resume
    jd_skills = extract_skills(job_description)
    resume_skills = extract_skills(resume_text)
    matched_skills = [s for s in jd_skills if s in resume_skills]
    missing_skills = [s for s in jd_skills if s not in resume_skills]

    # Step 2: Retrieve relevant HR rubric & screening policy chunks via RAG
    rag_query = f"{role_title} screening rubric requirements {job_description}"
    chunks = retrieve_top_chunks(rag_query, top_k=2, kb_path=kb_path)
    rag_context = "\n\n".join(c.content for c in chunks)

    # Step 3: Evaluate fit using Gemini API (or deterministic rubric scoring if offline)
    prompt = (
        "You are an objective HR engineering screener. Evaluate the candidate ONLY using "
        "the HR Rubric and Job Description below. Return valid JSON with keys: "
        'match_score (int 0-100), decision ("SHORTLIST"|"REVIEW"|"REJECT"), '
        'summary (2 concise sentences), interview_questions (list of 3 short technical questions).\n\n'
        f"HR RUBRIC:\n{rag_context}\n\n"
        f"ROLE: {role_title}\nJOB DESCRIPTION:\n{job_description}\n\n"
        f"CANDIDATE ({candidate_name}) RESUME:\n{resume_text}"
    )
    llm_result = call_gemini_json(prompt)

    if llm_result and isinstance(llm_result.get("match_score"), (int, float)):
        score = max(0, min(100, int(llm_result["match_score"])))
        decision = str(llm_result.get("decision") or _decide_bucket(score)).upper()
        summary = str(llm_result.get("summary") or "Evaluated against retrieved HR rubric.")
        questions = list(llm_result.get("interview_questions") or _build_local_questions(matched_skills, missing_skills))
        llm_mode = "gemini_api"
    else:
        ratio = (len(matched_skills) / len(jd_skills)) if jd_skills else 0.5
        score = max(15, min(98, round(ratio * 100)))
        decision = _decide_bucket(score)
        matched_str = ", ".join(matched_skills) if matched_skills else "general fundamentals"
        missing_str = ", ".join(missing_skills) if missing_skills else "none"
        summary = (
            f"Candidate matched {len(matched_skills)}/{max(1, len(jd_skills))} target skills "
            f"({matched_str}) against retrieved HR rubric thresholds; missing focus areas: {missing_str}."
        )
        questions = _build_local_questions(matched_skills, missing_skills)
        llm_mode = "local_fallback"

    rag_evidence = _chunks_to_dicts(chunks)
    record = {
        "candidate_name": candidate_name.strip(),
        "role_title": role_title.strip(),
        "match_score": score,
        "decision": decision,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "summary": summary,
        "interview_questions": questions[:3],
        "rag_evidence": rag_evidence,
        "llm_mode": llm_mode,
    }

    # Step 4: Save structured audit log to SQLite database
    record_id = save_screening(record, db_path=db_path)

    return {
        "id": record_id,
        **record,
        "workflow_trace": [
            f"Step 1 (Skill Extraction): Found {len(resume_skills)} candidate skills vs {len(jd_skills)} JD requirements.",
            f"Step 2 (RAG Retrieval): Retrieved top {len(chunks)} HR rubric chunks via TF-IDF cosine similarity.",
            f"Step 3 (LLM Reasoning [{llm_mode}]): Scored {score}/100 -> {decision} and generated 3 tailored questions.",
            f"Step 4 (SQL Persistence): Saved candidate evaluation record #{record_id} to SQLite.",
        ],
    }


def answer_hr_question(question: str, kb_path: Path = KB_PATH) -> dict[str, Any]:
    """Answer an HR or onboarding question strictly grounded in retrieved RAG chunks."""
    chunks = retrieve_top_chunks(question, top_k=2, kb_path=kb_path)
    if not chunks or chunks[0].similarity == 0.0:
        return {
            "question": question,
            "answer": "No matching policy found in the HR knowledge base for that query.",
            "llm_mode": "local_fallback",
            "citations": [],
        }

    context = "\n\n".join(c.content for c in chunks)
    prompt = (
        "Answer the HR question in 2-4 crisp sentences using ONLY the policy context below. "
        "Do not invent rules outside the context.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}"
    )
    gemini_answer = call_gemini_text(prompt)
    if gemini_answer:
        answer = gemini_answer
        llm_mode = "gemini_api"
    else:
        answer = f"Based on [{chunks[0].title}]: {chunks[0].content}"
        llm_mode = "local_fallback"

    return {
        "question": question,
        "answer": answer,
        "llm_mode": llm_mode,
        "citations": _chunks_to_dicts(chunks),
    }

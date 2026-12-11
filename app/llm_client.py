"""Gemini LLM integration with deterministic offline fallback for local demos."""

import json
import os
import re
from typing import Any
import requests

GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/"
    "models/gemini-2.5-flash:generateContent"
)


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def call_gemini_json(prompt: str, api_key: str | None = None) -> dict[str, Any] | None:
    """Send a prompt to Gemini REST API and parse structured JSON, or return None on failure."""
    key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        return None

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }
    try:
        resp = requests.post(
            f"{GEMINI_ENDPOINT}?key={key}",
            json=payload,
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(_strip_code_fences(raw_text))
    except (requests.RequestException, KeyError, IndexError, ValueError):
        return None


def call_gemini_text(prompt: str, api_key: str | None = None) -> str | None:
    """Send a prompt to Gemini REST API and return plain text, or None if unavailable."""
    key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        return None

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }
    try:
        resp = requests.post(
            f"{GEMINI_ENDPOINT}?key={key}",
            json=payload,
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (requests.RequestException, KeyError, IndexError, ValueError):
        return None

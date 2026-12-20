"""Configurable policy-grounded LLM providers for HRCompassAI."""
from __future__ import annotations
import re
from typing import List, Dict, Any

from config import (
    LLM_PROVIDER, OPENAI_API_KEY, OPENAI_MODEL, OLLAMA_BASE_URL,
    OLLAMA_MODEL, OLLAMA_TEMPERATURE, OLLAMA_TIMEOUT, OLLAMA_RETRIES,
)
from utils import build_strict_prompt


def _post_process_answer(answer: str) -> str:
    if not answer:
        return ""
    answer = answer.replace("\r\n", "\n").replace("\r", "\n")
    answer = re.sub(r"\n{3,}", "\n\n", answer)
    answer = re.sub(r"[ \t]+", " ", answer)
    answer = re.sub(r" *\n *", "\n", answer).strip()
    answer = re.sub(r"^(Answer:\s*)", "", answer, flags=re.IGNORECASE)
    return re.sub(r"\.([A-Z])", r". \1", answer)


def answer_with_ollama(context: str, question: str) -> str:
    import requests
    prompt = build_strict_prompt(context, question)
    payload = {
        "model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
        "options": {"temperature": OLLAMA_TEMPERATURE, "num_predict": 400},
    }
    for attempt in range(OLLAMA_RETRIES):
        try:
            response = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=OLLAMA_TIMEOUT
            )
            response.raise_for_status()
            return _post_process_answer(response.json().get("response", ""))
        except requests.exceptions.RequestException as exc:
            if attempt == OLLAMA_RETRIES - 1:
                return f"Error: LLM service unavailable ({exc.__class__.__name__})"
    return "Error: LLM request failed"


def answer_with_openai(context: str, question: str) -> str:
    if not OPENAI_API_KEY:
        return "Error: OPENAI_API_KEY is not configured"
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": build_strict_prompt(context, question)}],
            temperature=OLLAMA_TEMPERATURE,
            max_tokens=500,
        )
        return _post_process_answer(response.choices[0].message.content or "")
    except Exception as exc:
        return f"Error: LLM request failed ({exc.__class__.__name__})"


def generate_answer(question: str, results: List[Dict[str, Any]], context: str) -> str:
    if not context:
        return "Not available in policy"
    if LLM_PROVIDER == "openai":
        return answer_with_openai(context, question)
    if LLM_PROVIDER == "ollama":
        return answer_with_ollama(context, question)
    return f"Error: Unsupported LLM_PROVIDER '{LLM_PROVIDER}'"

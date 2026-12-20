"""Policy-grounded answer providers, including a no-network extractive mode."""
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


def answer_with_extracts(context: str, question: str) -> str:
    """Select only strongly relevant complete sentences from retrieved policy context."""
    sentences = [
        re.sub(r"\s+", " ", part).strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", context)
        if part.strip()
    ]
    stop = {"what", "which", "when", "where", "does", "do", "the", "and", "for", "are", "is", "how", "can", "about", "our", "your", "with", "from", "that"}
    terms = {word for word in re.findall(r"[a-z0-9]+", question.lower()) if len(word) > 2 and word not in stop}
    ranked = []
    for position, sentence in enumerate(sentences):
        if sentence.lower().startswith("[source:"):
            continue
        words = set(re.findall(r"[a-z0-9]+", sentence.lower()))
        overlap = len(terms & words)
        if overlap:
            score = overlap / max(1, len(terms))
            ranked.append((score, overlap, -position, sentence))
    if not ranked:
        return "Not available in policy"

    # Avoid padding an answer with loosely related sentences that happen to
    # share generic terms such as "employees" or "eligible". Keep only sentences
    # with substantial coverage of the question's meaningful terms.
    best_score = max(row[0] for row in ranked)
    selected = [
        row[3] for row in sorted(ranked, reverse=True)
        if row[0] >= max(0.5, best_score * 0.65)
    ][:3]
    if not selected:
        return "Not available in policy"
    return _post_process_answer(" ".join(selected))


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

    if LLM_PROVIDER == "extractive":
        return answer_with_extracts(context, question)

    if LLM_PROVIDER in {"openai", "ollama"}:
        provider_answer = (
            answer_with_openai(context, question)
            if LLM_PROVIDER == "openai"
            else answer_with_ollama(context, question)
        )
        if not provider_answer.startswith("Error:"):
            return provider_answer

        # Keep policy Q&A available when a remote/local generation provider is
        # temporarily unavailable (for example, exhausted API credits). The
        # fallback uses only retrieved policy sentences and never adds facts.
        fallback_answer = answer_with_extracts(context, question)
        if fallback_answer != "Not available in policy":
            return fallback_answer
        return provider_answer

    return f"Error: Unsupported LLM_PROVIDER '{LLM_PROVIDER}'"

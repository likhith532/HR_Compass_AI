"""Policy-grounded answer providers, including a no-network extractive mode."""
from __future__ import annotations
import re
from typing import List, Dict, Any

from config import (
    LLM_PROVIDER, OPENAI_API_KEY, OPENAI_MODEL, OLLAMA_BASE_URL,
    OLLAMA_MODEL, OLLAMA_TEMPERATURE, OLLAMA_TIMEOUT, OLLAMA_RETRIES,
)
from utils import build_strict_prompt

_NOT_AVAILABLE = "Not available in policy"
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "can", "could", "do", "does",
    "for", "from", "get", "give", "how", "i", "in", "is", "it", "me", "my",
    "of", "on", "or", "our", "please", "the", "their", "them", "there", "these",
    "they", "this", "to", "us", "was", "we", "what", "when", "where", "which",
    "who", "why", "with", "would", "you", "your",
}
_ALIASES = {"criteria": "criterion", "reviews": "review", "days": "day", "entitled": "entitlement"}


def _post_process_answer(answer: str) -> str:
    if not answer:
        return ""
    answer = answer.replace("\r\n", "\n").replace("\r", "\n")
    answer = re.sub(r"\n{3,}", "\n\n", answer)
    answer = re.sub(r"[ \t]+", " ", answer)
    answer = re.sub(r" *\n *", "\n", answer).strip()
    answer = re.sub(r"^(Answer:\s*)", "", answer, flags=re.IGNORECASE)
    return re.sub(r"\.([A-Z])", r". \1", answer)


def _meaningful_terms(value: str) -> set[str]:
    return {
        _ALIASES.get(word, word)
        for word in re.findall(r"[a-z0-9]+", value.lower())
        if len(word) > 1 and word not in _STOP_WORDS
    }


def answer_with_extracts(context: str, question: str) -> str:
    """Return only complete, policy sentences with meaningful query coverage."""
    sentences = [
        re.sub(r"\s+", " ", part).strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", context)
        if part.strip()
    ]
    terms = _meaningful_terms(question)
    if not terms:
        return _NOT_AVAILABLE

    ranked = []
    for position, sentence in enumerate(sentences):
        if sentence.lower().startswith("[source:"):
            continue
        if re.search(r"sample hr policy document|^company:|^document:|={8,}", sentence, re.I):
            continue
        words = _meaningful_terms(sentence)
        normalized_question = " ".join(re.findall(r"[a-z0-9]+", question.lower()))
        normalized_sentence = " ".join(re.findall(r"[a-z0-9]+", sentence.lower()))
        if "performance review" in normalized_question and "performance review" not in normalized_sentence:
            continue
        overlap = len(terms & words)
        coverage = overlap / len(terms)
        if overlap:
            ranked.append((coverage, overlap, -position, sentence))

    if not ranked:
        return _NOT_AVAILABLE
    best_coverage = max(row[0] for row in ranked)
    # One matching generic word is not enough to establish that a policy
    # sentence answers a multi-part question.
    minimum = 0.5 if len(terms) <= 2 else 0.34
    selected = [
        row[3] for row in sorted(ranked, reverse=True)
        if row[0] >= max(minimum, best_coverage * 0.75)
    ][:3]
    if not selected:
        return _NOT_AVAILABLE
    return _post_process_answer(" ".join(selected))


def _looks_like_document_dump(answer: str) -> bool:
    if not answer:
        return True
    if re.search(r"sample hr policy document|={8,}|\bDOCUMENT:\s|\bCOMPANY:\s", answer, re.I):
        return True
    return len(answer) > 420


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
        return _NOT_AVAILABLE

    if LLM_PROVIDER == "extractive":
        return answer_with_extracts(context, question)

    if LLM_PROVIDER in {"openai", "ollama"}:
        provider_answer = (
            answer_with_openai(context, question)
            if LLM_PROVIDER == "openai"
            else answer_with_ollama(context, question)
        )
        if not provider_answer.startswith("Error:") and not _looks_like_document_dump(provider_answer):
            return provider_answer

        # Fall back to evidence-only extraction if generation fails or echoes
        # a raw document chunk. This keeps the answer concise and grounded.
        fallback_answer = answer_with_extracts(context, question)
        if fallback_answer != _NOT_AVAILABLE:
            return fallback_answer
        return _NOT_AVAILABLE if not provider_answer.startswith("Error:") else provider_answer

    return f"Error: Unsupported LLM_PROVIDER '{LLM_PROVIDER}'"

import json
from pathlib import Path

from retriever import retrieve_chunks
from system_llm import answer_with_extracts, generate_answer
from utils import build_context


def test_extractive_answer_uses_only_matching_policy_sentences():
    context = ("[Source: handbook.txt | Page: 2]\nEmployees are eligible for 12 days of sick leave each year. "
               "Unused sick leave cannot be carried forward. The company provides health insurance to eligible employees.")
    answer = answer_with_extracts(context, "How many days of sick leave are employees eligible for?")
    assert "12 days of sick leave" in answer and "health insurance" not in answer


def test_annual_leave_entitlement_excludes_neighboring_leave_topics():
    context = ("[Source: HR_Policy_Manual.txt | Page: 1]\nSECTION 1: LEAVE POLICY. "
      "1.1 Annual Leave Employees are entitled to 21 days of paid annual leave per calendar year. "
      "Leave must be applied for at least 7 days in advance using the HR portal. "
      "Unused annual leave can be carried forward up to a maximum of 10 days into the next calendar year. "
      "1.2 Sick Leave Employees are entitled to 12 days of paid sick leave per year. "
      "A medical certificate from a registered physician is required for sick leave exceeding 3 consecutive days. "
      "1.5 Casual Leave Employees are entitled to 6 days of casual leave per year.")
    answer = answer_with_extracts(context, "How many annual leave days are employees entitled to per year?")
    assert "21 days" in answer
    assert "12 days" not in answer and "6 days of casual leave" not in answer


def test_annual_leave_multi_part_answer_includes_entitlement_and_carry_forward():
    context = ("[Source: HR_Policy_Manual.txt | Page: 1]\n"
      "1.1 Annual Leave Employees are entitled to 21 days of paid annual leave per calendar year. "
      "Leave must be applied for at least 7 days in advance using the HR portal. "
      "Unused annual leave can be carried forward up to a maximum of 10 days into the next calendar year. "
      "1.2 Sick Leave Employees are entitled to 12 days of paid sick leave per year.")
    answer = answer_with_extracts(context, "What are the annual leave entitlement and carry-forward rules?")
    assert "21 days" in answer and "10 days" in answer
    assert "12 days of paid sick leave" not in answer


def test_sick_leave_question_excludes_paternity_and_casual_leave():
    context = ("[Source: handbook.txt | Page: 1]\n"
      "1.2 Sick Leave Employees are entitled to 12 days of paid sick leave per year. "
      "A medical certificate from a registered physician is required for sick leave exceeding 3 consecutive days. "
      "1.4 Paternity Leave Male employees are entitled to 7 days of paid paternity leave. "
      "1.5 Casual Leave Employees are entitled to 6 days of casual leave per year.")
    answer = answer_with_extracts(context, "How many paid sick leave days are employees entitled to, and when is a medical certificate required?")
    assert "12 days of paid sick leave" in answer and "medical certificate" in answer
    assert "paternity leave" not in answer and "casual leave" not in answer


def test_extractive_answer_refuses_when_policy_has_no_answer():
    assert answer_with_extracts("[Source: handbook.txt | Page: 1]\nEmployees must follow attendance policy.",
      "What is the international travel reimbursement limit?") == "Not available in policy"


def test_performance_review_question_does_not_match_promotion_only_policy():
    context = ("[Source: HR_Policy_Manual.txt | Page: 1]\nPromotions are performance-driven and require a minimum "
      "of 2 years in the current grade, a performance rating of 4+ in the last review cycle, and manager recommendation.")
    assert answer_with_extracts(context, "What are the performance review criteria?") == "Not available in policy"


def test_provider_output_cannot_override_named_policy_evidence(monkeypatch):
    import system_llm
    monkeypatch.setattr(system_llm, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(system_llm, "answer_with_openai", lambda context, question: "Employees receive 12 days of sick leave.")
    context = ("Employees are entitled to 21 days of paid annual leave per calendar year. "
               "Unused annual leave can be carried forward up to a maximum of 10 days.")
    answer = generate_answer("How many annual leave days do employees get?", [], context)
    assert "21 days" in answer and "12 days of sick leave" not in answer


def test_raw_document_dump_from_provider_falls_back_to_concise_extract(monkeypatch):
    import system_llm
    monkeypatch.setattr(system_llm, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(system_llm, "answer_with_openai", lambda context, question: "HRCompassAI — Sample HR Policy Document ===== COMPANY: Acme DOCUMENT: policy")
    context = "[Source: HR_Policy_Manual.txt | Page: 1]\nAnnual Leave Employees are entitled to 21 days of paid annual leave per calendar year."
    answer = generate_answer("How many annual leave days do I get?", [], context)
    assert "21 days" in answer and "HRCompassAI" not in answer


def test_openai_provider_failure_falls_back_to_policy_extracts(monkeypatch):
    import system_llm
    monkeypatch.setattr(system_llm, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(system_llm, "answer_with_openai", lambda context, question: "Error: LLM request failed (RateLimitError)")
    answer = generate_answer("How many annual leave days are employees entitled to?", [],
      "Employees are entitled to 21 days of paid annual leave per calendar year.")
    assert "21 days" in answer


def test_ollama_provider_failure_falls_back_to_policy_extracts(monkeypatch):
    import system_llm
    monkeypatch.setattr(system_llm, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(system_llm, "answer_with_ollama", lambda context, question: "Error: LLM service unavailable (ConnectionError)")
    answer = generate_answer("How many sick leave days are employees entitled to?", [],
      "Employees are entitled to 12 days of paid sick leave per year.")
    assert "12 days" in answer


def test_real_stored_metadata_returns_complete_annual_leave_answer_without_reindexing():
    root = Path(__file__).resolve().parents[1]
    metadata_path = root / 'data' / 'vector_store' / 'hr_metadata.json'
    records = json.loads(metadata_path.read_text(encoding='utf-8'))
    query = 'What are the annual leave entitlement and carry-forward rules?'
    retrieved = retrieve_chunks(query, None, records, top_k=3)
    context = build_context(retrieved, max_chars=4000)
    answer = answer_with_extracts(context, query)
    assert '21 days' in answer
    assert '10 days' in answer
    assert '12 days of paid sick leave' not in answer
    assert '6 days of casual leave' not in answer
    assert 'HRCompassAI' not in answer

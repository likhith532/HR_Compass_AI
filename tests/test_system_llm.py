from system_llm import answer_with_extracts


def test_extractive_answer_uses_only_matching_policy_sentences():
    context = (
        "[Source: handbook.txt | Page: 2]\n"
        "Employees are eligible for 12 days of sick leave each year. "
        "Unused sick leave cannot be carried forward. "
        "The company provides health insurance to eligible employees."
    )
    answer = answer_with_extracts(context, "How many days of sick leave are employees eligible for?")
    assert "12 days of sick leave" in answer
    assert "health insurance" not in answer


def test_extractive_answer_refuses_when_policy_has_no_answer():
    context = "[Source: handbook.txt | Page: 1]\nEmployees must follow the attendance policy."
    assert answer_with_extracts(context, "What is the international travel reimbursement limit?") == "Not available in policy"

def test_openai_provider_failure_falls_back_to_policy_extracts(monkeypatch):
    import system_llm

    monkeypatch.setattr(system_llm, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(
        system_llm, "answer_with_openai",
        lambda context, question: "Error: LLM request failed (RateLimitError)",
    )
    context = "Employees are entitled to 21 days of paid annual leave per calendar year."
    answer = system_llm.generate_answer(
        "How many annual leave days are employees entitled to?", [], context
    )
    assert answer == context


def test_ollama_provider_failure_falls_back_to_policy_extracts(monkeypatch):
    import system_llm

    monkeypatch.setattr(system_llm, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(
        system_llm, "answer_with_ollama",
        lambda context, question: "Error: LLM service unavailable (ConnectionError)",
    )
    context = "Employees are entitled to 12 days of paid sick leave per year."
    answer = system_llm.generate_answer(
        "How many sick leave days are employees entitled to?", [], context
    )
    assert answer == context


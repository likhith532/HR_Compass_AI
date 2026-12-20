from system_llm import answer_with_extracts, generate_answer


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


def test_extractive_answer_returns_annual_leave_entitlement_concisely():
    context = (
        "[Source: HR_Policy_Manual.txt | Page: 1]\n"
        "SECTION 1: LEAVE POLICY. "
        "Annual Leave Employees are entitled to 21 days of paid annual leave per calendar year. "
        "Unused annual leave can be carried forward up to a maximum of 10 days."
    )
    answer = answer_with_extracts(context, "How many annual leave days do I get?")
    assert "21 days" in answer
    assert "maximum of 10 days" in answer
    assert "SECTION 1" not in answer


def test_extractive_answer_refuses_when_policy_has_no_answer():
    context = "[Source: handbook.txt | Page: 1]\nEmployees must follow the attendance policy."
    assert answer_with_extracts(context, "What is the international travel reimbursement limit?") == "Not available in policy"


def test_performance_review_question_does_not_match_promotion_only_policy():
    context = (
        "[Source: HR_Policy_Manual.txt | Page: 1]\n"
        "Promotions are performance-driven and require a minimum of 2 years in the current grade, "
        "a performance rating of 4+ in the last review cycle, and manager recommendation."
    )
    assert answer_with_extracts(context, "What are the performance review criteria?") == "Not available in policy"


def test_raw_document_dump_from_provider_falls_back_to_concise_extract(monkeypatch):
    import system_llm

    monkeypatch.setattr(system_llm, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(
        system_llm, "answer_with_openai",
        lambda context, question: (
            "HRCompassAI — Sample HR Policy Document ================= COMPANY: Acme "
            "DOCUMENT: Employee HR Policy Manual SECTION 1: LEAVE POLICY "
            "Annual Leave Employees are entitled to 21 days of paid annual leave per calendar year."
        ),
    )
    context = (
        "[Source: HR_Policy_Manual.txt | Page: 1]\n"
        "Annual Leave Employees are entitled to 21 days of paid annual leave per calendar year. "
        "Unused annual leave can be carried forward up to a maximum of 10 days."
    )
    answer = generate_answer("How many annual leave days do I get?", [], context)
    assert "21 days" in answer
    assert "HRCompassAI" not in answer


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
    assert "21 days" in answer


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
    assert "12 days" in answer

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

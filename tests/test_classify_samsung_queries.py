from scripts.classify_samsung_queries import classify_query, validate_source_spans


def test_query_term_group_is_distinct_from_exact_gold_overlap():
    labels = classify_query(
        "Samsung Galaxy S24 có hỗ trợ MicroSD không?",
        ["Samsung Galaxy S24 Specifications: Card slot No"],
    )

    assert labels["token_overlap_level"] == "brand_only"
    assert labels["token_overlap_tokens"] == ["galaxy", "s24", "samsung"]
    assert labels["query_latin_term_group"] == "technical_loanword"
    assert labels["query_latin_terms"] == ["microsd"]


def test_non_brand_source_overlap_is_classified_as_technical():
    labels = classify_query("Camera góc rộng là bao nhiêu?", ["MAIN camera 50 MP"])

    assert labels["token_overlap_level"] == "technical_loanword"
    assert "camera" in labels["token_overlap_tokens"]


def test_source_and_answer_must_be_contiguous_spans():
    item = {
        "id": "S09",
        "relevant_id": "chunk_1",
        "evidence_text": "Card slot No",
        "answer": "No",
    }

    assert validate_source_spans(item, {"chunk_1": "MEMORY Card slot No"}) == []
    assert validate_source_spans(
        {**item, "evidence_text": "Card slot ... No"},
        {"chunk_1": "MEMORY Card slot No"},
    )

from backend.app.agentic_rag import _bm25_scores, _candidate_key, _json_from_text


def test_bm25_prefers_matching_passage():
    rows = [
        {"text": "The robotics kit deposit is one thousand rupees."},
        {"text": "The website cohort begins in April."},
    ]
    ranked = _bm25_scores("robotics kit deposit", rows)
    assert ranked
    assert ranked[0][0] == 0


def test_candidate_key_uses_document_page_and_chunk():
    item = {"document_id": "doc-a", "page_number": 2, "chunk_index": 7}
    assert _candidate_key(item) == ("doc-a", 2, 7)


def test_json_parser_handles_markdown_fences():
    parsed = _json_from_text('```json\n{"standalone_query":"fee policy","alternate_queries":[]}\n```')
    assert parsed["standalone_query"] == "fee policy"

from backend.app.agentic_rag import _attach_missing_citations


def test_missing_citations_are_attached_from_matching_sources():
    sources = [
        {
            "reference": "[S1]",
            "file_name": "NavaneethGPT_RAG_Test_Document.pdf",
            "page_number": 4,
            "excerpt": "The refundable kit loan deposit is INR 1,000 and is returned after the kit is checked in.",
        },
        {
            "reference": "[S2]",
            "file_name": "NavaneethGPT_RAG_Test_Document.pdf",
            "page_number": 3,
            "excerpt": "SparkStart Robotics course fee INR 4,800 for six sessions.",
        },
        {
            "reference": "[S3]",
            "file_name": "NavaneethGPT_RAG_Test_Document.pdf",
            "page_number": 2,
            "excerpt": "Leena Das is the Technical Lead and maintains the robotics kits.",
        },
    ]
    draft = (
        "The refundable kit deposit is INR 1,000.\n"
        "Leena Das maintains the robotics kits.\n"
        "SparkStart Robotics costs INR 4,800."
    )
    repaired = _attach_missing_citations(draft, sources)
    assert "INR 1,000. [S1]" in repaired
    assert "Leena Das maintains the robotics kits. [S3]" in repaired
    assert "INR 4,800. [S2]" in repaired


def test_invalid_citation_is_replaced_with_retrieved_source_marker():
    sources = [
        {
            "reference": "[S1]",
            "file_name": "sample.pdf",
            "page_number": 1,
            "excerpt": "SparkStart Robotics costs INR 4,800.",
        }
    ]
    repaired = _attach_missing_citations("SparkStart Robotics costs INR 4,800. [S9]", sources)
    assert "[S1]" in repaired
    assert "[S9]" not in repaired

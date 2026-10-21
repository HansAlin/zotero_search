from zotero_search.pdf import PDF


def test_extract_main_text_keeps_appendix_after_references():
    blocks = [
        {"text": "Abstract", "page": 1},
        {"text": "Main paper text", "page": 2},
        {"text": "References", "page": 8},
        {"text": "A bibliography entry", "page": 8},
        {"text": "Appendix A: Additional observables", "page": 10},
        {"text": "Appendix details", "page": 10},
    ]

    result = PDF("unused.pdf").extract_main_text(blocks)

    assert [block["text"] for block in result] == [
        "Abstract",
        "Main paper text",
        "Appendix A: Additional observables",
        "Appendix details",
    ]


def test_extract_main_text_stops_at_references_without_appendix():
    blocks = [
        {"text": "Abstract", "page": 1},
        {"text": "Main paper text", "page": 2},
        {"text": "References", "page": 8},
        {"text": "A bibliography entry", "page": 8},
    ]

    result = PDF("unused.pdf").extract_main_text(blocks)

    assert [block["text"] for block in result] == ["Abstract", "Main paper text"]


def test_extract_main_text_handles_missing_abstract_and_contents_entry():
    blocks = [
        {"text": "Introduction", "page": 1},
        {"text": "References\n30", "page": 2},
        {"text": "Main paper text", "page": 3},
        {"text": "References", "page": 29},
        {"text": "Bibliography entry", "page": 29},
        {"text": "Appendices", "page": 30},
        {"text": "B\nContainment Regions", "page": 32},
    ]

    result = PDF("unused.pdf").extract_main_text(blocks)

    assert [block["text"] for block in result] == [
        "Introduction",
        "References\n30",
        "Main paper text",
        "Appendices",
        "B\nContainment Regions",
    ]

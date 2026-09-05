import json

import app


def test_paper_paths_ignores_missing_files(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    valid_pdf = pdf_dir / "valid.pdf"
    valid_pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF")

    papers_file = tmp_path / "papers.json"
    papers_file.write_text(
        json.dumps(
            [
                {"paper_id": "aaa111", "path": str(valid_pdf)},
                {"paper_id": "bbb222", "path": str(tmp_path / "missing.pdf")},
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(app, "PAPERS_JSON", papers_file)
    app.PaperPDFHandler._cache = {"mtime": None, "by_id": {}}

    mapping = app.PaperPDFHandler.paper_paths()

    assert mapping == {"aaa111": str(valid_pdf)}

import json

import zotero_search.paper_files as paper_files
from zotero_search.paper_files import PaperPDFHandler


def test_paper_paths_ignores_missing_files(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    valid_pdf = pdf_dir / "valid.pdf"
    valid_pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF")

    # paper_paths() globs collection/*/papers.json relative to the module's
    # ROOT; point it at the tmp directory so only our fixture is seen.
    collection_dir = tmp_path / "collection" / "pdfs"
    collection_dir.mkdir(parents=True)
    papers_file = collection_dir / "papers.json"
    papers_file.write_text(
        json.dumps(
            [
                {"paper_id": "aaa111", "path": str(valid_pdf)},
                {"paper_id": "bbb222", "path": str(tmp_path / "missing.pdf")},
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(paper_files, "ROOT", tmp_path)

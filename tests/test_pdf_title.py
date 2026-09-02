import pymupdf

from zotero_search.pdf import PDF


def test_pdf_title_uses_embedded_metadata(tmp_path):
    pdf_path = tmp_path / "zotero_generated_name.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Example content")
    doc.set_metadata({"title": "Energy Use and Carbon Emissions of LLMs"})
    doc.save(pdf_path)
    doc.close()

    assert PDF(pdf_path).title() == "Energy Use and Carbon Emissions of LLMs"

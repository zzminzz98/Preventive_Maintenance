from pathlib import Path


def test_usability_walkthrough_doc_has_required_sections():
    doc_path = Path("docs/usability_walkthrough.md")
    assert doc_path.exists()
    content = doc_path.read_text(encoding="utf-8")
    for heading in ("## Tasks Evaluated", "## Observations & Feedback", "## Limitations & Follow-Up Items"):
        assert heading in content
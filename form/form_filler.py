"""Retrieve information from the sample documents and map it to a PDF form.

The provided sample PDF has printed prompts rather than AcroForm widgets.  This
module supports both real widget fields and printed prompts, which also makes it
useful with other fillable PDFs.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


FORM_DIR = Path(__file__).resolve().parent
DOCUMENT_DIR = FORM_DIR / "documents"
DEFAULT_PDF = FORM_DIR / "fillable_form.pdf"
DEFAULT_REPORT = FORM_DIR / "field_mapping.json"
DOCUMENT_NAMES = ("sample_personal_info", "sample_resume", "sample_application")

PROMPT_LABELS = {
    "full_name": "Full Name",
    "email": "Email",
    "address": "Address",
    "gender": "Gender",
    "newsletter_subscription": "Newsletter Subscription",
    "comments": "Comments",
    "terms_and_conditions": "Terms and Conditions",
}

FIELD_TERMS = {
    "full_name": "full name applicant name personal information contact",
    "email": "email email address contact details",
    "address": "address current address home mailing location",
    "gender": "gender male female",
    "newsletter_subscription": "newsletter subscription subscribe",
    "comments": "comments additional information skills experience",
    "terms_and_conditions": "terms conditions agreement consent",
}


def _field_id(name: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return value or "unnamed_field"


def analyze_pdf(pdf_path: Path) -> list[dict[str, str]]:
    """Return field IDs and human-readable names from widgets or printed prompts."""
    reader = PdfReader(str(pdf_path))
    fields = reader.get_fields() or {}
    result: list[dict[str, str]] = []
    seen: set[str] = set()

    for name in fields:
        field_id = _field_id(str(name))
        result.append({"id": field_id, "name": str(name).rsplit(".", 1)[-1]})
        seen.add(field_id)

    if result:
        return result

    # Some PDFs are visually fillable but have no AcroForm metadata. Detect
    # their printed labels from page text and preserve the label order.
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    for key, label in PROMPT_LABELS.items():
        if re.search(rf"(?im)^\s*{re.escape(label)}\s*:?\s*$", text):
            result.append({"id": key, "name": label})
            seen.add(key)
    return result


def _load_documents(document_dir: Path) -> dict[str, str]:
    docs = {}
    for name in DOCUMENT_NAMES:
        path = document_dir / f"{name}.txt"
        if path.exists():
            docs[name] = path.read_text(encoding="utf-8")
    return docs


def _retrieve(field_id: str, field_name: str, docs: dict[str, str]) -> tuple[str, str, float]:
    """Use TF-IDF cosine similarity to retrieve the best supporting document."""
    if not docs:
        return "", "", 0.0
    query = FIELD_TERMS.get(field_id, field_name.replace("_", " "))
    names = list(docs)
    corpus = [docs[name] for name in names]
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform([query, *corpus])
    except ValueError:  # Empty or punctuation-only input.
        return "", "", 0.0
    scores = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    best = int(scores.argmax())
    return names[best], corpus[best], float(scores[best])


def _extract(field_id: str, text: str) -> str:
    """Extract values with field-aware patterns, including common label variants."""
    patterns: dict[str, list[str]] = {
        "full_name": [r"(?im)^\s*(?:full\s+name|name)\s*:\s*(.+?)\s*$", r"(?im)^#\s+([A-Z][A-Z ]+)\s*$"],
        "email": [r"(?im)^\s*(?:email(?:\s+address)?)\s*:\s*([\w.+-]+@[\w.-]+\.[A-Za-z]{2,})"],
        "address": [r"(?im)^\s*(?:current\s+address|address)\s*:\s*(.+?)\s*$"],
        "gender": [r"(?im)^\s*gender\s*:\s*(.+?)\s*$"],
    }
    for pattern in patterns.get(field_id, []):
        match = re.search(pattern, text)
        if match:
            value = match.group(1).strip().strip("*_ ")
            if field_id == "full_name":
                value = re.sub(r"\s+", " ", value.title())
            return value
    return ""


def create_report(pdf_path: Path = DEFAULT_PDF, document_dir: Path = DOCUMENT_DIR) -> dict[str, Any]:
    fields = analyze_pdf(pdf_path)
    docs = _load_documents(document_dir)
    total_chars = sum(map(len, docs.values()))
    mapped: dict[str, dict[str, str]] = {}
    unmapped: list[str] = []

    for field in fields:
        field_id, field_name = field["id"], field["name"]
        source, content, _score = _retrieve(field_id, field_name, docs)
        value = _extract(field_id, content)
        # Try other documents if the top TF-IDF document lacks an explicit value.
        if not value:
            for fallback in docs:
                candidate = _extract(field_id, docs[fallback])
                if candidate:
                    source, value = fallback, candidate
                    break
        if value:
            mapped[field_id] = {"field_name": field_name, "value": value, "source": source}
        else:
            unmapped.append(field_id)

    return {
        "pdf_file": pdf_path.name,
        "mapped_fields": mapped,
        "unmapped_fields": unmapped,
        "total_mapped": len(mapped),
        "total_unmapped": len(unmapped),
        "rag_stats": {
            "documents_processed": len(docs),
            "total_chars_processed": total_chars,
            "retrieval_method": "TF-IDF cosine similarity with regex-based extraction",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="PDF form to analyze")
    parser.add_argument("--documents", type=Path, default=DOCUMENT_DIR, help="Directory of source .txt documents")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT, help="JSON report path")
    args = parser.parse_args()
    report = create_report(args.pdf, args.documents)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} ({report['total_mapped']} mapped, {report['total_unmapped']} unmapped)")


if __name__ == "__main__":
    main()

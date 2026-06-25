from pathlib import Path

from docx import Document
from pypdf import PdfReader


class UnsupportedFileError(ValueError):
    pass


def extract_text(path: Path, content_type: str | None = None) -> str:
    suffix = path.suffix.lower()

    if suffix == ".pdf" or content_type == "application/pdf":
        return _extract_pdf(path)
    if suffix == ".docx":
        return _extract_docx(path)
    if suffix in {".txt", ".md", ".csv", ".json", ".html", ".xml"}:
        return path.read_text(encoding="utf-8", errors="ignore")

    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except UnicodeDecodeError as exc:
        raise UnsupportedFileError(f"Unsupported file type: {suffix or content_type}") from exc


def _extract_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(page.strip() for page in pages if page.strip())


def _extract_docx(path: Path) -> str:
    document = Document(str(path))
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs]
    return "\n\n".join(paragraph for paragraph in paragraphs if paragraph)

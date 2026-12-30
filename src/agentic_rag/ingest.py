"""Load uploads (PDF / Markdown / text) and split them into chunks."""

from __future__ import annotations

import io

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agentic_rag.errors import ValidationError

ALLOWED = {".pdf", ".md", ".txt"}


def read_text(filename: str, data: bytes, max_mb: int) -> str:
    if not data:
        raise ValidationError("File is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise ValidationError(f"File is larger than {max_mb} MB.")
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED:
        raise ValidationError(f"Unsupported file type '{ext}'. Upload PDF, Markdown or text.")
    if ext == ".pdf":
        from pypdf import PdfReader

        try:
            text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
        except Exception as exc:
            raise ValidationError(f"Could not read PDF: {exc}") from None
    else:
        text = data.decode("utf-8", errors="replace")
    if not text.strip():
        raise ValidationError("No extractable text found in the file.")
    return text


def split(text: str, size: int, overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=min(overlap, size // 2),
        separators=["\n## ", "\n# ", "\n\n", "\n", ". ", " "],
    )  # fmt: skip
    return [c.strip() for c in splitter.split_text(text) if c.strip()]

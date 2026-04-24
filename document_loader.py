import os
from pathlib import Path

from docx import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document as LCDocument

from config import settings

UPLOAD_DIR = Path(settings.documents_dir)


def _extract_text(file_path: str) -> str:
    doc = Document(file_path)
    parts = []

    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    # Extract table content so admission/transport tables are not missed
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n".join(parts)


def load_and_chunk(file_path: str, source_name: str) -> list[LCDocument]:
    text = _extract_text(file_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.create_documents(
        [text],
        metadatas=[{"source": source_name}],
    )
    return chunks


def scan_folder() -> list[Path]:
    """Return all .docx files present in the upload folder."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(UPLOAD_DIR.glob("*.docx"))


def load_folder_chunks(already_indexed: set[str]) -> list[tuple[str, list[LCDocument]]]:
    """
    Scan UPLOAD_DIR and return (filename, chunks) for every .docx
    that is NOT already in already_indexed.
    """
    results = []
    for docx_path in scan_folder():
        name = docx_path.name
        if name in already_indexed:
            continue
        chunks = load_and_chunk(str(docx_path), source_name=name)
        if chunks:
            results.append((name, chunks))
    return results

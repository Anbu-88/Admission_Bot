import logging
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document as LCDocument

from config import settings

_PARA_TAG = qn("w:p")
_TABLE_TAG = qn("w:tbl")

logger = logging.getLogger(__name__)
UPLOAD_DIR = Path(settings.documents_dir)


def _clean_cell(text: str) -> str:
    return " ".join(text.split())


def _table_lines(table) -> list[str]:
    rows = []
    for row in table.rows:
        seen: list[str] = []
        prev_cell = None
        for cell in row.cells:
            if cell is not prev_cell:
                seen.append(_clean_cell(cell.text))
                prev_cell = cell
        rows.append(seen)
    rows = [row for row in rows if any(row)]
    if not rows:
        return []

    header = rows[0]
    has_header = len(rows) > 1 and sum(1 for cell in header if cell) >= 2
    lines = []

    if has_header:
        lines.append(" | ".join(cell for cell in header if cell))
        data_rows = rows[1:]
    else:
        data_rows = rows

    for row in data_rows:
        cells = []
        for index, cell in enumerate(row):
            if not cell:
                continue
            label = header[index] if has_header and index < len(header) else ""
            cells.append(f"{label}: {cell}" if label else cell)
        if cells:
            lines.append("; ".join(cells))

    return lines


def _extract_text(file_path: str) -> str:
    try:
        doc = Document(file_path)
        parts = []

        table_map = {tbl._element: tbl for tbl in doc.tables}

        for elem in doc.element.body:
            if elem.tag == _PARA_TAG:
                text = Paragraph(elem, doc).text.strip()
                if text:
                    parts.append(text)
            elif elem.tag == _TABLE_TAG and elem in table_map:
                parts.extend(_table_lines(table_map[elem]))

        return "\n".join(parts)
    except Exception as e:
        logger.error(f"Error extracting text from {file_path}: {e}")
        raise


def load_and_chunk(file_path: str, source_name: str) -> list[LCDocument]:
    try:
        text = _extract_text(file_path)
        if not text.strip():
            logger.warning(f"No text extracted from {file_path}")
            return []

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
    except Exception as e:
        logger.error(f"Error loading and chunking {file_path}: {e}")
        raise


def scan_folder() -> list[Path]:
    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        return sorted(UPLOAD_DIR.glob("*.docx"))
    except Exception as e:
        logger.error(f"Error scanning folder: {e}")
        raise


def load_folder_chunks(already_indexed: set[str]) -> list[tuple[str, list[LCDocument]]]:
    try:
        results = []
        for docx_path in scan_folder():
            name = docx_path.name
            if name in already_indexed:
                continue
            chunks = load_and_chunk(str(docx_path), source_name=name)
            if chunks:
                results.append((name, chunks))
        return results
    except Exception as e:
        logger.error(f"Error loading folder chunks: {e}")
        raise

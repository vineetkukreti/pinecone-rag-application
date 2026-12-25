"""
File parser service — extracts text content from multiple file formats.

Supported formats: TXT, PDF, DOCX, XLSX, CSV
Each format has a dedicated parsing function with format-specific optimizations.
"""

import logging
from pathlib import Path

from docx import Document as DocxDocument
from PyPDF2 import PdfReader

from app.services.tabular_parser import decode_text, parse_csv, parse_xlsx

logger = logging.getLogger(__name__)

# Supported file extensions and their MIME types
SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx", ".xlsx", ".csv"}


class FileParserError(Exception):
    """Raised when file parsing fails."""
    pass


def get_file_type(filename: str) -> str:
    """
    Extract and validate the file extension.

    Args:
        filename: Original filename with extension.

    Returns:
        Lowercase file extension without the dot (e.g., 'pdf').

    Raises:
        FileParserError: If the file type is not supported.
    """
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise FileParserError(
            f"Unsupported file type: '{ext}'. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return ext.lstrip(".")


def parse_file(file_path: Path, filename: str) -> str:
    """
    Parse a file and extract its text content.

    Routes to the appropriate parser based on file extension.

    Args:
        file_path: Path to the saved file on disk.
        filename: Original filename (used for type detection).

    Returns:
        Extracted text content as a single string.

    Raises:
        FileParserError: If parsing fails for any reason.
    """
    file_type = get_file_type(filename)

    parsers = {
        "txt": _parse_txt,
        "pdf": _parse_pdf,
        "docx": _parse_docx,
        "xlsx": parse_xlsx,
        "csv": parse_csv,
    }

    parser = parsers.get(file_type)
    if parser is None:
        raise FileParserError(f"No parser available for file type: {file_type}")

    try:
        text = parser(file_path)
    except FileParserError:
        raise
    except Exception as e:
        logger.exception(f"Failed to parse file: {filename}")
        raise FileParserError(f"Error parsing '{filename}': {str(e)}") from e

    # Clean up extracted text
    text = _clean_text(text)

    if not text.strip():
        raise FileParserError(f"No text content could be extracted from '{filename}'.")

    logger.info(f"Parsed '{filename}' ({file_type}): {len(text)} characters extracted.")
    return text


# ─── Format-Specific Parsers ────────────────────────────────────────


def _parse_txt(file_path: Path) -> str:
    """Parse plain text files."""
    return decode_text(file_path.read_bytes())


def _parse_pdf(file_path: Path) -> str:
    """
    Parse PDF files using PyPDF2.
    Extracts text page by page with page markers for context.
    """
    reader = PdfReader(str(file_path))
    if len(reader.pages) == 0:
        raise FileParserError("PDF file contains no pages.")

    pages_text = []
    for i, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()
        if page_text and page_text.strip():
            pages_text.append(f"[Page {i}]\n{page_text.strip()}")

    if not pages_text:
        raise FileParserError("Could not extract text from any page in the PDF.")

    return "\n\n".join(pages_text)


def _parse_docx(file_path: Path) -> str:
    """
    Parse DOCX files using python-docx.
    Preserves paragraph structure and handles tables.
    """
    doc = DocxDocument(str(file_path))
    content_parts = []

    # Extract paragraphs
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            # Preserve heading hierarchy
            if paragraph.style and paragraph.style.name.startswith("Heading"):
                content_parts.append(f"\n{'#' * _heading_level(paragraph.style.name)} {text}\n")
            else:
                content_parts.append(text)

    # Extract tables
    for table_index, table in enumerate(doc.tables, start=1):
        content_parts.append(f"\n[Table {table_index}]")
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            content_parts.append(" | ".join(cells))

    return "\n".join(content_parts)


# ─── Helper Functions ───────────────────────────────────────────


def _heading_level(style_name: str) -> int:
    """Extract heading level from a DOCX style name like 'Heading 2'."""
    try:
        return int(style_name.split()[-1])
    except (ValueError, IndexError):
        return 1


def _clean_text(text: str) -> str:
    """
    Clean extracted text by removing excessive whitespace
    while preserving paragraph structure.
    """
    lines = text.split("\n")
    cleaned_lines = []
    prev_empty = False

    for line in lines:
        # Normalize whitespace within each line
        line = " ".join(line.split())

        if not line:
            if not prev_empty:
                cleaned_lines.append("")
                prev_empty = True
        else:
            cleaned_lines.append(line)
            prev_empty = False

    return "\n".join(cleaned_lines).strip()

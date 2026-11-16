"""
File parser service — extracts text content from multiple file formats.

Supported formats: TXT, PDF, DOCX, XLSX, CSV
Each format has a dedicated parsing function with format-specific optimizations.
"""

import csv
import io
import logging
from pathlib import Path

import pandas as pd
from docx import Document as DocxDocument
from PyPDF2 import PdfReader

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
        "xlsx": _parse_xlsx,
        "csv": _parse_csv,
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
    encodings = ["utf-8", "latin-1", "cp1252"]
    for encoding in encodings:
        try:
            return file_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise FileParserError("Unable to decode text file with supported encodings.")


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


def _parse_xlsx(file_path: Path) -> str:
    """
    Parse XLSX files by converting each sheet into structured text.

    Strategy: Convert tabular data to natural language format so that
    each row retains column headers as context, making chunks semantically
    meaningful for embedding and vector search.

    Example:
        Sheet: Sales Data
        Row 1: Product: Widget A | Quantity: 100 | Revenue: $5000
        Row 2: Product: Widget B | Quantity: 200 | Revenue: $10000
    """
    all_sheets_text = []

    try:
        xlsx_data = pd.read_excel(file_path, sheet_name=None, engine="openpyxl")
    except Exception as e:
        raise FileParserError(f"Failed to read XLSX file: {str(e)}") from e

    for sheet_name, df in xlsx_data.items():
        sheet_text = _dataframe_to_structured_text(df, sheet_name)
        if sheet_text.strip():
            all_sheets_text.append(sheet_text)

    if not all_sheets_text:
        raise FileParserError("No data could be extracted from any sheet in the XLSX file.")

    return "\n\n".join(all_sheets_text)


def _parse_csv(file_path: Path) -> str:
    """
    Parse CSV files by converting rows into structured text.

    Uses the same strategy as XLSX: each row includes column headers
    for semantic context preservation.
    """
    # Detect delimiter
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        sample = f.read(4096)
        try:
            dialect = csv.Sniffer().sniff(sample)
            delimiter = dialect.delimiter
        except csv.Error:
            delimiter = ","

    try:
        df = pd.read_csv(file_path, delimiter=delimiter, encoding="utf-8", on_bad_lines="skip")
    except Exception as e:
        raise FileParserError(f"Failed to read CSV file: {str(e)}") from e

    return _dataframe_to_structured_text(df, "CSV Data")


# ─── Helper Functions ───────────────────────────────────────────


def _dataframe_to_structured_text(df: pd.DataFrame, context_label: str) -> str:
    """
    Convert a pandas DataFrame to structured natural language text.

    Each row is converted to: "Column1: Value1 | Column2: Value2 | ..."
    This ensures every chunk retains column context for meaningful embeddings.

    Args:
        df: The DataFrame to convert.
        context_label: A label for the data source (e.g., sheet name).

    Returns:
        Structured text representation of the DataFrame.
    """
    if df.empty:
        return ""

    # Drop completely empty rows and columns
    df = df.dropna(how="all").dropna(axis=1, how="all")

    if df.empty:
        return ""

    # Clean column names
    columns = [str(col).strip() for col in df.columns]

    lines = [f"[{context_label}]", f"Columns: {', '.join(columns)}", ""]

    for row_index, row in df.iterrows():
        row_parts = []
        for col_name, value in zip(columns, row.values):
            # Skip NaN/empty values
            if pd.isna(value):
                continue
            str_value = str(value).strip()
            if str_value:
                row_parts.append(f"{col_name}: {str_value}")

        if row_parts:
            lines.append(f"Row {row_index + 1}: {' | '.join(row_parts)}")

    return "\n".join(lines)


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

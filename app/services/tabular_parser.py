"""
Tabular parser: turns CSV and XLSX files into labelled text without altering values.

The chatbot quotes this text back to the user, so a value must read the way it
does in the file. Type inference is therefore avoided: "00123" stays "00123" and
the country code "NA" is not treated as missing. A row whose cells cannot be
matched to the header is kept without labels, because a wrong label would become
a wrong answer.
"""

import codecs
import csv
import io
import logging
import re
from datetime import datetime, time
from itertools import islice
from pathlib import Path

from openpyxl import load_workbook

logger = logging.getLogger(__name__)

# Listed in order of preference when two fit the file equally well.
DELIMITERS = (",", ";", "\t", "|")
_SAMPLE_ROWS = 50


def decode_text(data: bytes) -> str:
    """
    Decode a text file: UTF-16 if it has a byte order mark, then UTF-8, then cp1252.

    cp1252 is tried before latin-1 because latin-1 accepts any bytes and would
    turn Windows curly quotes and the euro sign into invisible control characters.
    """
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def parse_csv(file_path: Path) -> str:
    """Convert a CSV file to one labelled line per row."""
    text = decode_text(file_path.read_bytes())
    rows = list(_read_csv(text, detect_delimiter(text)))
    return rows_to_text([row for row in rows if row], "CSV Data", fixed_width=True)


def parse_xlsx(file_path: Path) -> str:
    """Convert each worksheet to one labelled line per row."""
    workbook = load_workbook(file_path, read_only=True, data_only=True)
    try:
        sheets = []
        for sheet in workbook.worksheets:
            # Some exporters record a wrong sheet size, which would hide cells.
            sheet.reset_dimensions()
            rows = [[_cell_text(cell) for cell in row] for row in sheet.iter_rows()]
            sheets.append(rows_to_text(rows, sheet.title))
    finally:
        workbook.close()
    return "\n\n".join(text for text in sheets if text)


def detect_delimiter(text: str) -> str:
    """
    Pick the common delimiter that splits the most sampled rows like the header.

    Falls back to a comma, which leaves a single-column file as one column.
    """
    best, best_score = ",", (0.0, 0)
    for delimiter in DELIMITERS:
        try:
            rows = [row for row in islice(_read_csv(text, delimiter), _SAMPLE_ROWS) if row]
        except csv.Error:
            continue
        if not rows or len(rows[0]) < 2:
            continue
        width = len(rows[0])
        score = (sum(len(row) == width for row in rows) / len(rows), width)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def rows_to_text(rows: list[list[str]], label: str, fixed_width: bool = False) -> str:
    """
    Render rows as "Row N: Header: value | Header: value".

    The first non-blank row is the header. Blank cells, rows and columns are left out.

    Args:
        rows: Cell text, one list per row.
        label: Name of the source, such as the sheet title.
        fixed_width: Set for CSV, where a row longer than the header usually means an
            unquoted delimiter shifted its cells. Such rows are written without labels.
            In a spreadsheet the position is certain, so extra cells get "Column N".
    """
    rows = [[" ".join(cell.split()) for cell in row] for row in rows]
    start = next((i for i, row in enumerate(rows) if any(row)), None)
    if start is None:
        return ""
    header, data = rows[start], rows[start + 1:]

    if fixed_width:
        width = len(header)
        # A trailing delimiter on every data row is a habit of the exporter, not a shift.
        if data and all(len(row) > width and not any(row[width:]) for row in data):
            data = [row[:width] for row in data]
    else:
        width = max(len(row) for row in rows)

    names = _column_names(header, width)
    used = [False] * width
    lines = []
    unmatched = 0
    for number, row in enumerate(data, start=1):
        if not any(row):
            continue
        if len(row) > width:
            unmatched += 1
            lines.append(f"Row {number} (does not match the columns): {' | '.join(row)}")
            continue
        parts = []
        for index, value in enumerate(row):
            if value:
                used[index] = True
                parts.append(f"{names[index]}: {value}")
        lines.append(f"Row {number}: {' | '.join(parts)}")

    if not lines:
        return ""
    if unmatched:
        logger.warning(
            "%s: %d of %d rows have more cells than the header and were kept without labels",
            label, unmatched, len(lines),
        )
    # With no labelled row there is nothing to say which columns are in use.
    columns = [name for name, seen in zip(names, used) if seen or not any(used)]
    return "\n".join([f"[{label}]", f"Columns: {', '.join(columns)}", "", *lines])


def _read_csv(text: str, delimiter: str):
    return csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, skipinitialspace=True
    )


def _column_names(header: list[str], width: int) -> list[str]:
    """Name blank headers by position and number repeated ones, so labels are unambiguous."""
    names, seen = [], {}
    for index in range(width):
        name = (header[index] if index < len(header) else "") or f"Column {index + 1}"
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return names


def _cell_text(cell) -> str:
    """Write a spreadsheet cell the way Excel shows it, for the cases that change meaning."""
    value = cell.value
    if value is None or cell.data_type == "e":  # "e" is a formula error such as #N/A
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        # Excel keeps 15 significant digits: 0.1 + 0.2 is shown as 0.3.
        value = int(value) if value.is_integer() and abs(value) < 1e15 else f"{value:.15g}"
    if isinstance(value, int):
        # IDs are often numbers with a format such as "00000", which shows 123 as 00123.
        if re.fullmatch(r"0+", cell.number_format or ""):
            sign = "-" if value < 0 else ""
            return f"{sign}{abs(value):0{len(cell.number_format)}d}"
        return str(value)
    if isinstance(value, datetime) and value.time() == time() and "h" not in cell.number_format.lower():
        return value.date().isoformat()
    return str(value)

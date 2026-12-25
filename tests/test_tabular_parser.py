"""Tests that CSV and XLSX values reach the chatbot unchanged. All data is made up."""

import importlib
import importlib.util
import sys
from datetime import datetime
from types import ModuleType

import pytest

pytest.importorskip("openpyxl")
from openpyxl import Workbook

from app.services.tabular_parser import decode_text, detect_delimiter, parse_csv, parse_xlsx


@pytest.fixture
def csv_lines(tmp_path):
    """Parse CSV content and return the lines after the "[CSV Data]" label."""

    def parse(content, encoding="utf-8"):
        path = tmp_path / "data.csv"
        path.write_bytes(content.encode(encoding))
        return [line for line in parse_csv(path).split("\n")[1:] if line]

    return parse


@pytest.fixture
def xlsx_text(tmp_path):
    def parse(rows, formats=None):
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Data"
        for row in rows:
            sheet.append(row)
        for cell, number_format in (formats or {}).items():
            sheet[cell].number_format = number_format
        path = tmp_path / "data.xlsx"
        workbook.save(path)
        return parse_xlsx(path)

    return parse


# ─── CSV ─────────────────────────────────────────────────────────────


def test_csv_keeps_leading_zeros_and_na(csv_lines):
    assert csv_lines("id,phone,country\n00123,0301234567,NA\n1.50,1e5,null\n") == [
        "Columns: id, phone, country",
        "Row 1: id: 00123 | phone: 0301234567 | country: NA",
        "Row 2: id: 1.50 | phone: 1e5 | country: null",
    ]


def test_csv_blank_cell_does_not_change_other_numbers(csv_lines):
    # pandas turned this column into floats, so 1 was indexed as 1.0.
    assert csv_lines("name,qty\nA,1\nB,\n")[1:] == ["Row 1: name: A | qty: 1", "Row 2: name: B"]


def test_csv_malformed_row_is_kept_without_labels(csv_lines, caplog):
    # csv.Sniffer guessed the letter "a" as the delimiter of this file.
    assert csv_lines("name,age\nana,1\nSmith, John,2\nmaya,4\n") == [
        "Columns: name, age",
        "Row 1: name: ana | age: 1",
        "Row 2 (does not match the columns): Smith | John | 2",
        "Row 3: name: maya | age: 4",
    ]
    assert "1 of 3 rows" in caplog.text


def test_csv_extra_cell_on_every_row_never_shifts_labels(csv_lines):
    # pandas used the first column as an index here and labelled 2 as "a".
    assert csv_lines("a,b\n1,2,3\n4,5,6\n") == [
        "Columns: a, b",
        "Row 1 (does not match the columns): 1 | 2 | 3",
        "Row 2 (does not match the columns): 4 | 5 | 6",
    ]


def test_csv_trailing_delimiter_on_every_row_is_ignored(csv_lines):
    assert csv_lines("a,b\n1,2,\n3,4,\n")[1:] == ["Row 1: a: 1 | b: 2", "Row 2: a: 3 | b: 4"]


def test_csv_quoted_delimiters_and_newlines_stay_in_one_cell(csv_lines):
    assert csv_lines('name, note\n"Smith, John", "line one\nline two"\n')[1:] == [
        "Row 1: name: Smith, John | note: line one line two"
    ]


def test_csv_blank_and_repeated_headers_get_distinct_names(csv_lines):
    assert csv_lines("x,,x\n1,2,3\n") == ["Columns: x, Column 2, x (2)", "Row 1: x: 1 | Column 2: 2 | x (2): 3"]


@pytest.mark.parametrize("content", ["", "\n\n", "a,b\n", "a,b\n,\n"])
def test_csv_without_data_gives_no_text(csv_lines, content):
    assert csv_lines(content) == []


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_common_delimiters_are_detected(delimiter):
    rows = [["name", "age"], ["ana", "1"], ["maya", "4"]]
    assert detect_delimiter("\n".join(delimiter.join(row) for row in rows)) == delimiter


def test_decimal_commas_do_not_hide_a_semicolon_delimiter():
    assert detect_delimiter("item;price;tax\nA;1,50;0,10\nB;2,50;0,20\n") == ";"


def test_single_column_file_is_not_split_on_a_letter(csv_lines):
    assert csv_lines("name\nana\nmaya\n") == ["Columns: name", "Row 1: name: ana", "Row 2: name: maya"]


# ─── Encodings ───────────────────────────────────────────────────────


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252", "latin-1"])
def test_csv_encodings(csv_lines, encoding):
    assert csv_lines("name,city\nJosé,Köln\n", encoding) == [
        "Columns: name, city",
        "Row 1: name: José | city: Köln",
    ]


def test_windows_punctuation_survives():
    assert decode_text("“hi” €5".encode("cp1252")) == "“hi” €5"


def test_bytes_undefined_in_cp1252_still_decode():
    assert decode_text(b"\xe9\x81") == "é\x81"


# ─── XLSX ────────────────────────────────────────────────────────────


def test_xlsx_keeps_text_ids_and_na(xlsx_text):
    assert xlsx_text([["id", "country", "qty"], ["00123", "NA", 1], ["00124", "DE", None]]) == (
        "[Data]\nColumns: id, country, qty\n\n"
        "Row 1: id: 00123 | country: NA | qty: 1\n"
        "Row 2: id: 00124 | country: DE"
    )


def test_xlsx_shows_numbers_and_dates_like_excel(xlsx_text):
    text = xlsx_text(
        [["zip", "sum", "day", "at", "ok"],
         [123, 0.1 + 0.2, datetime(2026, 1, 5), datetime(2026, 1, 5, 9, 30), True]],
        {"A2": "00000", "C2": "yyyy-mm-dd"},
    )
    assert text.endswith("Row 1: zip: 00123 | sum: 0.3 | day: 2026-01-05 | at: 2026-01-05 09:30:00 | ok: True")


def test_xlsx_cell_beyond_the_header_is_labelled_by_position(xlsx_text):
    assert xlsx_text([["a"], [1, 2]]).endswith("Row 1: a: 1 | Column 2: 2")


def test_xlsx_formula_errors_and_blank_rows_are_left_out(xlsx_text):
    text = xlsx_text([[None, None], ["a", "b"], ["#N/A", 1], [None, None], [2, 3]])
    assert text.split("\n")[3:] == ["Row 1: b: 1", "Row 3: a: 2 | b: 3"]


# ─── Upload entry point ──────────────────────────────────────────────


@pytest.fixture
def file_parser(monkeypatch):
    """The real module, with the PDF and DOCX readers stubbed if not installed."""
    for package, attribute in (("docx", "Document"), ("PyPDF2", "PdfReader")):
        if importlib.util.find_spec(package) is None:
            stub = ModuleType(package)
            setattr(stub, attribute, None)
            monkeypatch.setitem(sys.modules, package, stub)
    monkeypatch.delitem(sys.modules, "app.services.file_parser", raising=False)
    module = importlib.import_module("app.services.file_parser")
    yield module
    sys.modules.pop("app.services.file_parser", None)


def test_parse_file_routes_csv(file_parser, tmp_path):
    path = tmp_path / "saved.csv"
    path.write_text("id\n007\n")
    assert file_parser.parse_file(path, "ids.CSV").endswith("Row 1: id: 007")


@pytest.mark.parametrize("name, content", [("empty.csv", b"a,b\n"), ("broken.xlsx", b"not a workbook")])
def test_parse_file_reports_unusable_files(file_parser, tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(file_parser.FileParserError, match=name):
        file_parser.parse_file(path, name)

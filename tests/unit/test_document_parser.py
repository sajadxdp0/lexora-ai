"""Deterministic tests for canonical detection and bounded document parsing."""

import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from docx import Document as DocxDocument

from app.core.exceptions import ValidationError
from app.utils import document_parser as parser_module
from app.utils.document_parser import (
    UPLOAD_CHUNK_SIZE,
    DocumentParseError,
    DocumentParser,
    get_file_type,
    sanitize_storage_filename,
    save_uploaded_file,
    save_uploaded_stream,
    validate_filename,
)


@pytest.fixture
def parser_limits(monkeypatch):
    monkeypatch.setattr(parser_module.settings, "max_pdf_pages", 2, raising=False)
    monkeypatch.setattr(parser_module.settings, "max_extracted_characters", 5, raising=False)
    monkeypatch.setattr(
        parser_module.settings, "max_docx_uncompressed_bytes", 10_000, raising=False
    )


class _Page:
    def __init__(self, *fragments: str):
        self.fragments = fragments

    def extract_text(self, visitor_text=None, **kwargs):
        if visitor_text is not None:
            for fragment in self.fragments:
                visitor_text(fragment, None, None, None, 0)
        return "".join(self.fragments)


def _install_pdf(monkeypatch, pages, *, encrypted=False):
    reader = SimpleNamespace(is_encrypted=encrypted, pages=pages)
    monkeypatch.setattr(parser_module, "PdfReader", lambda file: reader)
    return reader


@pytest.mark.parametrize(
    ("filename", "canonical_type"),
    [
        ("document.pdf", "pdf"),
        ("DOCUMENT.PDF", "pdf"),
        ("readme.txt", "txt"),
        ("notes.TXT", "txt"),
        ("readme.md", "md"),
        ("notes.MD", "md"),
        ("document.docx", "docx"),
        ("DOCUMENT.DOCX", "docx"),
    ],
)
def test_get_file_type_is_canonical(filename, canonical_type):
    assert get_file_type(filename) == canonical_type


@pytest.mark.parametrize("filename", ["document.exe", "document", "", None])
def test_get_file_type_rejects_unsupported_names(filename):
    assert get_file_type(filename) is None


@pytest.mark.parametrize(
    ("file_type", "content"),
    [("txt", "Hello from TXT"), ("md", "# Hello from Markdown")],
)
def test_parse_text_and_markdown(tmp_path, file_type, content):
    path = tmp_path / f"document.{file_type}"
    path.write_text(content, encoding="utf-8")
    assert DocumentParser.parse(str(path), file_type) == content


def test_parse_pdf_uses_page_and_character_limits(tmp_path, monkeypatch, parser_limits):
    path = tmp_path / "document.pdf"
    path.write_bytes(b"not-read-by-fake")
    _install_pdf(monkeypatch, [_Page("Hi"), _Page("yo")])
    assert DocumentParser.parse(str(path), "pdf") == "Hi\n\nyo"


def test_parse_rejects_encrypted_pdf(tmp_path, monkeypatch):
    path = tmp_path / "encrypted.pdf"
    path.write_bytes(b"encrypted")
    _install_pdf(monkeypatch, [_Page("secret")], encrypted=True)
    with pytest.raises(DocumentParseError, match="Encrypted PDFs"):
        DocumentParser.parse(str(path), "pdf")


def test_parse_rejects_pdf_over_page_limit(tmp_path, monkeypatch, parser_limits):
    path = tmp_path / "large.pdf"
    path.write_bytes(b"large")
    _install_pdf(monkeypatch, [_Page("a"), _Page("b"), _Page("c")])
    with pytest.raises(DocumentParseError, match="maximum of 2 pages"):
        DocumentParser.parse(str(path), "pdf")


def test_pdf_character_limit_is_enforced_during_extraction(tmp_path, monkeypatch, parser_limits):
    path = tmp_path / "large.pdf"
    path.write_bytes(b"large")
    page = _Page("abc", "def")
    _install_pdf(monkeypatch, [page])
    with pytest.raises(DocumentParseError, match="character limit"):
        DocumentParser.parse(str(path), "pdf")


@pytest.mark.parametrize("file_type", ["txt", "md"])
def test_text_read_is_capped(tmp_path, parser_limits, file_type):
    path = tmp_path / f"large.{file_type}"
    path.write_text("abcdef", encoding="utf-8")
    with pytest.raises(DocumentParseError, match="character limit"):
        DocumentParser.parse(str(path), file_type)


def test_parse_docx_and_reject_uncompressed_bomb(tmp_path, monkeypatch, parser_limits):
    monkeypatch.setattr(parser_module.settings, "max_extracted_characters", 100, raising=False)
    monkeypatch.setattr(
        parser_module.settings, "max_docx_uncompressed_bytes", 1_000_000, raising=False
    )
    path = tmp_path / "document.docx"
    document = DocxDocument()
    document.add_paragraph("Hello from DOCX")
    document.save(path)

    bomb_path = tmp_path / "bomb.docx"
    with zipfile.ZipFile(bomb_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"A" * 100_000)

    assert DocumentParser.parse(str(path), "docx") == "Hello from DOCX"
    monkeypatch.setattr(
        parser_module.settings, "max_docx_uncompressed_bytes", 10_000, raising=False
    )
    with pytest.raises(DocumentParseError, match="uncompressed size"):
        DocumentParser.parse(str(bomb_path), "docx")


def test_parse_rejects_excessive_docx_compression_ratio(tmp_path, monkeypatch):
    monkeypatch.setattr(
        parser_module.settings,
        "max_docx_uncompressed_bytes",
        1_000_000,
        raising=False,
    )
    path = tmp_path / "ratio.docx"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"A" * 100_000)
    with pytest.raises(DocumentParseError, match="compression ratio"):
        DocumentParser.parse(str(path), "docx")


@pytest.mark.asyncio
async def test_parse_async_runs_parser_in_a_worker_thread(tmp_path, monkeypatch):
    path = tmp_path / "document.txt"
    path.write_text("threaded", encoding="utf-8")
    calling_thread = threading.get_ident()
    parser_threads = []
    original_parse = DocumentParser.parse

    def recording_parse(file_path, file_type):
        parser_threads.append(threading.get_ident())
        return original_parse(file_path, file_type)

    monkeypatch.setattr(DocumentParser, "parse", recording_parse)
    assert await DocumentParser.parse_async(str(path), "txt") == "threaded"
    assert parser_threads and parser_threads[0] != calling_thread


def test_parse_errors_are_safe_and_have_no_chained_traceback(tmp_path, monkeypatch):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"broken")

    def fail_reader(file):
        raise RuntimeError("invalid PDF structure")

    monkeypatch.setattr(parser_module, "PdfReader", fail_reader)
    with pytest.raises(DocumentParseError, match="invalid PDF structure") as caught:
        DocumentParser.parse(str(path), "pdf")
    assert caught.value.__cause__ is None
    assert "\n" not in str(caught.value)


@pytest.mark.parametrize(
    "filename",
    [
        None,
        "",
        " ",
        "../escape.txt",
        "a/b.txt",
        "a\\b.txt",
        " bad.txt",
        "bad.txt ",
        "x" * 256,
        "bad\n.txt",
    ],
)
def test_validate_filename_rejects_unsafe_names(filename):
    with pytest.raises(ValidationError):
        validate_filename(filename)


def test_storage_filename_is_sanitized_and_bounded():
    safe_name = sanitize_storage_filename("my report ☃.TXT")
    assert "/" not in safe_name
    assert "\\" not in safe_name
    assert safe_name.endswith(".txt")
    assert len(safe_name) <= 137


class _ChunkStream:
    def __init__(self, content: bytes):
        self.content = content
        self.position = 0
        self.read_sizes = []

    async def read(self, size: int) -> bytes:
        self.read_sizes.append(size)
        chunk = self.content[self.position : self.position + size]
        self.position += len(chunk)
        return chunk


@pytest.mark.asyncio
async def test_stream_upload_is_bounded_and_cleans_partial_file(tmp_path, monkeypatch):
    monkeypatch.setattr(parser_module, "UPLOAD_CHUNK_SIZE", 4)
    stream = _ChunkStream(b"abcdefghijkl")
    with pytest.raises(ValidationError, match="File too large"):
        await save_uploaded_stream(stream, "large.txt", str(tmp_path), max_size=10)
    assert stream.read_sizes == [4, 4, 4]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_byte_upload_uses_sanitized_storage_name(tmp_path):
    path = await save_uploaded_file(b"content", "my report.txt", str(tmp_path), max_size=100)
    saved = Path(path)
    assert saved.parent == tmp_path
    assert saved.read_bytes() == b"content"
    assert " " not in saved.name
    assert saved.name.endswith(".txt")


def test_parse_unsupported_type():
    with pytest.raises(ValueError, match="Unsupported file type"):
        DocumentParser.parse("test.exe", "exe")


def test_supported_formats_are_canonical():
    assert DocumentParser.SUPPORTED_FORMATS == {
        "pdf": "pdf",
        "txt": "txt",
        "md": "md",
        "docx": "docx",
    }
    assert UPLOAD_CHUNK_SIZE > 0

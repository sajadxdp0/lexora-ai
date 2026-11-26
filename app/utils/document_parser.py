"""Bounded document parsing and upload storage utilities."""

import asyncio
import re
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import aiofiles
from docx import Document as DocxDocument
from pypdf import PdfReader

from app.config import get_settings
from app.core.exceptions import ValidationError
from app.core.logging import get_logger

settings = get_settings()
logger = get_logger(__name__)

UPLOAD_CHUNK_SIZE = 1024 * 1024
DEFAULT_MAX_PDF_PAGES = 200
DEFAULT_MAX_EXTRACTED_CHARACTERS = 2_000_000
DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_DOCX_COMPRESSION_RATIO = 200
MAX_DOCX_ENTRIES = 10_000


class DocumentParseError(ValueError):
    """A safe, user-facing document parse failure."""


def validate_filename(filename: str) -> str:
    """Reject empty, unsafe, or path-like upload filenames."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValidationError("Filename is required")
    if filename != filename.strip():
        raise ValidationError("Filename must not have leading or trailing whitespace")
    if len(filename) > 255:
        raise ValidationError("Filename must be at most 255 characters")
    if filename in {".", ".."} or "/" in filename or "\\" in filename:
        raise ValidationError("Filename must not contain a path")
    if any(ord(character) < 32 or ord(character) == 127 for character in filename):
        raise ValidationError("Filename contains invalid control characters")
    return filename


def sanitize_storage_filename(filename: str) -> str:
    """Create a bounded basename that cannot escape the upload directory."""
    validate_filename(filename)
    basename = Path(filename).name
    stem = Path(basename).stem
    suffix = Path(basename).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")[:120] or "document"
    suffix = re.sub(r"[^A-Za-z0-9.]", "", suffix)[:16]
    return f"{stem}{suffix}"


class DocumentParser:
    """Extract text from PDF, TXT, Markdown, and DOCX files with hard limits."""

    SUPPORTED_FORMATS = {
        "pdf": "pdf",
        "txt": "txt",
        "md": "md",
        "docx": "docx",
    }

    @classmethod
    def parse(cls, file_path: str, file_type: str) -> str:
        """Parse a document using its canonical file type."""
        if not isinstance(file_type, str):
            raise DocumentParseError("Unsupported file type")
        normalized_type = file_type.lower().lstrip(".")
        parser_map = {
            "pdf": cls._parse_pdf,
            "txt": cls._parse_text,
            "md": cls._parse_text,
            "docx": cls._parse_docx,
        }
        parser = parser_map.get(normalized_type)
        if not parser:
            raise DocumentParseError(f"Unsupported file type: {file_type}")
        return parser(file_path)

    @classmethod
    async def parse_async(cls, file_path: str, file_type: str) -> str:
        """Run blocking parsers and disk access outside the event loop."""
        return await asyncio.to_thread(cls.parse, file_path, file_type)

    @staticmethod
    def _max_pdf_pages() -> int:
        return getattr(settings, "max_pdf_pages", DEFAULT_MAX_PDF_PAGES)

    @staticmethod
    def _max_extracted_characters() -> int:
        return getattr(settings, "max_extracted_characters", DEFAULT_MAX_EXTRACTED_CHARACTERS)

    @staticmethod
    def _parse_error(label: str, error: Exception) -> DocumentParseError:
        message = " ".join(str(error).split())[:500] or type(error).__name__
        logger.error("document_parse_error", file_type=label, error=message)
        return DocumentParseError(f"Failed to parse {label}: {message}")

    @staticmethod
    def _parse_pdf(file_path: str) -> str:
        max_pages = DocumentParser._max_pdf_pages()
        max_characters = DocumentParser._max_extracted_characters()
        try:
            with open(file_path, "rb") as file:
                reader = PdfReader(file)
                if reader.is_encrypted:
                    raise DocumentParseError("Encrypted PDFs are not supported")
                if len(reader.pages) > max_pages:
                    raise DocumentParseError(f"PDF exceeds the maximum of {max_pages} pages")

                text_parts: list[str] = []
                extracted_characters = 0

                def collect_text(fragment: str, *_: Any) -> None:
                    nonlocal extracted_characters
                    extracted_characters += len(fragment)
                    if extracted_characters > max_characters:
                        raise DocumentParseError(
                            "PDF exceeds the maximum extracted character limit"
                        )

                for page in reader.pages:
                    text = page.extract_text(visitor_text=collect_text) or ""
                    if extracted_characters > max_characters:
                        raise DocumentParseError(
                            "PDF exceeds the maximum extracted character limit"
                        )
                    if text.strip():
                        text_parts.append(text)
                return "\n\n".join(text_parts)
        except DocumentParseError:
            raise
        except Exception as error:
            raise DocumentParser._parse_error("PDF", error) from None

    @staticmethod
    def _parse_text(file_path: str) -> str:
        max_characters = DocumentParser._max_extracted_characters()
        try:
            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    text = file.read(max_characters + 1)
            except UnicodeDecodeError:
                with open(file_path, "r", encoding="latin-1") as file:
                    text = file.read(max_characters + 1)

            if len(text) > max_characters:
                raise DocumentParseError("Text file exceeds the maximum extracted character limit")
            return text
        except DocumentParseError:
            raise
        except Exception as error:
            raise DocumentParser._parse_error("text file", error) from None

    @staticmethod
    def _parse_docx(file_path: str) -> str:
        max_bytes = getattr(
            settings,
            "max_docx_uncompressed_bytes",
            DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES,
        )
        max_characters = DocumentParser._max_extracted_characters()
        try:
            with zipfile.ZipFile(file_path) as archive:
                entries = archive.infolist()
                if len(entries) > MAX_DOCX_ENTRIES:
                    raise DocumentParseError("DOCX contains too many archive entries")

                total_uncompressed = 0
                total_compressed = 0
                for entry in entries:
                    if entry.flag_bits & 0x1:
                        raise DocumentParseError("Encrypted DOCX files are not supported")
                    total_uncompressed += entry.file_size
                    total_compressed += entry.compress_size
                    if total_uncompressed > max_bytes:
                        raise DocumentParseError("DOCX exceeds the maximum uncompressed size limit")
                    if entry.file_size and (
                        not entry.compress_size
                        or entry.file_size > entry.compress_size * MAX_DOCX_COMPRESSION_RATIO
                    ):
                        raise DocumentParseError("DOCX exceeds the maximum compression ratio")

                if total_uncompressed > total_compressed * MAX_DOCX_COMPRESSION_RATIO:
                    raise DocumentParseError("DOCX exceeds the maximum compression ratio")

            document = DocxDocument(file_path)
            text_parts: list[str] = []
            extracted_characters = 0
            for paragraph in document.paragraphs:
                text = paragraph.text
                extracted_characters += len(text)
                if extracted_characters > max_characters:
                    raise DocumentParseError("DOCX exceeds the maximum extracted character limit")
                if text.strip():
                    text_parts.append(text)
            return "\n\n".join(text_parts)
        except DocumentParseError:
            raise
        except Exception as error:
            raise DocumentParser._parse_error("DOCX", error) from None

    @classmethod
    def get_file_type(cls, filename: str) -> Optional[str]:
        """Return the canonical type for a supported filename."""
        if not isinstance(filename, str) or not filename:
            return None
        extension = Path(filename).suffix.lower().lstrip(".")
        return cls.SUPPORTED_FORMATS.get(extension)


def get_file_type(filename: str) -> Optional[str]:
    """Determine the canonical document type for a filename."""
    return DocumentParser.get_file_type(filename)


async def save_uploaded_file(
    content: bytes,
    filename: str,
    upload_dir: str,
    max_size: Optional[int] = None,
) -> str:
    """Save an already-bounded byte payload with a sanitized storage name."""
    if not isinstance(content, bytes):
        raise ValidationError("File content must be bytes")
    limit = settings.max_file_size if max_size is None else max_size
    if len(content) > limit:
        raise ValidationError(f"File too large. Maximum size: {limit} bytes")
    return await _write_upload(content, filename, upload_dir)


async def save_uploaded_stream(
    stream: Any,
    filename: str,
    upload_dir: str,
    max_size: Optional[int] = None,
) -> tuple[str, int]:
    """Stream an upload to disk without reading it into memory all at once."""
    validate_filename(filename)
    limit = settings.max_file_size if max_size is None else max_size
    directory = Path(upload_dir)
    await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = uuid.uuid4().hex
    safe_filename = f"{timestamp}_{unique_id}_{sanitize_storage_filename(filename)}"
    file_path = directory / safe_filename
    total_size = 0

    try:
        async with aiofiles.open(file_path, "wb") as output:
            while True:
                chunk = await stream.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                if not isinstance(chunk, bytes):
                    raise ValidationError("Upload stream must return bytes")
                total_size += len(chunk)
                if total_size > limit:
                    raise ValidationError(f"File too large. Maximum size: {limit} bytes")
                await output.write(chunk)
        return str(file_path), total_size
    except BaseException:
        await asyncio.to_thread(file_path.unlink, missing_ok=True)
        raise


async def _write_upload(content: bytes, filename: str, upload_dir: str) -> str:
    """Write a byte payload using the same safe naming scheme as streams."""
    validate_filename(filename)
    directory = Path(upload_dir)
    await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = uuid.uuid4().hex
    safe_filename = f"{timestamp}_{unique_id}_{sanitize_storage_filename(filename)}"
    file_path = directory / safe_filename
    async with aiofiles.open(file_path, "wb") as output:
        await output.write(content)
    return str(file_path)

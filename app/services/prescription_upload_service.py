"""Bounded validation of prescription documents. No OCR, AI, or drug interpretation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import io
import math
import re
import unicodedata
import warnings

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_BODY_BYTES = MAX_FILE_BYTES + 128 * 1024
MAX_DOCUMENTS = 25
MAX_ACCOUNT_BYTES = 50 * 1024 * 1024
MAX_PAGES = 10
MAX_PIXELS = 16_000_000
MAX_IMAGE_SIDE = 6000
MAX_PDF_OBJECTS = 5000
MAX_PDF_DICTIONARY_TEXT = 3_000_000
TYPE_EXT = {"jpeg": "jpg", "png": "png", "pdf": "pdf"}
EXT_KIND = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".pdf": "pdf"}
IST = timezone(timedelta(hours=5, minutes=30))
# Conservative allowlist of document formats; reject known interactive PDF features.
# This is a heuristic, not malware detection or content disarm and reconstruction.
PDF_BLOCKED_NAMES = frozenset({
    "JS", "JavaScript", "Launch", "OpenAction", "AA", "Encrypt", "EmbeddedFile", "EmbeddedFiles",
    "Filespec", "RichMedia", "AcroForm", "XFA", "GoToR", "GoToE", "SubmitForm", "ImportData",
    "Rendition", "Sound", "Movie", "3D", "FileAttachment", "URI", "Action",
})


class UploadValidationError(ValueError):
    pass


class UploadDependencyError(RuntimeError):
    pass


@dataclass(frozen=True)
class ValidatedDocument:
    data: bytes
    kind: str
    page_count: int
    sha256: str

    @property
    def size_bytes(self):
        return len(self.data)


def parse_label(raw):
    if not isinstance(raw, str) or len(raw) > 160:
        raise UploadValidationError("Use a short document label (up to 80 characters).")
    value = unicodedata.normalize("NFC", raw).strip()
    if not value:
        return "Prescription"
    if (len(value) > 80 or not any(c.isalnum() for c in value)
            or any(not (unicodedata.category(c)[0] in {"L", "M", "N"} or c in " .,-_()/") for c in value)):
        raise UploadValidationError("Use up to 80 letters, numbers or ordinary punctuation in the label.")
    return value


def filename_kind(filename):
    # Client name is never persisted, interpolated in SQL, or used as a path.
    if (not isinstance(filename, str) or not 1 <= len(filename) <= 255
            or any(unicodedata.category(c).startswith("C") for c in filename)
            or any(c in filename for c in ("/", "\\", ":"))):
        raise UploadValidationError("Choose a JPG, PNG or PDF file with an ordinary filename.")
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in EXT_KIND:
        raise UploadValidationError("Only JPG, JPEG, PNG and PDF files are accepted.")
    return EXT_KIND[ext]


def read_bounded(stream):
    # Avoid relying on a client-provided file length. Read at most limit + 1.
    parts = []
    amount = 0
    while amount <= MAX_FILE_BYTES:
        chunk = stream.read(min(65536, MAX_FILE_BYTES + 1 - amount))
        if not isinstance(chunk, bytes):
            raise UploadValidationError("The upload could not be read.")
        if not chunk:
            break
        parts.append(chunk)
        amount += len(chunk)
        if amount > MAX_FILE_BYTES:
            raise UploadValidationError("The document exceeds the 5 MiB file limit.")
    if not amount:
        raise UploadValidationError("The document is empty.")
    return b"".join(parts)


def _image_pages(data, kind):
    try:
        from PIL import Image
    except ImportError as exc:
        raise UploadDependencyError("Pillow is required.") from exc
    try:
        expected = {"jpeg": "JPEG", "png": "PNG"}[kind]
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=[expected]) as im:
                width, height = im.size
                if (im.format != expected or not 1 <= width <= MAX_IMAGE_SIDE
                        or not 1 <= height <= MAX_IMAGE_SIDE or width * height > MAX_PIXELS
                        or getattr(im, "n_frames", 1) != 1):
                    raise UploadValidationError("Unsupported image format, dimensions or frame count.")
                im.verify()
            # verify() is not a full decode. Reopen and decode after bounding dimensions.
            with Image.open(io.BytesIO(data), formats=[expected]) as im:
                im.load()
    except UploadValidationError:
        raise
    except Exception as exc:
        raise UploadValidationError("The image is damaged, unsupported or too large.") from exc
    return 1


_NAME = re.compile(r"/([^\s<>\[\](){}/%]+)")
_HEX_ESCAPE = re.compile(r"#([0-9a-fA-F]{2})")


def _pdf_names(text):
    for name in _NAME.findall(text):
        yield _HEX_ESCAPE.sub(lambda match: chr(int(match[1], 16)), name)


def _pdf_pages(data):
    if not data.startswith(b"%PDF-"):
        raise UploadValidationError("The document does not have a PDF header.")
    try:
        import pymupdf
    except ImportError as exc:
        raise UploadDependencyError("PyMuPDF is required.") from exc
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if (not doc.is_pdf or doc.is_encrypted or doc.needs_pass or doc.is_repaired
                    or not 1 <= doc.page_count <= MAX_PAGES
                    or not 1 <= doc.xref_length() <= MAX_PDF_OBJECTS):
                raise UploadValidationError("Use an unencrypted, valid PDF of 1–10 pages.")
            if doc.embfile_count() or doc.is_form_pdf:
                raise UploadValidationError("PDFs with embedded files or forms are not accepted.")
            total = 0
            for value in [doc.pdf_trailer()]:
                total += len(value)
                if PDF_BLOCKED_NAMES.intersection(_pdf_names(value)):
                    raise UploadValidationError("Interactive PDF features are not accepted.")
            for xref in range(1, doc.xref_length()):
                value = doc.xref_object(xref, compressed=True)
                total += len(value)
                if total > MAX_PDF_DICTIONARY_TEXT:
                    raise UploadValidationError("The PDF is too complex for this upload.")
                if PDF_BLOCKED_NAMES.intersection(_pdf_names(value)):
                    raise UploadValidationError("Interactive PDF features are not accepted.")
            for page in doc:
                rect = page.rect
                if not all(math.isfinite(v) and 1 <= v <= 2000 for v in (rect.width, rect.height)):
                    raise UploadValidationError("PDF page dimensions are unsupported.")
                if page.first_annot is not None or page.first_widget is not None or page.first_link is not None:
                    raise UploadValidationError("PDFs with annotations, forms or links are not accepted.")
            return doc.page_count
    except UploadValidationError:
        raise
    except Exception as exc:
        raise UploadValidationError("The PDF is damaged or unsupported.") from exc


def validate_document(filename, stream):
    kind = filename_kind(filename)
    data = read_bounded(stream)
    pages = _pdf_pages(data) if kind == "pdf" else _image_pages(data, kind)
    return ValidatedDocument(data, kind, pages, hashlib.sha256(data).hexdigest())


def check_validated(doc):
    # Defensive check before storage; internal callers must use validate_document first.
    if (not isinstance(doc, ValidatedDocument) or not isinstance(doc.data, bytes)
            or doc.kind not in TYPE_EXT or type(doc.page_count) is not int
            or not 1 <= doc.page_count <= MAX_PAGES
            or (doc.kind != "pdf" and doc.page_count != 1)
            or not 1 <= doc.size_bytes <= MAX_FILE_BYTES
            or not isinstance(doc.sha256, str)
            or doc.sha256 != hashlib.sha256(doc.data).hexdigest()):
        raise UploadValidationError("Invalid validated document.")
    return doc


def utc_for_db(now=None):
    now = datetime.now(timezone.utc) if now is None else now
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("A timezone-aware timestamp is required.")
    return now.astimezone(timezone.utc).replace(tzinfo=None)


def size_text(size):
    if type(size) is not int or size < 0:
        raise ValueError("Invalid file size.")
    return f"{size / 1024:.1f} KiB" if size < 1024 * 1024 else f"{size / (1024 * 1024):.2f} MiB"


def display_record(row):
    from .family_profile_service import valid_profile_id
    key = row["document_id"]
    stamp = row["uploaded_at_utc"]
    if isinstance(stamp, str):
        stamp = datetime.fromisoformat(stamp)
    if not valid_profile_id(key) or not isinstance(stamp, datetime) or row["file_kind"] not in TYPE_EXT:
        raise ValueError("Invalid stored metadata.")
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return {"document_id": key, "reference": key[:8].upper(),
            "display_label": row["display_label"], "file_type": row["file_kind"].upper(),
            "size": size_text(row["size_bytes"]), "page_count": row["page_count"],
            "uploaded": stamp.astimezone(IST).strftime("%d %b %Y, %I:%M %p IST")}

"""Optional bounded local OCR. No scanned pages are sent to an external OCR service."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

OCR_ENABLED = os.getenv("OCR_ENABLED", "0").lower() in {"1", "true", "yes"}
MAX_OCR_PAGES = max(1, min(50, int(os.getenv("MAX_OCR_PAGES", "20"))))


def tesseract_command() -> str | None:
    configured = os.getenv("TESSERACT_CMD", "").strip()
    if configured:
        return shutil.which(configured) or (configured if Path(configured).is_file() else None)
    standard = Path(os.getenv("ProgramFiles", "C:/Program Files")) / "Tesseract-OCR" / "tesseract.exe"
    return shutil.which("tesseract") or (str(standard) if standard.is_file() else None)


def ocr_available() -> bool:
    if not OCR_ENABLED or not tesseract_command():
        return False
    try:
        import pypdfium2  # noqa: F401
        import PIL  # noqa: F401
        return True
    except ImportError:
        return False


def extract_page(pdf_bytes: bytes, page_number: int) -> str:
    command = tesseract_command()
    if not command:
        raise RuntimeError("OCR is enabled but Tesseract is unavailable. Install Tesseract and set TESSERACT_CMD in .env.")
    try:
        import pypdfium2
    except ImportError as exc:
        raise RuntimeError("Install requirements-ocr.txt to use scanned-PDF OCR.") from exc
    pdf = pypdfium2.PdfDocument(pdf_bytes)
    try:
        page = pdf[page_number - 1]
        try:
            width, height = page.get_size()
            if width <= 0 or height <= 0:
                raise ValueError("Invalid OCR page size.")
            scale = min(2.5, 2400 / max(width, height))
            bitmap = page.render(scale=scale)
            try:
                with tempfile.TemporaryDirectory(prefix="navaneeth-ocr-") as folder:
                    image = Path(folder) / "page.png"
                    bitmap.to_pil().save(image)
                    lang = os.getenv("OCR_LANGUAGE", "eng")
                    result = subprocess.run([command, str(image), "stdout", "-l", lang],
                                            capture_output=True, timeout=35, check=True)
                    return result.stdout.decode("utf-8", errors="replace").strip()
            finally:
                bitmap.close()
        finally:
            page.close()
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError("Local OCR failed or timed out. Verify Tesseract and its language data.") from exc
    finally:
        pdf.close()

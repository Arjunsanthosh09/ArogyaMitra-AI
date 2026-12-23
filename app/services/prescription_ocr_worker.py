"""Local, bounded OCR worker. No Flask, database, network, or medication inference."""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import unicodedata

MAX_FILE = 5 * 1024 * 1024
MAX_PAGES = 10
MAX_PIXELS = 16_000_000
MAX_SIDE = 6000
MAX_TEXT = 6000
MAX_TSV = 4 * 1024 * 1024
LOW_SCORE = 60
MODES = {"auto", "scan"}
LANG_RE = re.compile(r"[a-z]{3}(?:\+[a-z]{3})?")
ERRORS = {"engine_unavailable", "engine_error", "timeout", "page_error", "worker_error", "invalid_document"}


def clean_text(value):
    value = value.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    value = "".join(c for c in value if c == "\n" or not unicodedata.category(c).startswith("C"))
    return value.strip()


def result(page, method, text="", scores=(), error=None):
    text = clean_text(text)
    truncated = len(text) > MAX_TEXT
    return {"page": page, "method": method,
            "status": "failed" if error else ("text" if text else "empty"),
            "text": text[:MAX_TEXT].rstrip(), "truncated": truncated,
            "word_count": len(scores), "low_confidence_words": sum(x < LOW_SCORE for x in scores),
            "mean_word_confidence": round(sum(scores)/len(scores), 1) if scores else None,
            "error": error}


def failed(page, error):
    return result(page, "none", error=error)


def parse_tsv(raw):
    """Reconstruct OCR lines; confidence is the engine's word score, not correctness."""
    if len(raw) > MAX_TSV:
        raise ValueError("TSV limit")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8", errors="strict")), delimiter="\t", quoting=csv.QUOTE_NONE)
    needed = {"level", "block_num", "par_num", "line_num", "conf", "text"}
    if not needed.issubset(reader.fieldnames or []):
        raise ValueError("Bad TSV header")
    lines, scores = [], []
    last = None
    for row in reader:
        if row["level"] != "5":
            continue
        word = clean_text(row["text"] or "").replace("\n", " ")
        if not word:
            continue
        score = float(row["conf"])
        if not math.isfinite(score) or not 0 <= score <= 100 or len(scores) >= 100_000:
            raise ValueError("Invalid word scores")
        key = tuple(row[k] for k in ("block_num", "par_num", "line_num"))
        if key != last:
            lines.append([])
            last = key
        lines[-1].append(word)
        scores.append(score)
    return "\n".join(" ".join(words) for words in lines), scores


def preprocess(image):
    """EXIF orientation, white alpha background, grayscale, bounded resizing/contrast."""
    from PIL import Image, ImageOps
    w, h = image.size
    if not 1 <= w <= MAX_SIDE or not 1 <= h <= MAX_SIDE or w*h > MAX_PIXELS:
        raise ValueError("Image dimensions")
    oriented = ImageOps.exif_transpose(image)
    rgba = oriented.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    background.alpha_composite(rgba)
    gray = ImageOps.grayscale(background)
    # Preserve thin handwriting: grayscale rather than destructive hard thresholding.
    w, h = gray.size
    scale = min(2.0, 1800/max(w,h)) if max(w,h) < 1800 else min(1.0, 3600/max(w,h))
    if abs(scale-1) > 0.01:
        gray = gray.resize((max(1, round(w*scale)), max(1,round(h*scale))), Image.Resampling.LANCZOS)
    return ImageOps.autocontrast(gray, cutoff=0)


def ocr_page(image, page, cmd, language, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return failed(page,"timeout")
    prepared = preprocess(image)
    with io.BytesIO() as buf:
        prepared.save(buf, format="PNG", dpi=(200,200))
        pixels = buf.getvalue()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return failed(page,"timeout")
    try:
        env = os.environ.copy()
        env["OMP_THREAD_LIMIT"] = "1"
        proc = subprocess.run([cmd, "stdin", "stdout", "-l", language, "--psm", "3", "tsv"],
                              input=pixels, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              timeout=min(12,remaining), check=False, env=env, shell=False)
    except FileNotFoundError:
        return failed(page,"engine_unavailable")
    except subprocess.TimeoutExpired:
        return failed(page,"timeout")
    except OSError:
        return failed(page,"engine_unavailable")
    if proc.returncode != 0:
        return failed(page,"engine_error")
    try:
        text, scores = parse_tsv(proc.stdout)
        return result(page,"tesseract",text,scores)
    except (ValueError, TypeError, KeyError, UnicodeError, csv.Error):
        return failed(page,"engine_error")


def extract(data, kind, expected, mode, cmd, language, *, time_budget=100):
    if (not isinstance(data,bytes) or not 1 <= len(data) <= MAX_FILE
            or kind not in {"png","jpeg","pdf"} or type(expected) is not int
            or not 1 <= expected <= MAX_PAGES or mode not in MODES
            or not LANG_RE.fullmatch(language)):
        raise ValueError("Invalid worker arguments")
    deadline = time.monotonic() + time_budget
    pages = []
    if kind != "pdf":
        from PIL import Image
        try:
            with Image.open(io.BytesIO(data)) as image:
                if image.format != {"png":"PNG","jpeg":"JPEG"}[kind] or getattr(image, "n_frames", 1) != 1 or expected != 1:
                    raise ValueError("Image kind")
                return [ocr_page(image,1,cmd,language,deadline)]
        except Exception:
            return [failed(i,"invalid_document") for i in range(1,expected+1)]
    import pymupdf
    from PIL import Image
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass or doc.is_encrypted or doc.is_repaired or len(doc)!=expected:
                raise ValueError("PDF structure")
            for i in range(expected):
                if time.monotonic() >= deadline:
                    pages.append(failed(i+1,"timeout"))
                    continue
                try:
                    p = doc[i]
                    if not 0 < p.rect.width <= 2000 or not 0 < p.rect.height <= 2000:
                        raise ValueError("PDF dimensions")
                    if mode == "auto":
                        native = clean_text(p.get_text("text",sort=True))
                        # Mixed scanned and native pages use OCR to avoid ignoring image text.
                        if len(native) >= 20 and not p.get_image_info():
                            pages.append(result(i+1,"pdf_text",native))
                            continue
                    zoom = min(200/72, 3200/max(p.rect.width,p.rect.height))
                    pix = p.get_pixmap(matrix=pymupdf.Matrix(zoom,zoom),colorspace=pymupdf.csGRAY,alpha=False)
                    image = Image.frombytes("L",(pix.width,pix.height),pix.samples)
                    pages.append(ocr_page(image,i+1,cmd,language,deadline))
                except Exception:
                    pages.append(failed(i+1,"page_error"))
    except Exception:
        return [failed(i,"invalid_document") for i in range(1,expected+1)]
    return pages


def main():
    try:
        kind, expected, mode, cmd, language = sys.argv[1:]
        raw = sys.stdin.buffer.read(MAX_FILE+1)
        pages = extract(raw,kind,int(expected),mode,cmd,language)
        sys.stdout.buffer.write(json.dumps(pages,ensure_ascii=False,allow_nan=False).encode("utf-8"))
        return 0
    except Exception:
        # No stack trace or document contents in server logs.
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

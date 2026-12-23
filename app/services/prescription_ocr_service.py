"""Worker boundary and strict draft validation. Never interpret prescription content."""
from __future__ import annotations
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys

from .prescription_ocr_worker import (MAX_FILE, MAX_PAGES, MAX_TEXT, MODES, LANG_RE,
                                      ERRORS, clean_text, failed)

FIELDS = {"page","method","status","text","truncated","word_count","low_confidence_words",
          "mean_word_confidence","error"}
LEASE_SECONDS = 180
WORKER_TIMEOUT = 120
MAX_JSON = 512_000


def utc_now(now=None):
    current = now if now is not None else datetime.now(timezone.utc)
    if not isinstance(current,datetime) or current.tzinfo is None:
        raise ValueError("UTC-aware datetime required")
    return current.astimezone(timezone.utc).replace(tzinfo=None)


def db_datetime(value):
    if isinstance(value,str):
        value = datetime.fromisoformat(value)
    if not isinstance(value,datetime) or value.tzinfo is not None:
        raise ValueError("Invalid UTC database timestamp")
    return value


def validate_pages(pages, expected):
    if type(expected) is not int or not 1 <= expected <= MAX_PAGES or not isinstance(pages,list) or len(pages)!=expected:
        raise ValueError("Invalid page count")
    for i,p in enumerate(pages,1):
        if not isinstance(p,dict) or set(p)!=FIELDS or type(p["page"]) is not int or p["page"]!=i:
            raise ValueError("Invalid page shape")
        text, count, low, score = p["text"],p["word_count"],p["low_confidence_words"],p["mean_word_confidence"]
        if (not isinstance(text,str) or len(text)>MAX_TEXT or clean_text(text)!=text
                or type(p["truncated"]) is not bool or type(count) is not int or type(low) is not int
                or not 0<=low<=count<=100_000):
            raise ValueError("Invalid text metrics")
        if p["status"]=="failed":
            if p["method"]!="none" or text or count or low or score is not None or p["truncated"] or p["error"] not in ERRORS:
                raise ValueError("Invalid failed page")
        else:
            if p["method"] not in {"pdf_text","tesseract"} or p["error"] is not None or p["status"]!=("text" if text else "empty"):
                raise ValueError("Invalid extracted page")
            if p["method"]=="pdf_text":
                if count or low or score is not None:
                    raise ValueError("Native text has no OCR scores")
            elif count:
                if type(score) not in (int,float) or not math.isfinite(score) or not 0<=score<=100 or not text:
                    raise ValueError("Invalid recognition score")
            elif score is not None or text:
                raise ValueError("Missing recognition scores")
    return pages


def status_for(pages):
    if all(p["status"]=="failed" for p in pages):
        return "failed"
    if not any(p["status"]=="text" for p in pages):
        return "no_text" if all(p["status"]=="empty" for p in pages) else "failed"
    if any(p["status"]!="text" or p["truncated"] for p in pages):
        return "partial"
    return "draft"


def encode_result(pages, expected):
    validate_pages(pages,expected)
    payload=json.dumps(pages,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    if len(payload.encode("utf-8"))>MAX_JSON:
        raise ValueError("Draft too large")
    return status_for(pages), payload


def decode_result(payload,expected,status):
    if not isinstance(payload,str) or len(payload.encode("utf-8"))>MAX_JSON:
        raise ValueError("Invalid stored result")
    pages = validate_pages(json.loads(payload),expected)
    if status_for(pages)!=status:
        raise ValueError("Status does not match result")
    return pages


class PrescriptionOCREngine:
    def __init__(self, command="tesseract", language="eng"):
        if not isinstance(command,str) or not command.strip() or not isinstance(language,str) or not LANG_RE.fullmatch(language):
            raise ValueError("Invalid Tesseract configuration")
        self.command,self.language=command,language

    def run(self,data,kind,expected,mode):
        if (not isinstance(data,bytes) or not 1<=len(data)<=MAX_FILE
                or kind not in {"jpeg","png","pdf"} or type(expected) is not int
                or not 1<=expected<=MAX_PAGES or (kind!="pdf" and expected!=1) or mode not in MODES):
            raise ValueError("Invalid OCR request")
        worker=Path(__file__).with_name("prescription_ocr_worker.py").resolve()
        try:
            proc=subprocess.run([sys.executable,str(worker),kind,str(expected),mode,self.command,self.language],
                                input=data,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                timeout=WORKER_TIMEOUT,check=False,shell=False)
            if proc.returncode!=0 or len(proc.stdout)>MAX_JSON:
                raise ValueError("Worker failed")
            pages=validate_pages(json.loads(proc.stdout.decode("utf-8")),expected)
            encode_result(pages,expected)
            return pages
        except subprocess.TimeoutExpired:
            return [failed(i,"timeout") for i in range(1,expected+1)]
        except (OSError, ValueError, TypeError, KeyError, UnicodeError):
            return [failed(i,"worker_error") for i in range(1,expected+1)]

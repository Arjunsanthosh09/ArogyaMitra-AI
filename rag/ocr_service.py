"""Optional selective OCR, using PyMuPDF and installed Tesseract language data."""
from __future__ import annotations
from pathlib import Path
import pymupdf

class OCRService:
    def __init__(self,enabled=False,tessdata=None,max_pages=80,dpi=200):
        if not 0<=max_pages<=300 or not 150<=dpi<=300:raise ValueError("OCR budget or DPI outside allowed range")
        self.enabled=bool(enabled);self.max_pages=max_pages;self.dpi=dpi
        self.attempted=0;self.succeeded=0;self.failed=0;self.tessdata=None;self.problem=None
        if self.enabled:
            try:
                self.tessdata=Path(pymupdf.get_tessdata(str(tessdata) if tessdata else None))
                if not (self.tessdata/"eng.traineddata").is_file():
                    raise FileNotFoundError("eng.traineddata")
            except Exception:
                self.problem="English Tesseract language data not found"
    def read(self,page):
        if not self.enabled:return None,"ocr_disabled"
        if self.problem:return None,"ocr_language_data_unavailable"
        if self.attempted>=self.max_pages:return None,"ocr_budget_exhausted"
        width=page.rect.width*self.dpi/72;height=page.rect.height*self.dpi/72
        if width<=0 or height<=0 or width*height>25_000_000:return None,"ocr_page_size_limit"
        self.attempted+=1
        try:
            layer=page.get_textpage_ocr(language="eng",dpi=self.dpi,full=True,tessdata=str(self.tessdata))
            text=page.get_text("text",textpage=layer,sort=True)
            if not text.strip():
                self.failed+=1;return None,"ocr_no_text"
            self.succeeded+=1;return text,"ocr_text_unverified"
        except Exception:
            self.failed+=1;return None,"ocr_failed"
    def stats(self):
        return dict(enabled=self.enabled,attempted=self.attempted,succeeded=self.succeeded,failed=self.failed,
                    max_pages=self.max_pages,dpi=self.dpi,problem=self.problem)

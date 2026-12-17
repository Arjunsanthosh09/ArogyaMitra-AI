"""Conservative text cleanup: preserve clinical wording, numbers and punctuation."""
from __future__ import annotations
import re
import unicodedata
from html.parser import HTMLParser
from xml.etree.ElementTree import tostring

def clean_text(text):
    if not isinstance(text,str):raise TypeError("Text must be str")
    # NFC (not NFKC) avoids transforming symbols such as superscript units.
    text=unicodedata.normalize("NFC",text.replace("\r\n","\n").replace("\r","\n"))
    out=[]
    for line in text.split("\n"):
        line=re.sub(r"[^\S\n]+"," ",line).strip()
        if line:out.append(line)
        elif out and out[-1]!="":out.append("")
    return "\n".join(out).strip()

def quality(text, *, minimum=80):
    issues=[]
    if len(" ".join(text.split()))<minimum:issues.append("short_or_empty_text")
    if "\ufffd" in text:issues.append("replacement_character")
    if any(unicodedata.category(c)=="Cc" and c not in "\n\t" for c in text):issues.append("control_character")
    if any(c in text for c in ("\u202a","\u202b","\u202d","\u202e","\u2066","\u2067","\u2068","\u2069")):
        issues.append("bidi_control_character")
    return issues

BLOCK={"p","div","section","article","li","dt","dd","h1","h2","h3","h4","h5","h6","blockquote","tr","caption"}
BREAK={"br","hr"}
HIDE={"script","style","template","iframe","object","svg","noscript"}
# Do not infer a medical section from a keyword. Only record actual headings.
class SummaryHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts=[];self.headings=[];self.hidden=[];self.heading=None;self.heading_parts=[]
        self.warnings=[]
    def handle_starttag(self,tag,attrs):
        if self.hidden:
            if tag in HIDE:self.hidden.append(tag)
            return
        if tag in HIDE:
            self.hidden.append(tag);self.warnings.append("non_summary_markup_removed");return
        if tag in BLOCK or tag in BREAK:self.parts.append("\n")
        if tag=="li":self.parts.append("• ")
        if tag in ("td","th"):self.parts.append("\t")
        if tag in ("h1","h2","h3","h4","h5","h6"):
            self.heading=tag;self.heading_parts=[]
        if tag in ("table","tr","td","th"):self.warnings.append("table_layout_requires_review")
        if tag=="img":self.warnings.append("image_not_extracted")
    def handle_endtag(self,tag):
        if self.hidden:
            if tag==self.hidden[-1]:self.hidden.pop()
            return
        if tag==self.heading:
            h=clean_text("".join(self.heading_parts))
            if h:self.headings.append(h)
            self.heading=None;self.heading_parts=[]
        if tag in BLOCK:self.parts.append("\n")
    def handle_data(self,data):
        if not self.hidden:
            self.parts.append(data)
            if self.heading:self.heading_parts.append(data)
    def handle_startendtag(self,tag,attrs):
        self.handle_starttag(tag,attrs)
        self.handle_endtag(tag)

def summary_text(elem):
    # Real XML children are serialized once. Fully escaped HTML in a text-only
    # element is parsed once instead. No double-decoding of mathematical signs.
    txt=elem.text or ""
    if len(elem)==0 and re.search(r"<(?:p|h[1-6]|div|ul|ol|li|br|table|script|style)\b",txt,re.I):
        raw=txt
    else:raw=tostring(elem,encoding="unicode",method="xml")
    parser=SummaryHTML();parser.feed(raw);parser.close()
    body=clean_text("".join(parser.parts))
    return body,parser.headings,sorted(set(parser.warnings))

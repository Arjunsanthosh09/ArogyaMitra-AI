"""Phase 18.1: local, read-only inspection of MedlinePlus, ICMR and WHO sources.

No medical recommendations, generated diagnoses, model changes, database writes,
downloads or retrieval index. All proposed mappings require human review.
Run: python rag/inspect_medical_datasets.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlsplit

from defusedxml.ElementTree import iterparse
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
MAX_XML_BYTES = 100 * 1024 * 1024
MAX_PDF_BYTES = 500 * 1024 * 1024
MAX_PDF_PAGES = 3000
MIN_SUMMARY_CHARS = 80
MIN_PAGE_CHARS = 80
ATTRIBUTION = "Source: MedlinePlus, National Library of Medicine"
SOURCE_REFERENCES = {
    "medlineplus": "https://medlineplus.gov/xml.html",
    "medlineplus_terms": "https://medlineplus.gov/about/using/usingcontent/",
    "icmr": "https://www.icmr.gov.in/standard-treatment-workflows-stws",
    "who": "https://www.who.int/publications/i/item/basic-emergency-care-approach-to-the-acutely-ill-and-injured",
}

def norm(value):
    # Deliberately preserve punctuation and qualifiers (acute/chronic, etc.).
    return " ".join(unicodedata.normalize("NFKC", value).casefold()
                    .replace("’", "'").replace("–", "-").replace("—", "-").split())

def tag(element):
    return element.tag.rsplit("}", 1)[-1]

def children(element, name):
    return [e for e in element if tag(e) == name]

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def label(path, root):
    return path.relative_to(root).as_posix()

def valid_url(url):
    try:
        p = urlsplit(url)
        return (p.scheme == "https" and p.netloc.lower() in
                {"medlineplus.gov", "www.medlineplus.gov"}
                and p.path.startswith("/") and not p.query and not p.fragment
                and not p.path.casefold().startswith("/spanish/"))
    except ValueError:
        return False

class TextOnly(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0
    def handle_starttag(self, name, attrs):
        if name in ("script", "style"): self.hidden += 1
    def handle_endtag(self, name):
        if name in ("script", "style") and self.hidden: self.hidden -= 1
    def handle_data(self, data):
        if not self.hidden: self.parts.append(data)

def plain(elem):
    if elem is None: return ""
    # Serializing preserves markup as well as escaped HTML from the official XML.
    from xml.etree.ElementTree import tostring
    raw = tostring(elem, encoding="unicode", method="xml")
    parser = TextOnly()
    parser.feed(raw)
    # Some XML releases may contain HTML inside escaped text.
    parser2 = TextOnly()
    parser2.feed(" ".join(parser.parts))
    return " ".join(" ".join(parser2.parts).split())

def generated_date(value):
    if not value: return None
    for fmt in ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
        try: return datetime.strptime(value.strip(), fmt)
        except ValueError: pass
    return None

def read_medline(data):
    """Validate official XML structure without entity expansion or external loading."""
    if len(data) > MAX_XML_BYTES: raise ValueError("XML exceeds inspection size limit")
    root = None
    topics = []
    counts = Counter()
    seen = Counter()
    declared = None
    raw_date = ""
    depth = 0
    for event, elem in iterparse(io.BytesIO(data), events=("start", "end"),
                                  forbid_dtd=False, forbid_entities=True,
                                  forbid_external=True):
        if event == "start":
            depth += 1
            if root is None:
                root = elem
                if tag(root) != "health-topics":
                    raise ValueError("Not a MedlinePlus health-topic XML file")
                declared = root.attrib.get("total")
                raw_date = root.attrib.get("date-generated", root.attrib.get("dategenerated", ""))
            continue
        if depth == 2 and tag(elem) == "health-topic":
            counts["observed"] += 1
            language = elem.attrib.get("language", "").strip().casefold()
            counts[language or "missing_language"] += 1
            if language == "english":
                title = elem.attrib.get("title", "").strip()
                tid = elem.attrib.get("id", "").strip()
                url = elem.attrib.get("url", "").strip()
                summaries = children(elem, "full-summary")
                txt = plain(summaries[0]) if len(summaries) == 1 else ""
                aliases = sorted(set(" ".join(" ".join(e.itertext()).split())
                    for e in children(elem, "also-called") if "".join(e.itertext()).strip()))
                reasons = []
                if not title or not tid: reasons.append("missing_title_or_id")
                if not valid_url(url): reasons.append("unexpected_source_url")
                if len(summaries) != 1: reasons.append("missing_or_multiple_summary")
                if len(txt) < MIN_SUMMARY_CHARS: reasons.append("short_or_empty_summary")
                if "\ufffd" in txt: reasons.append("replacement_character_in_summary")
                seen[tid] += 1
                topics.append(dict(topic_id=tid,title=title,url=url,aliases=aliases,
                    date_created=elem.attrib.get("date-created",""),summary_characters=len(txt),
                    summary_words=len(txt.split()),reasons=reasons))
            root.remove(elem)
        depth -= 1
    if root is None or counts["observed"] == 0: raise ValueError("No health-topic records")
    if counts["english"] == 0: raise ValueError("No English topics")
    issues = []
    if declared is None or not declared.isdigit() or int(declared) != counts["observed"]:
        issues.append("declared_topic_count_missing_or_mismatch")
    if any(n > 1 for k,n in seen.items() if k): issues.append("duplicate_english_topic_ids")
    if counts["missing_language"] or sum(n for k,n in counts.items() if k not in
            {"observed","english","spanish","missing_language"}):
        issues.append("unexpected_topic_language")
    for t in topics:
        if t["topic_id"] and seen[t["topic_id"]] > 1:
            t["reasons"].append("duplicate_topic_id")
        t["eligible_for_mapping_review"] = not t["reasons"]
    dt = generated_date(raw_date)
    return dict(topics=topics,counts=dict(counts),declared_total=declared,
                generated_date=dt.isoformat() if dt else None,raw_generated_date=raw_date,
                issues=issues,valid_snapshot=not issues)

def xml_items(path):
    """Read XML or XML members of a ZIP in memory; never extract archive paths."""
    if path.suffix.lower() == ".xml":
        if path.stat().st_size > MAX_XML_BYTES: raise ValueError("Oversized XML")
        yield "", path.read_bytes()
    else:
        with zipfile.ZipFile(path) as z:
            members = [i for i in z.infolist() if not i.is_dir() and i.filename.lower().endswith(".xml")]
            if not members: raise ValueError("ZIP contains no XML files")
            if len(members) > 20 or sum(i.file_size for i in members) > MAX_XML_BYTES:
                raise ValueError("XML members exceed archive inspection limits")
            if len({i.filename for i in members}) != len(members):
                raise ValueError("Duplicate archive member names")
            for i in members:
                if i.flag_bits & 1: raise ValueError("Encrypted XML member")
                with z.open(i) as f: data = f.read(MAX_XML_BYTES + 1)
                if len(data) > MAX_XML_BYTES: raise ValueError("Oversized XML member")
                yield i.filename, data

def load_conditions(root, expected=49):
    path = root / "datasets/ddxplus/release_conditions.json"
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict): raise ValueError("Expected DDXPlus condition metadata object")
    conditions = []
    for key, value in data.items():
        if not isinstance(value, dict): raise ValueError("Invalid condition metadata item")
        name = value.get("cond-name-eng") or value.get("condition_name")
        if not isinstance(name,str) or not name.strip(): raise ValueError("Missing English condition name")
        if value.get("cond-name-eng") and value.get("condition_name") and norm(value["cond-name-eng"]) != norm(value["condition_name"]):
            raise ValueError("English DDXPlus metadata names disagree; use the English release")
        conditions.append({"condition":name.strip(),"metadata_key":key,
                           "icd10_id":value.get("icd10-id","")})
    if len(conditions) != expected or len({norm(x["condition"]) for x in conditions}) != expected:
        raise ValueError(f"Expected {expected} distinct DDXPlus conditions; found {len(conditions)}")
    manifest_path = root / "trained_models/runtime/prediction_manifest.json"
    checked = False
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        names = manifest.get("disease_names")
        if not isinstance(names,list) or any(not isinstance(n,str) for n in names):
            raise ValueError("Invalid prediction manifest disease_names")
        if len(names) != expected or set(names) != {c["condition"] for c in conditions}:
            raise ValueError("DDXPlus conditions do not exactly match the locked prediction manifest")
        checked = True
    return sorted(conditions,key=lambda c: norm(c["condition"])), checked, digest(path)

def choose_snapshot(snapshots, override=None):
    valid = [s for s in snapshots if s["valid_snapshot"]]
    if override:
        matches = [s for s in valid if s["source"] == override]
        if not matches: return None,"requested_snapshot_not_valid"
        return matches[0],"explicit_snapshot"
    # Deduplicate identical XML bytes, including ZIP versus extracted file.
    unique = {s["xml_sha256"]:s for s in sorted(valid,key=lambda s:s["source"],reverse=True)}
    if len(unique) == 1: return next(iter(unique.values())),"single_unique_valid_snapshot"
    if not unique: return None,"no_valid_snapshot"
    values = list(unique.values())
    if any(not s["generated_date"] for s in values): return None,"ambiguous_undated_snapshots"
    newest = max(s["generated_date"] for s in values)
    latest = [s for s in values if s["generated_date"] == newest]
    if len(latest) != 1: return None,"conflicting_latest_snapshots"
    return latest[0],"latest_declared_generation_date"

def map_conditions(conditions, topics):
    """Exact matches are only candidates; fuzzy/title similarity never approval."""
    index = defaultdict(list)
    eligible = [t for t in topics if t["eligible_for_mapping_review"]]
    for t in eligible:
        for value, method in [(t["title"],"exact_title")] + [(a,"exact_medlineplus_alias") for a in t["aliases"]]:
            if norm(value): index[norm(value)].append((t,method))
    rows = []
    for c in conditions:
        name = c["condition"]
        exact = {}
        for t,method in index.get(norm(name),[]):
            if t["topic_id"] not in exact or method=="exact_title":exact[t["topic_id"]]=(t,method)
        candidates = []
        if exact:
            for t,method in sorted(exact.values(),key=lambda x:(x[1]!="exact_title",x[0]["title"])):
                candidates.append(dict(topic_id=t["topic_id"],title=t["title"],url=t["url"],method=method))
            status = "exact_candidate_review" if len(candidates)==1 else "ambiguous_exact_candidates"
        else:
            # Similarity is a search aid only, not a synonym or clinical match.
            ranked = []
            for t in eligible:
                sim = max(SequenceMatcher(None,norm(name),norm(v),autojunk=False).ratio()
                          for v in [t["title"]]+t["aliases"])
                if sim >= .58: ranked.append((sim,t))
            for score,t in sorted(ranked,key=lambda x:(-x[0],x[1]["title"],x[1]["topic_id"]))[:5]:
                candidates.append(dict(topic_id=t["topic_id"],title=t["title"],url=t["url"],
                    method="lexical_suggestion_only",similarity=round(score,4)))
            status = "lexical_suggestions_review" if candidates else "no_candidate_found"
        rows.append({**c,"mapping_status":status,"candidates":candidates,
                     "approved":False,"care_content_verified":False})
    return rows

def inspect_pdf(path, root, source, conditions, page_rows, mentions):
    import pymupdf
    row=dict(source=source,path=label(path,root),type="pdf",size_bytes=path.stat().st_size,
             sha256=digest(path),status="pending",audience="clinician_reference_only",
             authenticity_verified=False,patient_care_approved=False)
    if row["size_bytes"]>MAX_PDF_BYTES:
        row.update(status="error",issue="PDF exceeds inspection size limit");return row
    patterns={c["condition"]:re.compile(r"(?<!\w)"+re.escape(norm(c["condition"]))+r"(?!\w)") for c in conditions}
    try:
        with pymupdf.open(path) as doc:
            if not doc.is_pdf: raise ValueError("Not a PDF")
            if doc.needs_pass: raise ValueError("Password-protected PDF")
            row["pages"]=doc.page_count
            if not 1<=doc.page_count<=MAX_PDF_PAGES: raise ValueError("PDF page count outside inspection limits")
            flags=Counter()
            for page in doc:
                n=page.number+1
                try:
                    raw=page.get_text("text",sort=True)
                    txt=" ".join(raw.split())
                    images=len(page.get_images(full=True))
                    replacement=txt.count("\ufffd")
                    if not txt: status="no_extractable_text"
                    elif replacement or len(txt)<MIN_PAGE_CHARS:status="sparse_or_corrupt_text"
                    else:status="text_present_unverified"
                    flags[status]+=1
                    page_rows.append(dict(source=source,path=row["path"],page=n,characters=len(txt),words=len(txt.split()),
                        embedded_image_entries=images,replacement_characters=replacement,status=status))
                    if status=="text_present_unverified":
                        line=norm(txt)
                        for name,pattern in patterns.items():
                            if pattern.search(line):
                                mentions.append(dict(condition=name,source=source,path=row["path"],page=n,
                                    status="literal_mention_only",approved=False))
                except Exception as exc:
                    flags["page_error"]+=1
                    page_rows.append(dict(source=source,path=row["path"],page=n,status="page_error",issue=type(exc).__name__))
            row.update(status="inspected",page_status_counts=dict(flags),
                       pages_needing_extraction_review=sum(v for k,v in flags.items() if k!="text_present_unverified"),
                       manual_layout_review_required=True)
    except Exception as exc:
        row.update(status="error",issue=f"{type(exc).__name__}: {str(exc)[:180]}")
    return row

def safe_csv_cell(value):
    if isinstance(value,(dict,list)):value=json.dumps(value,ensure_ascii=False,separators=(",",":"))
    if isinstance(value,str) and value.lstrip().startswith(("=","+","-","@","\t","\r")):
        return "'"+value
    return value

def write_json(path, data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def write_csv(path,rows,cols):
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore")
        w.writeheader()
        w.writerows({k:safe_csv_cell(r.get(k,"")) for k in cols} for r in rows)
    tmp.replace(path)

def scan(root, out, *, snapshot=None, expected=49):
    conditions,manifest_checked,cond_hash=load_conditions(root,expected)
    inventory=[];snapshots=[];pages=[];mentions=[];warnings=[]
    pdf_seen={}
    if not manifest_checked:warnings.append("Locked runtime manifest not found; condition names were not cross-checked")
    for source,extensions in (("medlineplus",{".xml",".zip"}),("icmr",{".pdf"}),("who",{".pdf"})):
        folder=root/"datasets"/source
        files=sorted((p for p in folder.rglob("*") if p.is_file() and not p.is_symlink() and p.suffix.lower() in extensions),key=lambda p:str(p).casefold()) if folder.is_dir() else []
        if not files:warnings.append(f"{source}: no supported files found")
        seen={}
        for path in files:
            try:
                sha=digest(path)
                info=dict(source=source,path=label(path,root),size_bytes=path.stat().st_size,
                          sha256=sha,type=path.suffix.lower().lstrip("."),authenticity_verified=False,
                          patient_care_approved=False)
                if sha in seen:
                    inventory.append({**info,"status":"duplicate_file","duplicate_of":seen[sha]});continue
                seen[sha]=info["path"]
                if source=="medlineplus":
                    for member,data in xml_items(path):
                        src=info["path"]+("::"+member if member else "")
                        try:
                            s=read_medline(data)
                            s.update(source=src,xml_sha256=hashlib.sha256(data).hexdigest())
                            snapshots.append(s)
                            inventory.append({**info,"member":member,"status":"inspected" if s["valid_snapshot"] else "invalid_snapshot",
                                "xml_sha256":s["xml_sha256"],"generated_date":s["generated_date"],
                                "topic_counts":s["counts"],"issues":s["issues"]})
                        except Exception as exc:
                            inventory.append({**info,"member":member,"status":"unsupported_or_invalid_xml",
                                "issue":f"{type(exc).__name__}: {str(exc)[:180]}"})
                else:
                    if sha in pdf_seen:
                        inventory.append({**info,"status":"duplicate_pdf_across_sources","duplicate_of":pdf_seen[sha]})
                        warnings.append(f"Same PDF bytes appear under different source folders: {info['path']}")
                        continue
                    pdf_seen[sha]=info["path"]
                    inventory.append(inspect_pdf(path,root,source,conditions,pages,mentions))
            except Exception as exc:
                inventory.append(dict(source=source,path=label(path,root),status="error",issue=f"{type(exc).__name__}: {str(exc)[:180]}"))
    selected,reason=choose_snapshot(snapshots,snapshot)
    topics=selected["topics"] if selected else []
    if not selected:warnings.append("MedlinePlus: no unambiguous valid snapshot selected; no mapping candidates produced")
    elif any(not t["eligible_for_mapping_review"] for t in topics):
        warnings.append("MedlinePlus: some English topics were excluded due to structural or text-quality issues")
    for source in ("icmr","who"):
        if not any(r["source"]==source and r["status"]=="inspected" for r in inventory):
            warnings.append(f"{source}: no successfully inspected PDFs; guideline coverage cannot be assessed")
    if any(p["status"]!="text_present_unverified" for p in pages):
        warnings.append("Some PDF pages need OCR or extraction review before indexing")
    mappings=map_conditions(conditions,topics)
    mention_by_condition=defaultdict(list)
    for m in mentions:mention_by_condition[m["condition"]].append(m)
    coverage=[]
    for m in mappings:
        pdfs=mention_by_condition[m["condition"]]
        coverage.append({**m,"icmr_literal_pages":sum(p["source"]=="icmr" for p in pdfs),
                         "who_literal_pages":sum(p["source"]=="who" for p in pdfs),
                         "candidate_count":len(m["candidates"])})
    status_counts=Counter(c["mapping_status"] for c in coverage)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"source_inventory.csv",inventory,["source","path","member","type","size_bytes","sha256","xml_sha256","generated_date",
        "status","duplicate_of","topic_counts","issues","issue","pages","page_status_counts","pages_needing_extraction_review",
        "manual_layout_review_required","audience","authenticity_verified","patient_care_approved"])
    write_csv(out/"medlineplus_topics.csv",topics,["topic_id","title","url","aliases","date_created","summary_characters","summary_words","eligible_for_mapping_review","reasons"])
    write_csv(out/"disease_coverage.csv",coverage,["condition","metadata_key","icd10_id","mapping_status","candidate_count","candidates",
        "icmr_literal_pages","who_literal_pages","approved","care_content_verified"])
    write_csv(out/"pdf_page_audit.csv",pages,["source","path","page","characters","words","embedded_image_entries","replacement_characters","status","issue"])
    write_csv(out/"pdf_condition_mentions.csv",mentions,["condition","source","path","page","status","approved"])
    # Separate review queue, deliberately not a production disease mapping.
    write_json(out/"mapping_review_queue.json",{"status":"unreviewed","approved_for_patient_use":False,
        "medlineplus_snapshot":selected["source"] if selected else None,
        "medlineplus_snapshot_sha256":selected["xml_sha256"] if selected else None,"conditions":coverage})
    summary=dict(project="ArogyaMitra AI",phase="18.1",status="inspection_completed" if selected else "inspection_needs_attention",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),condition_count=len(conditions),condition_metadata_sha256=cond_hash,
        locked_manifest_classes_verified=manifest_checked,medlineplus_selection_reason=reason,
        selected_medlineplus_snapshot=selected["source"] if selected else None,
        selected_medlineplus_sha256=selected["xml_sha256"] if selected else None,
        selected_medlineplus_generation_date=selected["generated_date"] if selected else None,
        xml_snapshots_inspected=len(snapshots),english_topics=len(topics),
        eligible_english_topics=sum(t["eligible_for_mapping_review"] for t in topics),
        topic_language_counts=selected["counts"] if selected else {},
        condition_mapping_status_counts=dict(status_counts),
        conditions_with_any_candidate=sum(bool(m["candidates"]) for m in mappings),
        approved_condition_mappings=0,clinical_accuracy_measured=False,patient_care_content_approved=False,
        pdf_files_inspected=sum(r["type"]=="pdf" and r["status"]=="inspected" for r in inventory if "type" in r),
        pdf_page_status_counts=dict(Counter(p["status"] for p in pages)),pdf_literal_mention_count=len(mentions),
        source_inventory_status_counts=dict(Counter(r["status"] for r in inventory)),
        source_status_counts={src:dict(Counter(r["status"] for r in inventory if r["source"]==src))
                              for src in ("medlineplus","icmr","who")},
        warnings=warnings,source_references=SOURCE_REFERENCES,attribution=ATTRIBUTION,
        limitations=["Exact title or alias matches are review candidates, not validated clinical equivalence.",
            "Lexical similarity and PDF text mentions do not establish disease identity, treatment coverage or urgency.",
            "PDF flowcharts, tables and scanned pages require manual layout/OCR review; no OCR was performed.",
            "File names, hashes and in-file URLs do not authenticate source provenance or license.",
            "No source text, treatment recommendation or patient data was exported; no model or database was changed."])
    write_json(out/"inspection_summary.json",summary)
    return summary

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT,help="Project root (defaults to parent of rag/)")
    parser.add_argument("--snapshot",help="Exact source path printed in inventory; ZIP member uses path::member")
    args=parser.parse_args()
    root=args.root.resolve();out=root/"reports/medical_dataset_inspection"
    try:
        summary=scan(root,out,snapshot=args.snapshot)
    except Exception as exc:
        print(f"[ERROR] Inspection could not complete: {type(exc).__name__}: {exc}",file=sys.stderr)
        print("Do not use old inspection reports as current evidence.",file=sys.stderr)
        return 2
    print(json.dumps(summary,indent=2,ensure_ascii=True))
    print("Reports saved:",out)
    return 0 if summary["status"]=="inspection_completed" else 1

if __name__=="__main__":
    sys.exit(main())

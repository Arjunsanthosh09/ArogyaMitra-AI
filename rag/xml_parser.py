"""Extract only inspected English MedlinePlus health-topic summaries."""
from __future__ import annotations
import io
from defusedxml.ElementTree import iterparse
from .document_loader import require, sha_text, source_key
from .medical_text_cleaner import summary_text, quality
from .inspect_medical_datasets import tag, children, ATTRIBUTION, SOURCE_REFERENCES

def parse_xml(inputs):
    accepted=[];review=[];observed=set();root=None;depth=0
    allowed=inputs["eligible_topics"];src=inputs["selected"]
    for event,e in iterparse(io.BytesIO(inputs["xml"]),events=("start","end"),
                             forbid_dtd=False,forbid_entities=True,forbid_external=True):
        if event=="start":
            depth+=1
            if root is None:
                root=e;require(tag(e)=="health-topics","Unexpected XML root")
            continue
        if depth==2 and tag(e)=="health-topic":
            if e.attrib.get("language","").strip().casefold()=="english":
                tid=e.attrib.get("id","").strip()
                require(tid not in observed,"Duplicate English topic identifier")
                observed.add(tid)
                meta=inputs["all_topics"].get(tid)
                require(meta is not None,"Unexpected English topic")
                if tid not in allowed:
                    review.append(dict(source="medlineplus",topic_id=tid,title=meta["title"],url=meta["url"],
                                       status="inspection_excluded",issues=meta["reasons"]))
                else:
                    summaries=children(e,"full-summary")
                    require(len(summaries)==1,"Summary structure changed")
                    text,headings,markup=summary_text(summaries[0])
                    issues=quality(text)+markup
                    if issues:
                        review.append(dict(source="medlineplus",topic_id=tid,title=meta["title"],url=meta["url"],
                                           status="extraction_review_required",issues=issues))
                    else:
                        accepted.append(dict(document_id="medlineplus:"+tid,source="medlineplus",
                            source_path=source_key(src),source_file_sha256=src["sha256"],source_content_sha256=src["xml_sha256"],
                            snapshot_date=inputs["summary"]["selected_medlineplus_generation_date"],
                            title=meta["title"],topic_id=tid,url=meta["url"],aliases=meta["aliases"],language="English",
                            source_attribution=ATTRIBUTION,terms_url=SOURCE_REFERENCES["medlineplus_terms"],
                            audience="general_health_education_candidate",text=text,headings=headings,
                            text_sha256=sha_text(text),characters=len(text),words=len(text.split()),
                            extraction_method="xml_full_summary",extraction_status="parsed_unreviewed",
                            authenticity_verified=False,clinical_reviewed=False,approved_for_patient_use=False,
                            eligible_for_research_index=True))
            root.remove(e)
        depth-=1
    require(observed==set(inputs["all_topics"]),"English topic list changed")
    return accepted,review

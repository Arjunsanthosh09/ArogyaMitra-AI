"""Create a downloadable PDF from the limited terminal research summary."""
from __future__ import annotations

from io import BytesIO
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

from .research_assessment_flow import TERMINAL
from .family_assessment_presentation import DISCLAIMER, STAGE_LABELS, urgency_view
from .research_urgency import terminal_urgency
from .research_care_education import education_matches_record, safe_url


def create_family_pdf(record, *, education=None):
    state=record["state"]
    if state["stage"] not in TERMINAL:
        raise ValueError("Only completed research summaries can be downloaded.")
    buffer=BytesIO()
    doc=SimpleDocTemplate(buffer,pagesize=A4,rightMargin=42,leftMargin=42,topMargin=44,bottomMargin=44,
                          title="ArogyaMitra AI - Family Health Assessment",author="ArogyaMitra AI")
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ArogyaTitle",fontSize=23,leading=28,textColor=colors.HexColor("#0F766E"),spaceAfter=12))
    styles.add(ParagraphStyle(name="ArogyaSmall",fontSize=9,leading=13,textColor=colors.HexColor("#475569"),spaceAfter=7))
    body=[]
    def paragraph(text,style="BodyText"):
        body.append(Paragraph(escape(str(text)),styles[style]))
        body.append(Spacer(1,7))
    paragraph("ArogyaMitra AI","ArogyaTitle")
    paragraph("FAMILY HEALTH ASSESSMENT","ArogyaSmall")
    paragraph(DISCLAIMER)
    paragraph("Reference: "+record["case_id"][:12].upper(),"ArogyaSmall")
    paragraph("Family profile reference: "+record["profile_id"][:12].upper(),"ArogyaSmall")
    paragraph("Profile age at assessment: "+str(state["age"])+" | Dataset category: "+state["sex"],"ArogyaSmall")
    paragraph("Created: "+str(record["created_at"]),"ArogyaSmall")
    paragraph("Outcome: "+STAGE_LABELS[state["stage"]],"Heading2")
    progress=state.get("progress",{})
    paragraph(f"Confirmed questions: {progress.get('answered_questions',0)} | Recorded evidence groups: {progress.get('recorded_evidence_groups',0)}")
    urgency = urgency_view(terminal_urgency(state, confirmed_simulated_input=True))
    if urgency:
        paragraph("Urgency rule result", "Heading2")
        paragraph(urgency["label"])
        paragraph(urgency["description"])
        for reason in urgency["reasons"]:
            paragraph("Rule explanation: " + reason, "ArogyaSmall")
        paragraph(urgency["caution"], "ArogyaSmall")
        paragraph(urgency["limitation"], "ArogyaSmall")
    result=state.get("result") or {}
    p=result.get("prediction") if state["stage"]=="result" else None
    if p:
        rows=[["Possible condition","Model score (not clinical probability)"]]
        for item in p["candidates"]:
            rows.append([Paragraph(escape(item["condition"]),styles["BodyText"]),f"{item['score']*100:.2f}%"])
        table=Table(rows,colWidths=[240,250],repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E1F2EE")),
                                  ("TEXTCOLOR",(0,0),(-1,0),colors.HexColor("#115E59")),
                                  ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
                                  ("VALIGN",(0,0),(-1,-1),"TOP"),("BOTTOMPADDING",(0,0),(-1,-1),9),
                                  ("LINEBELOW",(0,0),(-1,-1),0.5,colors.HexColor("#CBD5E1"))]))
        body.append(table);body.append(Spacer(1,12))
        paragraph("Selected model: "+p["source_model"])
        if p["agreement_votes"] is not None:paragraph(f"Model agreement: {p['agreement_votes']} of 6")
        if p["effects"]:
            paragraph("Model explanation (non-causal evidence removal)","Heading2")
            for item in p["effects"]:
                paragraph(f"{item['label']}: {item['delta']*100:+.3f} percentage points (model score change)","ArogyaSmall")
        else:paragraph("A local model explanation was unavailable or not returned.")
        paragraph("No treatment or personalized care recommendation is provided.")
        if education_matches_record(record, education):
            paragraph("Condition information and care education", "Heading2")
            paragraph(education["limitation"], "ArogyaSmall")
            for card in education["cards"]:
                paragraph(card["condition"], "Heading3")
                if card["status"] == "curated_education":
                    if card["scope"] == "broader_background":
                        paragraph("Broader background; not an exact condition match.", "ArogyaSmall")
                    if card["mode"] == "emergency_reference":
                        paragraph("This topic can require emergency care. The fictional category cannot rule it out.")
                    paragraph("Overview: " + card["overview"])
                    paragraph("Care information: " + card["care"])
                    for label, key in (("General comfort measure for confirmed condition", "comfort"),
                                       ("Precaution", "precautions"), ("Prevention", "prevention"),
                                       ("Warning sign", "warning_signs")):
                        for line in card[key]:
                            paragraph(label + ": " + line)
                        if not card[key] and key != "comfort":
                            paragraph(label + ": not covered by this short card.", "ArogyaSmall")
                    if card["comfort_withheld"]:
                        paragraph("Comfort examples withheld for this simulated candidate set or category.", "ArogyaSmall")
                    sources = card["sources"]
                else:
                    paragraph("No curated care education available; references only." if card["status"] == "reference_only"
                              else "No curated education or verified source mapping available.")
                    sources = card["references"]
                for src in sources:
                    if safe_url(src["url"]):
                        paragraph("Source: " + src["title"] + " | " + src["publisher"]
                                  + (" | " + src["scope"] if "scope" in src else "")
                                  + " | " + src["url"], "ArogyaSmall")
            paragraph("Separate curated source library " + education["library_version"]
                      + "; source check " + education["source_checked_on"]
                      + ". Warning lists are not exhaustive.", "ArogyaSmall")
        elif education is not None:
            paragraph("Verified care education is unavailable for this result.", "ArogyaSmall")

    else:
        paragraph(result.get("message","No research prediction is available."))
        for label in result.get("warning_labels",[]):paragraph("Reported configured warning: "+label)
    if result.get("action"):paragraph(result["action"])
    paragraph("Use sample cases only. For real symptoms, seek qualified medical advice.","ArogyaSmall")
    def footer(canvas,doc):
        canvas.saveState();canvas.setFont("Helvetica",8);canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(42,24,"ArogyaMitra AI | Not a clinical diagnosis")
        canvas.drawRightString(A4[0]-42,24,f"Page {doc.page}")
        canvas.restoreState()
    doc.build(body,onFirstPage=footer,onLaterPages=footer)
    buffer.seek(0)
    return buffer

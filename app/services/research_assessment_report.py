"""Create a downloadable PDF from the limited terminal research summary."""
from __future__ import annotations

from io import BytesIO
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

from .research_assessment_flow import TERMINAL,DISCLAIMER,STAGE_LABELS


def create_research_pdf(record):
    state=record["state"]
    if state["stage"] not in TERMINAL:
        raise ValueError("Only completed research summaries can be downloaded.")
    buffer=BytesIO()
    doc=SimpleDocTemplate(buffer,pagesize=A4,rightMargin=42,leftMargin=42,topMargin=44,bottomMargin=44,
                          title="ArogyaMitra AI - Simulated Research Assessment",author="ArogyaMitra AI")
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ArogyaTitle",fontSize=23,leading=28,textColor=colors.HexColor("#0F766E"),spaceAfter=12))
    styles.add(ParagraphStyle(name="ArogyaSmall",fontSize=9,leading=13,textColor=colors.HexColor("#475569"),spaceAfter=7))
    body=[]
    def paragraph(text,style="BodyText"):
        body.append(Paragraph(escape(str(text)),styles[style]))
        body.append(Spacer(1,7))
    paragraph("ArogyaMitra AI","ArogyaTitle")
    paragraph("SIMULATED RESEARCH ASSESSMENT","ArogyaSmall")
    paragraph(DISCLAIMER)
    paragraph("Reference: "+record["case_id"][:12].upper(),"ArogyaSmall")
    paragraph("Created: "+str(record["created_at"]),"ArogyaSmall")
    paragraph("Outcome: "+STAGE_LABELS[state["stage"]],"Heading2")
    progress=state.get("progress",{})
    paragraph(f"Confirmed questions: {progress.get('answered_questions',0)} | Recorded evidence groups: {progress.get('recorded_evidence_groups',0)}")
    result=state.get("result") or {}
    p=result.get("prediction") if state["stage"]=="result" else None
    if p:
        rows=[["Research condition candidate","Model score (not clinical probability)"]]
        for item in p["candidates"]:
            rows.append([Paragraph(escape(item["condition"]),styles["BodyText"]),f"{item['score']*100:.2f}%"])
        table=Table(rows,colWidths=[240,250],repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E1F2EE")),
                                  ("TEXTCOLOR",(0,0),(-1,0),colors.HexColor("#115E59")),
                                  ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
                                  ("VALIGN",(0,0),(-1,-1),"TOP"),("BOTTOMPADDING",(0,0),(-1,-1),9),
                                  ("LINEBELOW",(0,0),(-1,-1),0.5,colors.HexColor("#CBD5E1"))]))
        body.append(table);body.append(Spacer(1,12))
        paragraph("Selected research model: "+p["source_model"])
        if p["agreement_votes"] is not None:paragraph(f"Model agreement: {p['agreement_votes']} of 6")
        if p["effects"]:
            paragraph("Model explanation (non-causal evidence removal)","Heading2")
            for item in p["effects"]:
                paragraph(f"{item['label']}: {item['delta']*100:+.3f} percentage points (model score change)","ArogyaSmall")
        else:paragraph("A local model explanation was unavailable or not returned.")
        paragraph("No treatment or personalized care recommendation is provided.")
    else:
        paragraph(result.get("message","No research prediction is available."))
        for label in result.get("warning_labels",[]):paragraph("Reported configured warning: "+label)
    if result.get("action"):paragraph(result["action"])
    paragraph("No real patient information should be entered or used with this prototype.","ArogyaSmall")
    def footer(canvas,doc):
        canvas.saveState();canvas.setFont("Helvetica",8);canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(42,24,"Academic research demonstration · Not for clinical use")
        canvas.drawRightString(A4[0]-42,24,f"Page {doc.page}")
        canvas.restoreState()
    doc.build(body,onFirstPage=footer,onLaterPages=footer)
    buffer.seek(0)
    return buffer

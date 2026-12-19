"""Generate a private, paginated PDF snapshot without exposing clinical notes."""
from __future__ import annotations
from io import BytesIO
from xml.sax.saxutils import escape


class CardPDFTextError(ValueError):
    """Direct PDF cannot render a character reliably using the built-in fonts."""


def _pdf_text(value):
    value = str(value)
    # Avoid silently rendering unsupported scripts as black squares in a medical summary.
    try:
        value.encode("cp1252", errors="strict")
    except UnicodeEncodeError as exc:
        raise CardPDFTextError("Use the browser print view for non-Latin text.") from exc
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise CardPDFTextError("Use the browser print view for unsupported text.")
    return escape(value)


def create_card_pdf(card):
    # Lazy import so the card page still works without the optional PDF package.
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=42, rightMargin=42,
                            topMargin=43, bottomMargin=46, title="ArogyaMitra AI - Family Medical Card",
                            author="ArogyaMitra AI")
    ink, teal, muted = map(colors.HexColor, ("#163A42", "#12796C", "#536B73"))
    mist, line = map(colors.HexColor, ("#EAF6F3", "#D6E5E4"))
    styles = {
        "brand": ParagraphStyle("FCbrand", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=teal),
        "title": ParagraphStyle("FCtitle", fontName="Helvetica-Bold", fontSize=25, leading=30, textColor=ink),
        "section": ParagraphStyle("FCsection", fontName="Helvetica-Bold", fontSize=13, leading=18,
                                  textColor=teal, spaceBefore=10, spaceAfter=7, keepWithNext=True),
        "body": ParagraphStyle("FCbody", fontSize=10, leading=14, textColor=ink, splitLongWords=True),
        "small": ParagraphStyle("FCsmall", fontSize=9, leading=12, textColor=muted, splitLongWords=True),
        "label": ParagraphStyle("FClabel", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=teal),
        "notice": ParagraphStyle("FCnotice", fontSize=9, leading=13, textColor=colors.HexColor("#694C1E")),
    }

    def p(text, key="body"):
        return Paragraph(_pdf_text(text), styles[key])

    width = doc.width - 12  # allow the frame's internal padding
    story = [p("ArogyaMitra AI", "brand"), Spacer(1, 9), p("Family medical card", "title"),
             Spacer(1, 10), p(card["disclaimer"], "notice"), Spacer(1, 12)]
    story.extend([p(card["name"], "section"),
                  p(f"{card['relationship']} | Profile reference: {card['reference']}", "small"),
                  p(f"Snapshot: {card['generated_at']}", "small"), Spacer(1, 9)])
    details = Table([[p("AGE", "label"), p("GENDER", "label"), p("BLOOD GROUP (REPORTED)", "label")],
                     [p(card["age"]), p(card["gender"]), p(card["blood_group"])]],
                    colWidths=[width/3]*3, hAlign="LEFT")
    details.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,-1), mist),
                                  ("VALIGN", (0,0), (-1,-1), "TOP"),
                                  ("TOPPADDING", (0,0), (-1,-1), 9),
                                  ("BOTTOMPADDING", (0,0), (-1,-1), 9)]))
    story.append(details)
    story.append(p("Emergency contacts (sample)", "section"))
    if card["contacts"]:
        for contact in card["contacts"]:
            story.append(KeepTogether([p(f"{contact['slot']}: {contact['name']}", "label"),
                                      p(f"{contact['relationship']} | {contact['phone']}"), Spacer(1,6)]))
    else:
        story.append(p("No contact recorded.", "small"))
    story.extend([p("Recorded medical history", "section"),
                  p("Entries are owner-reported. Missing entries do not establish absence of illness, "
                    "allergies, or medication use. Notes and AI assessment candidates are excluded.", "small")])

    empty_groups = [group["category"] for group in card["groups"] if not group["records"]]
    if empty_groups:
        story.extend([Spacer(1,7), p("No entries recorded in: " + ", ".join(empty_groups) + ".", "small")])
    for group in card["groups"]:
        if not group["records"]:
            continue
        story.append(p(group["category"], "section"))
        rows = [[p("Record", "label"), p("Recorded status", "label"), p("Event date", "label")]]
        for item in group["records"]:
            rows.append([p(item["title"]), p(item["status"]), p(item["date"])])
        table = Table(rows, colWidths=[width*.55, width*.23, width*.22], repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), mist),
                                    ("VALIGN", (0,0), (-1,-1), "TOP"),
                                    ("LINEBELOW", (0,0), (-1,-1), .5, line),
                                    ("TOPPADDING", (0,0), (-1,-1), 7),
                                    ("BOTTOMPADDING", (0,0), (-1,-1), 7)]))
        story.append(table)

    def footer(canvas, _doc):
        canvas.saveState()
        canvas.setStrokeColor(line)
        canvas.line(42, 36, A4[0]-42, 36)
        canvas.setFillColor(muted)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(42, 23, "ArogyaMitra AI | Private sample summary")
        canvas.drawRightString(A4[0]-42, 23, f"Page {_doc.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    buffer.seek(0)
    return buffer

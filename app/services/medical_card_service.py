from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

from app.models.patient import Patient
from app.models.medical_card import MedicalCard
from app.models.emergency_contact import EmergencyContact
from app.utils.validators import calculate_age


class MedicalCardService:

    @staticmethod
    def get_card_data(user_id):

        patient = Patient.get_by_user_id(user_id)

        if patient is None:
            return None

        patient_id = patient["id"]

        card = MedicalCard.get_by_patient_id(
            patient_id
        )

        history = MedicalCard.get_medical_history(
            patient_id
        )

        primary_contact = EmergencyContact.get_primary(
            patient_id
        )

        conditions = []
        allergies = []
        medications = []

        for record in history:

            category = record["category"]

            status = str(
                record.get("status") or "unknown"
            ).lower()

            title = (
                record.get("title")
                or record.get("record_title")
                or record["description"]
            )

            item = {
                "title": title,
                "status": status,
                "description": record["description"]
            }

            if category in (
                "condition",
                "chronic_condition"
            ) and status != "resolved":

                conditions.append(item)

            elif category == "allergy":

                allergies.append(item)

            elif category == "medication" and status != "resolved":

                medications.append(item)

        date_of_birth = patient.get("date_of_birth")

        age = calculate_age(date_of_birth)

        return {
            "card_id": f"AM-{patient_id:06d}",
            "patient": patient,
            "age": age,
            "conditions": conditions,
            "allergies": allergies,
            "medications": medications,
            "primary_contact": primary_contact,
            "emergency_notes": (
                card.get("emergency_notes") or ""
                if card else ""
            ),
            "updated_at": (
                card.get("updated_at")
                if card else None
            ),
            "generated_at": datetime.now()
        }

    @staticmethod
    def generate_pdf(data):

        buffer = BytesIO()

        # Brand Colours

        dark = colors.HexColor("#103E43")
        primary = colors.HexColor("#168779")
        light = colors.HexColor("#E5F3EF")
        pale = colors.HexColor("#F5FAF8")
        border = colors.HexColor("#C9E5DE")
        muted = colors.HexColor("#64748B")

        danger = colors.HexColor("#B42335")
        danger_light = colors.HexColor("#FFF1F2")
        danger_border = colors.HexColor("#E8A9B2")

        white = colors.white

        document = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=32,
            leftMargin=32,
            topMargin=30,
            bottomMargin=40,
            title="ArogyaMitra AI - Digital Medical Card",
            author="ArogyaMitra AI"
        )

        width = document.width

        # Typography

        styles = {

            "brand": ParagraphStyle(
                "Brand",
                fontName="Helvetica-Bold",
                fontSize=23,
                leading=28,
                textColor=white
            ),

            "subtitle": ParagraphStyle(
                "Subtitle",
                fontName="Helvetica",
                fontSize=10,
                leading=14,
                textColor=light
            ),

            "name": ParagraphStyle(
                "PatientName",
                fontName="Helvetica-Bold",
                fontSize=22,
                leading=27,
                textColor=dark
            ),

            "body": ParagraphStyle(
                "MedicalBody",
                fontName="Helvetica",
                fontSize=10,
                leading=14,
                textColor=dark,
                splitLongWords=True
            ),

            "label": ParagraphStyle(
                "MedicalLabel",
                fontName="Helvetica",
                fontSize=9,
                leading=13,
                textColor=muted
            ),

            "heading": ParagraphStyle(
                "MedicalHeading",
                fontName="Helvetica-Bold",
                fontSize=12,
                leading=16,
                textColor=dark,
                keepWithNext=True
            ),

            "allergy": ParagraphStyle(
                "AllergyHeading",
                fontName="Helvetica-Bold",
                fontSize=12,
                leading=16,
                textColor=danger,
                keepWithNext=True
            ),

            "blood": ParagraphStyle(
                "BloodGroup",
                fontName="Helvetica-Bold",
                fontSize=27,
                leading=32,
                textColor=danger,
                alignment=1
            ),

            "blood_label": ParagraphStyle(
                "BloodLabel",
                fontName="Helvetica",
                fontSize=9,
                leading=12,
                textColor=muted,
                alignment=1
            ),

            "disclaimer": ParagraphStyle(
                "Disclaimer",
                fontName="Helvetica",
                fontSize=8.5,
                leading=12,
                textColor=muted,
                alignment=1
            )
        }

        def safe(value):

            if value is None or value == "":
                return "Not provided"

            return escape(str(value)).replace(
                "\n", "<br/>"
            )

        def paragraph(value, style="body"):

            return Paragraph(
                safe(value),
                styles[style]
            )

        story = []

        patient = data["patient"]

        # ==================================
        # BRAND HEADER
        # ==================================

        header = Table(
            [[
                [
                    paragraph(
                        "ArogyaMitra AI",
                        "brand"
                    ),
                    Spacer(1, 3),
                    paragraph(
                        "DIGITAL MEDICAL CARD",
                        "subtitle"
                    )
                ],
                paragraph(
                    "Personal Health Record",
                    "subtitle"
                )
            ]],
            colWidths=[
                width * 0.70,
                width * 0.30
            ]
        )

        header.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), dark),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 16),
            ("RIGHTPADDING", (0, 0), (-1, -1), 16),
            ("TOPPADDING", (0, 0), (-1, -1), 16),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 16)
        ]))

        story.append(header)
        story.append(Spacer(1, 12))


        # ==================================
        # PATIENT IDENTITY
        # ==================================

        district = patient.get("district")

        location = (
            f"{district}, Kerala"
            if district else "District not provided"
        )

        identity = Table(
            [[
                [
                    paragraph(
                        patient.get("full_name"),
                        "name"
                    ),
                    Spacer(1, 4),
                    Paragraph(
                        "<b>ID: " +
                        safe(data["card_id"]) +
                        "</b>",
                        styles["body"]
                    ),
                    Spacer(1, 4),
                    paragraph(location, "label")
                ],
                [
                    paragraph(
                        "Blood Group",
                        "blood_label"
                    ),
                    paragraph(
                        patient.get("blood_group") or "N/A",
                        "blood"
                    )
                ]
            ]],
            colWidths=[
                width * 0.76,
                width * 0.24
            ]
        )

        identity.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), pale),
            ("BACKGROUND", (1, 0), (1, 0), danger_light),
            ("BOX", (0, 0), (0, 0), 0.6, border),
            ("BOX", (1, 0), (1, 0), 0.6, danger_border),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 13),
            ("RIGHTPADDING", (0, 0), (-1, -1), 13),
            ("TOPPADDING", (0, 0), (-1, -1), 13),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 13)
        ]))

        story.append(identity)
        story.append(Spacer(1, 10))


        # ==================================
        # PERSONAL INFORMATION
        # ==================================

        dob = patient.get("date_of_birth")

        dob_text = (
            dob.strftime("%d %B %Y")
            if dob else "Not provided"
        )

        age_text = (
            f'{data["age"]} years'
            if data["age"] is not None
            else "Not provided"
        )

        language = {
            "en": "English",
            "ml": "Malayalam"
        }.get(
            patient.get("preferred_language"),
            "Not provided"
        )

        def detail(label, value):

            return [
                paragraph(label, "label"),
                Paragraph(
                    "<b>" + safe(value) + "</b>",
                    styles["body"]
                )
            ]

        details = Table(
            [
                [
                    detail("Date of Birth", dob_text),
                    detail("Age", age_text)
                ],
                [
                    detail(
                        "Sex",
                        (patient.get("sex") or
                         "Not provided").title()
                    ),
                    detail(
                        "Preferred Language",
                        language
                    )
                ]
            ],
            colWidths=[width / 2, width / 2]
        )

        details.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), white),
            ("BOX", (0, 0), (-1, -1), 0.6, border),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, border),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 13),
            ("RIGHTPADDING", (0, 0), (-1, -1), 13),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8)
        ]))

        story.append(details)
        story.append(Spacer(1, 12))


        # ==================================
        # MEDICAL INFORMATION PANELS
        # ==================================

        def medical_section(
            heading,
            records,
            empty_message,
            allergy=False
        ):

            background = (
                danger_light if allergy else pale
            )

            line_color = (
                danger_border if allergy else border
            )

            heading_style = (
                "allergy" if allergy else "heading"
            )

            rows = [
                [paragraph(heading, heading_style)]
            ]

            if records:

                for record in records:

                    record_text = (
                        safe(record["title"]) +
                        " (" +
                        safe(record["status"]).title() +
                        ")"
                    )

                    rows.append([
                        Paragraph(
                            record_text,
                            styles["body"]
                        )
                    ])

            else:

                rows.append([
                    paragraph(empty_message)
                ])

            table = Table(
                rows,
                colWidths=[width],
                repeatRows=1,
                splitByRow=1
            )

            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1),
                 background),

                ("BOX", (0, 0), (-1, -1),
                 0.7, line_color),

                ("LEFTPADDING", (0, 0), (-1, -1), 13),
                ("RIGHTPADDING", (0, 0), (-1, -1), 13),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "TOP")
            ]))

            return table

        story.append(
            medical_section(
                "Reported Medical Conditions",
                data["conditions"],
                "No conditions reported."
            )
        )

        story.append(Spacer(1, 8))

        story.append(
            medical_section(
                "Reported Allergies",
                data["allergies"],
                "No allergies reported.",
                allergy=True
            )
        )

        story.append(Spacer(1, 8))

        story.append(
            medical_section(
                "Reported Medications",
                data["medications"],
                "No medications reported."
            )
        )

        story.append(Spacer(1, 12))


        # ==================================
        # EMERGENCY CONTACT
        # ==================================

        contact = data["primary_contact"]

        contact_rows = [
            [
                paragraph(
                    "Primary Emergency Contact",
                    "heading"
                ),
                ""
            ]
        ]

        if contact:

            contact_rows.extend([
                [
                    paragraph("Name", "label"),
                    paragraph(contact.get("full_name"))
                ],
                [
                    paragraph("Relationship", "label"),
                    paragraph(contact.get("relationship"))
                ],
                [
                    paragraph("Mobile", "label"),
                    paragraph(
                        "+91 " + str(contact["phone"])
                        if contact.get("phone")
                        else "Not provided"
                    )
                ]
            ])

            if contact.get("alternate_phone"):

                contact_rows.append([
                    paragraph("Alternative", "label"),
                    paragraph(
                        "+91 " +
                        str(contact["alternate_phone"])
                    )
                ])

        else:

            contact_rows.append([
                paragraph(
                    "No primary emergency contact configured."
                ),
                ""
            ])

        contact_table = Table(
            contact_rows,
            colWidths=[
                width * 0.25,
                width * 0.75
            ],
            repeatRows=1
        )

        contact_commands = [
            ("SPAN", (0, 0), (1, 0)),
            ("BACKGROUND", (0, 0), (-1, 0), light),
            ("BOX", (0, 0), (-1, -1), 0.7, border),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
        ]

        if not contact:

            contact_commands.append(
                ("SPAN", (0, 1), (1, 1))
            )

        contact_table.setStyle(
            TableStyle(contact_commands)
        )

        story.append(contact_table)
        story.append(Spacer(1, 8))


        # ==================================
        # EMERGENCY NOTES
        # ==================================

        notes_header = Table(
            [[paragraph(
                "Emergency Notes",
                "heading"
            )]],
            colWidths=[width]
        )

        notes_header.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), light),
            ("BOX", (0, 0), (-1, -1), 0.7, border),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
        ]))

        notes_header.keepWithNext = True

        story.append(notes_header)
        story.append(Spacer(1, 5))

        story.append(
            paragraph(
                data["emergency_notes"]
                or "No emergency notes provided."
            )
        )

        story.append(Spacer(1, 13))


        # ==================================
        # VERIFICATION DISCLAIMER
        # ==================================

        story.append(
            Paragraph(
                "<b>Self-reported information. "
                "Not medically verified.</b>",
                styles["disclaimer"]
            )
        )

        story.append(Spacer(1, 4))

        story.append(
            paragraph(
                "Missing records do not establish "
                "the absence of a medical condition "
                "or allergy.",
                "disclaimer"
            )
        )

        story.append(Spacer(1, 4))

        story.append(
            paragraph(
                "Academic healthcare prototype. "
                "Not a substitute for professional "
                "medical assessment.",
                "disclaimer"
            )
        )


        # ==================================
        # PAGE FOOTER
        # ==================================

        def draw_footer(canvas, doc):

            canvas.saveState()

            page_width, page_height = A4

            canvas.setFillColor(dark)

            canvas.roundRect(
                32,
                12,
                page_width - 64,
                24,
                5,
                fill=1,
                stroke=0
            )

            canvas.setFont("Helvetica-Bold", 8)
            canvas.setFillColor(white)

            canvas.drawString(
                43,
                21,
                "ArogyaMitra AI | Private Medical Record"
            )

            canvas.setFont("Helvetica", 8)

            canvas.drawRightString(
                page_width - 43,
                21,
                f"Page {doc.page}"
            )

            canvas.restoreState()

        story.append(Spacer(1, 6))

        story.append(
            paragraph(
                "Generated: " +
                data["generated_at"].strftime(
                    "%d %B %Y, %I:%M %p"
                ),
                "disclaimer"
            )
        )

        document.build(
            story,
            onFirstPage=draw_footer,
            onLaterPages=draw_footer
        )

        buffer.seek(0)

        return buffer
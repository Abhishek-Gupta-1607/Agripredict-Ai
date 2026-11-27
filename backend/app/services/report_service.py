"""
ReportLab PDF Report Service (Core endpoint backing `/api/v1/reports/{prediction_id}`).
Expanded with rich styling and multi-section summaries in Phase 11.
"""

from io import BytesIO
from typing import Any, Dict, List, Optional
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_prediction_pdf_bytes(report_data: Dict[str, Any]) -> bytes:
    """Build a downloadable PDF advisory report for a stored prediction."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AgriTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#14532d"),
        fontSize=18,
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "AgriH2",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#166534"),
        fontSize=12,
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = styles["BodyText"]

    story: List[Any] = []
    story.append(Paragraph("AgriPredict AI — Crop Yield & Farm Advisory Report", title_style))
    story.append(
        Paragraph(
            f"<b>Prediction ID:</b> {report_data.get('prediction_id')} &nbsp;|&nbsp; "
            f"<b>Model Version:</b> {report_data.get('model_version')} &nbsp;|&nbsp; "
            f"<b>Date:</b> {report_data.get('prediction_date')}",
            body_style,
        )
    )
    story.append(Spacer(1, 10))

    # Farm & Prediction Summary Table
    rows = [
        ["Farmer", str(report_data.get("farmer_name", "N/A"))],
        ["Location", f"{report_data.get('district', 'N/A')}, {report_data.get('state', 'N/A')}"],
        ["Crop & Season", f"{report_data.get('crop', 'N/A')} ({report_data.get('season', 'N/A')})"],
        ["Cultivated Area", f"{report_data.get('area_hectares', 'N/A')} hectares"],
        ["Predicted Yield", f"{report_data.get('predicted_yield_t_ha', 'N/A')} tonnes/ha"],
        ["Estimated Total Production", f"{report_data.get('estimated_production_tonnes', 'N/A')} tonnes"],
        ["Regional Crop Average", f"{report_data.get('regional_crop_average_t_ha', 'N/A')} tonnes/ha"],
    ]
    tbl = Table(rows, colWidths=[170, 330])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0fdf4")),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#14532d")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbf7d0")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 10))

    # SHAP Explanation
    shap_top3 = report_data.get("shap_top_3") or []
    if shap_top3:
        story.append(Paragraph("Explainable AI (SHAP) Top Drivers", h2_style))
        for item in shap_top3:
            story.append(Paragraph(f"• {item.get('explanation', '')}", body_style))

    # Advisory Details (if attached)
    advisory = report_data.get("advisory") or {}
    if advisory:
        story.append(Paragraph("Farm Advisory Summary", h2_style))
        story.append(Paragraph(str(advisory.get("situation_summary", "")), body_style))
        actions = advisory.get("recommended_action") or []
        if actions:
            story.append(Paragraph("Recommended Actions", h2_style))
            for act in actions[:6]:
                story.append(Paragraph(f"• {act}", body_style))
        sources = advisory.get("supporting_source") or []
        if sources:
            story.append(Paragraph("Supporting Sources", h2_style))
            for src in sources[:6]:
                story.append(Paragraph(f"• {src}", body_style))

    story.append(Spacer(1, 12))
    story.append(Paragraph("Limitations & Disclaimer", h2_style))
    story.append(
        Paragraph(
            "Predictions reflect district-level historical statistical patterns and do not "
            "guarantee actual harvest output. SHAP values reflect model behavior, not proven "
            "causality. Always verify fertilizer doses with a Soil Health Card or local KVK/PAU expert.",
            body_style,
        )
    )

    doc.build(story)
    return buffer.getvalue()

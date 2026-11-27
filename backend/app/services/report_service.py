"""
Phase 11: Professional Multi-Section ReportLab PDF Advisory Report Generator.

Generates clean, farmer-friendly A4 PDF reports containing all required sections:
  1. Farmer & Farm Details
  2. Location, Crop & Season
  3. Soil & Weather Information (explicitly marking missing data)
  4. Predicted Yield, Total Production & Regional Comparison
  5. Crop Recommendation (Top-3 if available)
  6. Fertilizer, Irrigation & Agronomy Guidance
  7. Weather Risk Alerts
  8. Explainable AI (SHAP) Drivers
  9. Supporting Sources (PAU / Rule Citations)
 10. Model Version, Prediction Date, Limitations & Disclaimer
"""

from io import BytesIO
from typing import Any, Dict, List
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PRIMARY_GREEN = colors.HexColor("#14532d")
MID_GREEN = colors.HexColor("#166534")
LIGHT_GREEN = colors.HexColor("#f0fdf4")
BORDER_GREEN = colors.HexColor("#bbf7d0")
AMBER_BG = colors.HexColor("#fffbeb")
AMBER_BORDER = colors.HexColor("#fde68a")
SLATE_TEXT = colors.HexColor("#334155")


def _draw_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(40, 24, "AgriPredict AI — Decision Support Report (Not a substitute for certified Soil Lab / KVK advice)")
    canvas.drawRightString(A4[0] - 40, 24, f"Page {doc.page}")
    canvas.restoreState()


def _styled_kv_table(rows: List[List[str]], bg=LIGHT_GREEN, border=BORDER_GREEN) -> Table:
    tbl = Table(rows, colWidths=[175, 340])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), bg),
                ("TEXTCOLOR", (0, 0), (0, -1), PRIMARY_GREEN),
                ("TEXTCOLOR", (1, 0), (1, -1), SLATE_TEXT),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, border),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def generate_prediction_pdf_bytes(report_data: Dict[str, Any]) -> bytes:
    """Build a complete, professional PDF advisory report and return raw PDF bytes."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=38,
        bottomMargin=42,
    )
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "AgriTitle",
        parent=styles["Title"],
        textColor=PRIMARY_GREEN,
        fontSize=17,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "AgriSub",
        parent=styles["BodyText"],
        textColor=colors.HexColor("#475569"),
        fontSize=9,
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "AgriH2",
        parent=styles["Heading2"],
        textColor=MID_GREEN,
        fontSize=11.5,
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "AgriBody",
        parent=styles["BodyText"],
        textColor=SLATE_TEXT,
        fontSize=9.2,
        leading=13,
        spaceAfter=3,
    )

    story: List[Any] = []

    story.append(Paragraph("AgriPredict AI — Crop Yield & Farm Advisory Report", title_style))
    story.append(
        Paragraph(
            f"<b>Prediction ID:</b> {report_data.get('prediction_id', 'N/A')} &nbsp;|&nbsp; "
            f"<b>Model Version:</b> {report_data.get('model_version', 'v1.0.0')} &nbsp;|&nbsp; "
            f"<b>Date:</b> {report_data.get('prediction_date', 'N/A')}",
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER_GREEN, spaceAfter=8))

    # 1. Farmer, Farm, Location, Crop & Season
    story.append(Paragraph("1. Farmer, Farm & Crop Details", h2_style))
    farm_rows = [
        ["Farmer Name", str(report_data.get("farmer_name", "N/A"))],
        ["Farm Name", str(report_data.get("farm_name", "Unspecified Farm"))],
        ["Location", f"{report_data.get('district', 'N/A')}, {report_data.get('state', 'N/A')}"],
        ["Crop & Growing Season", f"{report_data.get('crop', 'N/A')} — {report_data.get('season', 'N/A')}"],
        ["Cultivated Area", f"{report_data.get('area_hectares', 'N/A')} hectares"],
        ["Irrigation Type", str(report_data.get("irrigation_type", "Not specified"))],
    ]
    story.append(_styled_kv_table(farm_rows))

    # 2. Yield Prediction & Uncertainty
    story.append(Paragraph("2. Yield Prediction & Production Estimate", h2_style))
    interval = report_data.get("prediction_interval_t_ha")
    interval_str = (
        f"[{interval[0]:.2f}, {interval[1]:.2f}] t/ha"
        if isinstance(interval, (list, tuple)) and len(interval) == 2
        else "N/A"
    )
    yield_rows = [
        ["Predicted Yield", f"{report_data.get('predicted_yield_t_ha', 'N/A')} tonnes/hectare"],
        ["Estimated Total Production", f"{report_data.get('estimated_production_tonnes', 'N/A')} tonnes"],
        ["Prediction Uncertainty Band", interval_str],
        ["Regional Crop Average", f"{report_data.get('regional_crop_average_t_ha', 'N/A')} tonnes/hectare"],
        ["National Crop Average", f"{report_data.get('national_crop_average_t_ha', 'N/A')} tonnes/hectare"],
    ]
    story.append(_styled_kv_table(yield_rows))

    # 3. Soil & Weather Information
    story.append(Paragraph("3. Soil & Weather Information", h2_style))
    soil = report_data.get("soil") or {}
    weather = report_data.get("weather") or {}
    soil_str = (
        f"N: {soil.get('n_status') or 'Not tested'} | "
        f"P: {soil.get('p_status') or 'Not tested'} | "
        f"K: {soil.get('k_status') or 'Not tested'} | "
        f"pH: {soil.get('ph') if soil.get('ph') is not None else 'Not tested'} "
        f"({'Lab Verified' if soil.get('lab_verified') else 'Unverified / Self-Reported'})"
    )
    wx_str = (
        f"Source Nature: {weather.get('data_nature', 'Not provided')} | "
        f"Temp: {weather.get('temp_c', 'N/A')} °C | "
        f"Humidity: {weather.get('humidity_pct', 'N/A')} % | "
        f"24h Rain: {weather.get('rainfall_mm_24h', 'N/A')} mm"
        if weather
        else "No live or manual weather snapshot attached."
    )
    story.append(_styled_kv_table([["Soil Profile", soil_str], ["Weather Snapshot", wx_str]]))

    # 4. Weather Alerts
    weather_alerts = report_data.get("weather_alerts") or []
    story.append(Paragraph("4. Weather Risk Alerts", h2_style))
    if weather_alerts:
        for al in weather_alerts:
            story.append(
                Paragraph(
                    f"• <b>[{al.get('alert_type', 'ALERT')} — {str(al.get('severity', '')).upper()}]</b> "
                    f"{al.get('message', '')}",
                    body_style,
                )
            )
    else:
        story.append(Paragraph("No acute weather-risk alerts triggered for the provided inputs.", body_style))

    # 5. Crop Recommendation (Top-3)
    top3_rec = report_data.get("crop_recommendation_top3") or []
    if top3_rec:
        story.append(Paragraph("5. Top-3 Crop Suggestions (Soil & Climate Classifier)", h2_style))
        rec_rows = [["Rank", "Crop", "Model Probability", "Yield Model Supported"]]
        for item in top3_rec:
            rec_rows.append(
                [
                    f"#{item.get('rank', '')}",
                    str(item.get("crop", "")).title(),
                    f"{item.get('confidence_pct', 0):.1f}%",
                    "Yes" if item.get("yield_model_supported") else "No",
                ]
            )
        rec_tbl = Table(rec_rows, colWidths=[60, 175, 140, 140])
        rec_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), MID_GREEN),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GREEN),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(rec_tbl)
    else:
        story.append(Paragraph("5. Crop Recommendation", h2_style))
        story.append(Paragraph("No separate Engine B NPK classification was run for this prediction.", body_style))

    # 6. SHAP Explanation
    story.append(Paragraph("6. Explainable AI (SHAP) Key Drivers", h2_style))
    shap_top3 = report_data.get("shap_top_3") or []
    if shap_top3:
        for item in shap_top3:
            story.append(Paragraph(f"• {item.get('explanation', '')}", body_style))
    else:
        story.append(Paragraph("SHAP feature attribution not available for this record.", body_style))

    # 7. Fertilizer, Irrigation & Agronomy Advice
    story.append(Paragraph("7. Fertilizer, Irrigation & Agronomy Guidance", h2_style))
    advisory = report_data.get("advisory") or {}
    if advisory.get("situation_summary"):
        story.append(Paragraph(f"<b>Situation:</b> {advisory['situation_summary']}", body_style))
    actions = advisory.get("recommended_action") or []
    if actions:
        for act in actions[:8]:
            story.append(Paragraph(f"• {act}", body_style))
    else:
        story.append(
            Paragraph(
                "No custom hybrid advisory attached yet. Generate an advisory from the Farm Advisory page for fertilizer, irrigation, and growth-stage guidance.",
                body_style,
            )
        )

    # 8. Supporting Sources
    story.append(Paragraph("8. Supporting Agricultural Sources", h2_style))
    sources = advisory.get("supporting_source") or []
    rag_cits = report_data.get("rag_citations") or []
    combined_sources = list(dict.fromkeys(list(sources) + [
        f"{c.get('document_title')} ({c.get('source_institution')}, Page {c.get('page_number')})"
        for c in rag_cits
    ]))
    if combined_sources:
        for src in combined_sources[:8]:
            story.append(Paragraph(f"• {src}", body_style))
    else:
        story.append(Paragraph("Historical yield model trained on India district statistics (1997–2019).", body_style))

    # 9. Limitations & Disclaimer
    story.append(Spacer(1, 6))
    story.append(Paragraph("9. Limitations & Disclaimer", h2_style))
    limitations = report_data.get("limitations") or [
        "Yield predictions operate at district × crop × season resolution and do not guarantee plot-level harvest.",
        "SHAP explanations describe ML model behavior relative to its baseline — NOT proven causal relationships.",
        "Never apply fertilizer or soil amendments (lime/gypsum) without a certified laboratory Soil Health Card.",
    ]
    disc_rows = [[Paragraph(f"• {lim}", body_style)] for lim in limitations]
    disc_tbl = Table(disc_rows, colWidths=[515])
    disc_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), AMBER_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, AMBER_BORDER),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(disc_tbl)

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return buffer.getvalue()

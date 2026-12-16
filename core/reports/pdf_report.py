import os
import tempfile
from datetime import datetime
from xml.sax.saxutils import escape as xml_escape

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, ListFlowable, ListItem, Image, Table, TableStyle
)

from .schema import SecurityReport, SEVERITY_ORDER
from .charts import render_severity_chart, render_framework_chart
from ..structured import is_valid_mermaid

SEVERITY_COLORS = {
    "Critical": colors.HexColor("#8B0000"),
    "High": colors.HexColor("#C0392B"),
    "Medium": colors.HexColor("#E67E22"),
    "Low": colors.HexColor("#218738"),
    "Informational": colors.HexColor("#5D6D7E"),
}

_EM_DASH = "\u2014"


def _unescape_llm_text(text: str) -> str:
    """Decode literal escape sequences (\\n, \\t, \\\", \\') left over from LLM JSON output."""
    if not text:
        return ""
    cleaned = str(text)
    cleaned = cleaned.replace("\\r\\n", "\n")
    cleaned = cleaned.replace("\\n", "\n")
    cleaned = cleaned.replace("\\t", "    ")
    cleaned = cleaned.replace('\\"', '"')
    cleaned = cleaned.replace("\\'", "'")
    return cleaned.strip()


def _sanitize_paragraph(text: str, preserve_newlines: bool = True) -> str:
    """Unescape LLM artifacts, escape XML characters for ReportLab, and convert newlines to <br/>."""
    cleaned = _unescape_llm_text(text)
    safe = xml_escape(cleaned)
    if preserve_newlines:
        safe = safe.replace("\r\n", "\n").replace("\n", "<br/>")
    else:
        safe = safe.replace("\r\n", " ").replace("\n", " ")
    return safe


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle(name="CenterTitle", parent=ss["Title"], alignment=1))
    ss.add(ParagraphStyle(name="CenterSub", parent=ss["Normal"], alignment=1,
                           textColor=colors.HexColor("#5D6D7E"), fontSize=13))
    ss.add(ParagraphStyle(name="Label", parent=ss["Normal"], fontName="Helvetica-Bold"))
    ss.add(ParagraphStyle(name="Mono", parent=ss["Code"], fontName="Courier", fontSize=9))
    ss.add(ParagraphStyle(
        name="Evidence",
        parent=ss["BodyText"],
        fontName="Courier",
        fontSize=8.5,
        leading=11.5,
        leftIndent=6,
        rightIndent=6,
        backColor=colors.HexColor("#F4F6F7"),
        borderPadding=6,
        spaceBefore=2,
        spaceAfter=6,
    ))
    return ss


def _severity_color(sev: str) -> str:
    c = SEVERITY_COLORS.get(sev, colors.black)
    return f"#{c.hexval()[2:]}"


def render_pdf(report: SecurityReport, output_path: str) -> str:
    doc = SimpleDocTemplate(output_path, pagesize=LETTER,
                             topMargin=0.9 * inch, bottomMargin=0.9 * inch)
    ss = _styles()
    story = []

    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph(_sanitize_paragraph(report.title, preserve_newlines=False), ss["CenterTitle"]))
    story.append(Paragraph("Cybersecurity Assessment Report", ss["CenterSub"]))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(datetime.now().strftime("%d %B %Y"), ss["CenterSub"]))
    story.append(PageBreak())

    story.append(Paragraph("1. Client Context", ss["Heading1"]))
    story.append(Paragraph(_sanitize_paragraph(report.client_context), ss["BodyText"]))
    story.append(Spacer(1, 0.15 * inch))

    story.append(Paragraph("2. Scope", ss["Heading1"]))
    story.append(Paragraph(_sanitize_paragraph(report.scope), ss["BodyText"]))
    story.append(Spacer(1, 0.15 * inch))

    story.append(Paragraph("3. Executive Summary", ss["Heading1"]))
    story.append(Paragraph(_sanitize_paragraph(report.executive_summary), ss["BodyText"]))
    risk_hex = _severity_color(report.overall_risk_rating)
    story.append(Paragraph(
        f'<b>Overall Risk Rating: <font color="{risk_hex}">{_sanitize_paragraph(report.overall_risk_rating, preserve_newlines=False)}</font></b>',
        ss["BodyText"],
    ))
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("4. Findings Overview", ss["Heading1"]))

    tmpdir = tempfile.mkdtemp()
    chart_paths_to_cleanup = []
    try:
        severity_path = os.path.join(tmpdir, "severity.png")
        framework_path = os.path.join(tmpdir, "framework.png")
        sev_result = render_severity_chart(report, severity_path)
        fw_result = render_framework_chart(report, framework_path)
        if sev_result:
            img = Image(sev_result, width=6 * inch, height=3.5 * inch)
            story.append(img)
            story.append(Spacer(1, 0.2 * inch))
            chart_paths_to_cleanup.append(sev_result)
        if fw_result:
            img = Image(fw_result, width=6 * inch, height=3.5 * inch)
            story.append(img)
            story.append(Spacer(1, 0.2 * inch))
            chart_paths_to_cleanup.append(fw_result)

        sorted_findings = sorted(
            report.findings,
            key=lambda f: SEVERITY_ORDER.index(f.severity) if f.severity in SEVERITY_ORDER else 99,
        )

        table_data = [["#", "Title", "Severity", "Framework / Control", "Source"]]
        if not sorted_findings:
            table_data.append(["", "No findings", "", "", ""])
        else:
            for i, finding in enumerate(sorted_findings, start=1):
                clean_title = _unescape_llm_text(finding.title).replace("\n", " ")
                fw_text = (
                    f"{_unescape_llm_text(finding.framework)} {_EM_DASH} {_unescape_llm_text(finding.control_id)}"
                    if finding.framework and finding.control_id
                    else _EM_DASH
                )
                table_data.append([
                    str(i),
                    clean_title[:50] if len(clean_title) > 50 else clean_title,
                    finding.severity,
                    fw_text,
                    _unescape_llm_text(finding.source_file) or _EM_DASH,
                ])

        findings_table = Table(table_data, colWidths=[0.4 * inch, 2.5 * inch, 1 * inch, 2 * inch, 1.5 * inch])
        findings_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 10),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ("TOPPADDING", (0, 0), (-1, 0), 8),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))

        for row_idx, finding in enumerate(sorted_findings, start=1):
            sev_color = _severity_color(finding.severity)
            findings_table.setStyle(TableStyle([
                ("TEXTCOLOR", (2, row_idx), (2, row_idx), colors.HexColor(sev_color)),
                ("FONTNAME", (2, row_idx), (2, row_idx), "Helvetica-Bold"),
            ]))

        story.append(findings_table)
        story.append(Spacer(1, 0.3 * inch))

        story.append(Paragraph("5. Findings", ss["Heading1"]))
        if not sorted_findings:
            story.append(Paragraph("No findings were identified in the reviewed material.", ss["BodyText"]))

        for i, finding in enumerate(sorted_findings, start=1):
            story.append(Paragraph(f"5.{i} {_sanitize_paragraph(finding.title, preserve_newlines=False)}", ss["Heading2"]))
            color = _severity_color(finding.severity)
            story.append(Paragraph(
                f'<b>Severity: <font color="{color}">{_sanitize_paragraph(finding.severity, preserve_newlines=False)}</font></b>',
                ss["BodyText"],
            ))
            if finding.source_file:
                story.append(Paragraph(
                    f"<b>Source:</b> {_sanitize_paragraph(finding.source_file, preserve_newlines=False)}",
                    ss["BodyText"],
                ))
            if finding.framework and finding.control_id:
                story.append(Paragraph(
                    f"<b>Framework Mapping:</b> {_sanitize_paragraph(finding.framework, preserve_newlines=False)} {_EM_DASH} {_sanitize_paragraph(finding.control_id, preserve_newlines=False)}",
                    ss["BodyText"],
                ))
            story.append(Paragraph("<b>Description</b>", ss["Label"]))
            story.append(Paragraph(_sanitize_paragraph(finding.description), ss["BodyText"]))
            story.append(Paragraph("<b>Evidence</b>", ss["Label"]))
            story.append(Paragraph(_sanitize_paragraph(finding.evidence), ss["Evidence"]))
            story.append(Paragraph("<b>Remediation</b>", ss["Label"]))
            story.append(Paragraph(_sanitize_paragraph(finding.remediation), ss["BodyText"]))
            story.append(Spacer(1, 0.2 * inch))

        story.append(Paragraph("6. Recommendations Summary", ss["Heading1"]))
        items = [ListItem(Paragraph(_sanitize_paragraph(rec), ss["BodyText"])) for rec in report.recommendations_summary]
        if items:
            story.append(ListFlowable(items, bulletType="bullet"))

        if report.diagram and is_valid_mermaid(report.diagram):
            story.append(PageBreak())
            story.append(Paragraph("7. Architecture Diagram (Mermaid source)", ss["Heading1"]))
            diagram_text = "<br/>".join(xml_escape(line) for line in report.diagram.splitlines())
            story.append(Paragraph(f'<pre fontName="Courier" fontSize="9">{diagram_text}</pre>', ss["Mono"]))

        doc.build(story)
    finally:
        for path in chart_paths_to_cleanup:
            try:
                os.remove(path)
            except OSError:
                pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

    return output_path
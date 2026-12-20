"""
Multi-Template ATS-Friendly PDF Resume Builder.

Generates clean, single-column, ATS-parseable PDF resumes (in memory as bytes)
along with TXT and Markdown exports, plus a quick summary drafting helper.

Templates:
  - Modern Emerald  (forest green header bar & clean accents)
  - Executive Navy  (classic slate-navy typography with crisp dividers)
  - Minimal Slate   (ultra-clean monochrome minimalist layout)
"""

from __future__ import annotations

import io
from typing import Dict, List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

TEMPLATES: Dict[str, Dict] = {
    "Modern Emerald": {
        "banner_bg": "#064E3B",
        "accent": "#047857",
        "rule": "#A7F3D0",
        "banner_text": "#FFFFFF",
        "banner_sub": "#D1FAE5",
        "use_banner": True,
    },
    "Executive Navy": {
        "banner_bg": "#0F172A",
        "accent": "#1E3A8A",
        "rule": "#CBD5E1",
        "banner_text": "#FFFFFF",
        "banner_sub": "#CBD5E1",
        "use_banner": True,
    },
    "Minimal Slate": {
        "banner_bg": "#FFFFFF",
        "accent": "#0F172A",
        "rule": "#94A3B8",
        "banner_text": "#0F172A",
        "banner_sub": "#475569",
        "use_banner": False,
    },
}


def auto_draft_summary(
    target_role: str,
    years_exp: str,
    top_skills: str,
    highlight: str = "",
) -> str:
    """Create a polished, ATS-friendly professional summary from form inputs."""
    skills_list = [s.strip() for s in top_skills.split(",") if s.strip()][:5]
    skills_str = ", ".join(skills_list) if skills_list else "Python, SQL, and modern software tools"
    role = target_role.strip() or "Software / AI Engineer"
    yrs = years_exp.strip() or "1+"
    extra = f" {highlight.strip().rstrip('.')}." if highlight.strip() else " Focused on shipping clean, measurable solutions that solve real user problems."
    return (
        f"Results-driven {role} with {yrs} years of hands-on experience applying {skills_str} "
        f"to design, build, and optimize reliable production solutions.{extra}"
    )


def _split_lines(raw: str) -> List[str]:
    return [ln.strip() for ln in (raw or "").splitlines() if ln.strip()]


def build_resume_markdown(data: Dict) -> str:
    """Export resume dict as clean Markdown."""
    parts = [f"# {data.get('name', '').strip() or 'Your Name'}"]
    if data.get("headline", "").strip():
        parts.append(f"**{data['headline'].strip()}**")

    contact_bits = [
        data.get("email", "").strip(),
        data.get("phone", "").strip(),
        data.get("location", "").strip(),
        data.get("linkedin", "").strip(),
        data.get("github", "").strip(),
    ]
    contact_line = " | ".join(b for b in contact_bits if b)
    if contact_line:
        parts.append(contact_line)

    def add_section(title: str, lines: List[str]) -> None:
        if lines:
            parts.append(f"\n## {title}")
            parts.extend(lines)

    if data.get("summary", "").strip():
        add_section("Professional Summary", [data["summary"].strip()])

    skills = [s.strip() for s in data.get("skills", "").split(",") if s.strip()]
    if skills:
        add_section("Technical Skills", [", ".join(skills)])

    exp_lines = _split_lines(data.get("experience", ""))
    add_section("Experience", exp_lines)

    proj_lines = _split_lines(data.get("projects", ""))
    add_section("Projects", proj_lines)

    edu_lines = _split_lines(data.get("education", ""))
    add_section("Education", edu_lines)

    cert_lines = _split_lines(data.get("certifications", ""))
    add_section("Certifications & Achievements", cert_lines)

    return "\n".join(parts).strip() + "\n"


def build_resume_plain_text(data: Dict) -> str:
    """Export resume dict as ATS-clean plain text."""
    lines = [
        (data.get("name", "").strip() or "YOUR NAME").upper(),
        data.get("headline", "").strip(),
    ]
    contact_bits = [
        data.get("email", "").strip(),
        data.get("phone", "").strip(),
        data.get("location", "").strip(),
        data.get("linkedin", "").strip(),
        data.get("github", "").strip(),
    ]
    contact_line = " | ".join(b for b in contact_bits if b)
    if contact_line:
        lines.append(contact_line)

    def section(title: str, body_lines: List[str]) -> None:
        if body_lines:
            lines.append("")
            lines.append(title.upper())
            lines.append("-" * len(title))
            lines.extend(body_lines)

    if data.get("summary", "").strip():
        section("Professional Summary", [data["summary"].strip()])
    if data.get("skills", "").strip():
        section("Technical Skills", [data["skills"].strip()])
    section("Experience", _split_lines(data.get("experience", "")))
    section("Projects", _split_lines(data.get("projects", "")))
    section("Education", _split_lines(data.get("education", "")))
    section("Certifications", _split_lines(data.get("certifications", "")))

    return "\n".join(ln for ln in lines if ln is not None).strip() + "\n"


def build_resume_pdf_bytes(data: Dict, template_name: str = "Modern Emerald") -> bytes:
    """Build a crisp, ATS-friendly PDF resume and return raw bytes."""
    cfg = TEMPLATES.get(template_name, TEMPLATES["Modern Emerald"])
    accent = colors.HexColor(cfg["accent"])
    rule_col = colors.HexColor(cfg["rule"])
    body_col = colors.HexColor("#1E293B")
    muted_col = colors.HexColor("#475569")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.58 * inch,
        rightMargin=0.58 * inch,
        topMargin=0.48 * inch,
        bottomMargin=0.50 * inch,
        title=f"{data.get('name', 'Resume')} - Resume",
        author=data.get("name", "Candidate"),
    )
    cw = A4[0] - 1.16 * inch

    sec_st = ParagraphStyle(
        "sec", fontName="Helvetica-Bold", fontSize=10.2, textColor=accent, spaceBefore=10, spaceAfter=3, leading=13
    )
    body_st = ParagraphStyle(
        "body", fontName="Helvetica", fontSize=9.2, textColor=body_col, spaceAfter=3.2, leading=13.2
    )
    bullet_st = ParagraphStyle(
        "bullet", fontName="Helvetica", fontSize=9.1, textColor=body_col, leftIndent=12, spaceAfter=2.4, leading=12.8
    )

    name_txt = escape((data.get("name") or "YOUR NAME").strip().upper())
    head_txt = escape((data.get("headline") or "").strip())
    contact_bits = [
        data.get("email", "").strip(),
        data.get("phone", "").strip(),
        data.get("location", "").strip(),
        data.get("linkedin", "").strip(),
        data.get("github", "").strip(),
    ]
    contact_txt = escape("  |  ".join(b for b in contact_bits if b))

    story = []
    if cfg["use_banner"]:
        rows = [
            [Paragraph(name_txt, ParagraphStyle("bn", fontName="Helvetica-Bold", fontSize=18.5, textColor=colors.HexColor(cfg["banner_text"]), leading=22))],
        ]
        if head_txt:
            rows.append([Paragraph(head_txt, ParagraphStyle("bh", fontName="Helvetica-Bold", fontSize=10.2, textColor=colors.HexColor(cfg["banner_sub"]), leading=13))])
        if contact_txt:
            rows.append([Paragraph(contact_txt, ParagraphStyle("bc", fontName="Helvetica", fontSize=8.4, textColor=colors.HexColor(cfg["banner_sub"]), leading=11.5))])
        hdr_tbl = Table(rows, colWidths=[cw])
        hdr_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(cfg["banner_bg"])),
                    ("LEFTPADDING", (0, 0), (-1, -1), 16),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                    ("TOPPADDING", (0, 0), (0, 0), 14),
                    ("BOTTOMPADDING", (0, -1), (-1, -1), 13),
                    ("TOPPADDING", (0, 1), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (0, -2), 2),
                ]
            )
        )
        story.append(hdr_tbl)
        story.append(Spacer(1, 0.10 * inch))
    else:
        story.append(Paragraph(name_txt, ParagraphStyle("mn", fontName="Helvetica-Bold", fontSize=19, textColor=accent, spaceAfter=2, leading=22)))
        if head_txt:
            story.append(Paragraph(head_txt, ParagraphStyle("mh", fontName="Helvetica-Bold", fontSize=10.2, textColor=muted_col, spaceAfter=3, leading=13)))
        if contact_txt:
            story.append(Paragraph(contact_txt, ParagraphStyle("mc", fontName="Helvetica", fontSize=8.5, textColor=muted_col, spaceAfter=6, leading=11.5)))
        story.append(HRFlowable(width="100%", thickness=1.4, color=accent, spaceAfter=4))

    def add_block(title: str, raw_text: str, is_summary: bool = False) -> None:
        lines = _split_lines(raw_text)
        if not lines:
            return
        story.append(Paragraph(title.upper(), sec_st))
        story.append(HRFlowable(width="100%", thickness=0.6, color=rule_col, spaceAfter=4))
        for ln in lines:
            safe = escape(ln)
            if not is_summary and (ln.startswith("•") or ln.startswith("- ") or ln.startswith("* ")):
                clean_ln = escape(ln.lstrip("•-* ").strip())
                story.append(Paragraph(f"•  {clean_ln}", bullet_st))
            else:
                story.append(Paragraph(safe, body_st))

    add_block("Professional Summary", data.get("summary", ""), is_summary=True)
    if data.get("skills", "").strip():
        skills_clean = ", ".join(s.strip() for s in data["skills"].split(",") if s.strip())
        add_block("Technical Skills", skills_clean, is_summary=True)
    add_block("Experience", data.get("experience", ""))
    add_block("Projects", data.get("projects", ""))
    add_block("Education", data.get("education", ""))
    add_block("Certifications & Achievements", data.get("certifications", ""))

    doc.build(story)
    return buf.getvalue()


def plain_text_to_pdf_bytes(title: str, raw_text: str, template_name: str = "Modern Emerald") -> bytes:
    """Convert any uploaded/pasted resume text into a clean downloadable PDF."""
    cfg = TEMPLATES.get(template_name, TEMPLATES["Modern Emerald"])
    accent = colors.HexColor(cfg["accent"])
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.62 * inch,
        rightMargin=0.62 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.58 * inch,
        title=title,
    )
    head_st = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=14, textColor=accent, spaceAfter=6, leading=17)
    body_st = ParagraphStyle("b", fontName="Helvetica", fontSize=9.2, textColor=colors.HexColor("#1E293B"), spaceAfter=3.2, leading=13.2)

    story = [
        Paragraph(escape(title), head_st),
        HRFlowable(width="100%", thickness=1.0, color=accent, spaceAfter=8),
    ]
    for ln in raw_text.splitlines():
        s = ln.strip()
        if not s:
            story.append(Spacer(1, 0.06 * inch))
        else:
            story.append(Paragraph(escape(s), body_st))
    doc.build(story)
    return buf.getvalue()

import os
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

def xml_escape(text):
    """
    Escapes characters that would break ReportLab's XML parser.
    """
    if not isinstance(text, str):
        return str(text)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

class NumberedCanvas(canvas.Canvas):
    """
    Custom canvas to calculate total page count and add headers/footers dynamically.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        
        # Header (Only on page 2 and later)
        if self._pageNumber > 1:
            self.drawString(54, 750, "Global Tech Inc. | AI Candidate Evaluation Report")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(54, 742, letter[0] - 54, 742)
            
        # Footer
        footer_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(letter[0] - 54, 36, footer_text)
        self.drawString(54, 36, "CONFIDENTIAL - For Internal HR Use Only")
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(54, 48, letter[0] - 54, 48)
        
        self.restoreState()

def generate_hiring_report(pdf_path: str, job_title: str, rankings: list, 
                           candidates_data: dict, recruiter_notes: str = None) -> str:
    """
    Generates a professional PDF report containing the ranking and detailed evaluations.
    """
    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
    
    # Page dimensions and margins
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    # Custom Palette
    primary_color = colors.HexColor("#1E3A8A")  # Deep Blue
    secondary_color = colors.HexColor("#0D9488")  # Teal
    dark_neutral = colors.HexColor("#1F2937")  # Dark Slate
    light_bg = colors.HexColor("#F8FAFC")  # Light Grayish Blue
    border_color = colors.HexColor("#E2E8F0")
    
    # Custom Typography Styles
    title_style = ParagraphStyle(
        'CoverTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=primary_color,
        spaceAfter=10
    )
    
    subtitle_style = ParagraphStyle(
        'CoverSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#4B5563"),
        spaceAfter=30
    )
    
    h1_style = ParagraphStyle(
        'Header1',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=20,
        textColor=primary_color,
        spaceBefore=15,
        spaceAfter=10,
        keepWithNext=True
    )
    
    h2_style = ParagraphStyle(
        'Header2',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=secondary_color,
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'Body',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=14,
        textColor=dark_neutral,
        spaceAfter=8
    )
    
    bullet_style = ParagraphStyle(
        'BulletText',
        parent=body_style,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=4
    )
    
    bold_body_style = ParagraphStyle(
        'BoldBody',
        parent=body_style,
        fontName='Helvetica-Bold'
    )
    
    story = []
    
    # ------------------ COVER PAGE / MAIN HEADER ------------------
    story.append(Spacer(1, 20))
    story.append(Paragraph(xml_escape("AI-POWERED CANDIDATE SCREENING REPORT"), title_style))
    story.append(Paragraph(xml_escape(f"Target Position: {job_title}"), subtitle_style))
    
    # Metadata Box
    meta_data = [
        [Paragraph("<b>Date Generated:</b>", body_style), Paragraph(datetime.now().strftime("%B %d, 2026"), body_style)],
        [Paragraph("<b>System Version:</b>", body_style), Paragraph("Multi-Agent LangGraph Recruiter v1.0", body_style)],
        [Paragraph("<b>Total Candidates Analyzed:</b>", body_style), Paragraph(str(len(rankings)), body_style)]
    ]
    meta_table = Table(meta_data, colWidths=[2.0*inch, 4.0*inch])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), light_bg),
        ('PADDING', (0,0), (-1,-1), 8),
        ('BOX', (0,0), (-1,-1), 1, border_color),
        ('LINEBELOW', (0,0), (-1,-2), 0.5, border_color),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 25))
    
    # ------------------ EXECUTIVE SUMMARY / RANKING TABLE ------------------
    story.append(Paragraph("Executive Summary & Candidate Ranking", h1_style))
    story.append(Paragraph(
        "Below is the consolidated ranking of the evaluated candidates, calculated based on the standardized hiring criteria weightings: "
        "40% Skill Match, 30% ATS Score, 20% Experience Score, and 10% Relevant Projects.",
        body_style
    ))
    story.append(Spacer(1, 10))
    
    # Ranking Table Header
    rank_headers = [
        Paragraph("<b>Rank</b>", bold_body_style),
        Paragraph("<b>Candidate Name</b>", bold_body_style),
        Paragraph("<b>ATS Score</b>", bold_body_style),
        Paragraph("<b>Experience Score</b>", bold_body_style),
        Paragraph("<b>Composite Score</b>", bold_body_style),
        Paragraph("<b>Recommendation</b>", bold_body_style)
    ]
    
    rank_rows = [rank_headers]
    for candidate in rankings:
        name = candidate["name"]
        score = candidate["score"]
        rank_num = candidate["rank"]
        
        # Pull candidate info for additional table fields
        c_details = candidates_data.get(name, {})
        ats = c_details.get("ats_scores", {}).get("ats_score", "N/A")
        exp = c_details.get("experience_scores", {}).get("experience_score", "N/A")
        rec = c_details.get("hiring_decisions", {}).get("recommendation", "N/A")
        
        rank_rows.append([
            Paragraph(f"#{rank_num}", body_style),
            Paragraph(xml_escape(name), bold_body_style),
            Paragraph(f"{ats}%" if isinstance(ats, (int, float)) else str(ats), body_style),
            Paragraph(f"{exp}%" if isinstance(exp, (int, float)) else str(exp), body_style),
            Paragraph(f"<b>{score}%</b>", body_style),
            Paragraph(xml_escape(rec), bold_body_style)
        ])
        
    rank_table = Table(rank_rows, colWidths=[0.8*inch, 2.0*inch, 1.0*inch, 1.2*inch, 1.2*inch, 1.3*inch])
    rank_table_style = TableStyle([
        ('BACKGROUND', (0,0), (-1,0), primary_color),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('PADDING', (0,0), (-1,-1), 8),
        ('BOX', (0,0), (-1,-1), 1, border_color),
        ('INNERGRID', (0,0), (-1,-1), 0.5, border_color),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ])
    
    # Apply white text style to header columns in reportlab
    for i in range(len(rank_headers)):
        rank_table_style.add('TEXTCOLOR', (i, 0), (i, 0), colors.white)
        
    rank_table.setStyle(rank_table_style)
    story.append(rank_table)
    story.append(Spacer(1, 20))
    
    if recruiter_notes:
        story.append(Paragraph("Recruiter Strategic Notes", h2_style))
        story.append(Paragraph(xml_escape(recruiter_notes), body_style))
        
    story.append(PageBreak())
    
    # ------------------ DETAILED CANDIDATE EVALUATIONS ------------------
    for cand in rankings:
        name = cand["name"]
        details = candidates_data.get(name, {})
        
        # Parsed Data
        parsed = details.get("parsed_candidates", {})
        email = parsed.get("email", "N/A")
        phone = parsed.get("phone", "N/A")
        skills = parsed.get("skills", [])
        experience_yrs = parsed.get("experience", "N/A")
        education = parsed.get("education", "N/A")
        
        # Scores
        skills_match = details.get("skill_scores", {})
        score_val = cand["score"]
        ats_score = details.get("ats_scores", {}).get("ats_score", "N/A")
        exp_score = details.get("experience_scores", {}).get("experience_score", "N/A")
        
        # Hiring decision details
        decision = details.get("hiring_decisions", {})
        recommendation = decision.get("recommendation", "N/A")
        confidence = decision.get("confidence", "N/A")
        strengths = decision.get("strengths", [])
        weaknesses = decision.get("weaknesses", [])
        
        # Questions
        questions = details.get("interview_questions", {}).get("questions", [])
        
        candidate_header = []
        candidate_header.append(Paragraph(xml_escape(f"{name} - Candidate Profile"), h1_style))
        
        # Candidate Info Panel
        info_data = [
            [
                Paragraph(f"<b>Email:</b> {xml_escape(email)}", body_style),
                Paragraph(f"<b>Phone:</b> {xml_escape(phone)}", body_style),
            ],
            [
                Paragraph(f"<b>Experience (Years):</b> {experience_yrs}", body_style),
                Paragraph(f"<b>Education:</b> {xml_escape(education)}", body_style),
            ]
        ]
        info_table = Table(info_data, colWidths=[3.25*inch, 3.25*inch])
        info_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), light_bg),
            ('BOX', (0,0), (-1,-1), 0.5, border_color),
            ('PADDING', (0,0), (-1,-1), 6),
            ('INNERGRID', (0,0), (-1,-1), 0.25, border_color),
        ]))
        candidate_header.append(info_table)
        candidate_header.append(Spacer(1, 12))
        
        # Candidate Scorecard Metrics Table
        metric_headers = [
            Paragraph("<b>Overall Score</b>", bold_body_style),
            Paragraph("<b>ATS Score</b>", bold_body_style),
            Paragraph("<b>Experience Score</b>", bold_body_style),
            Paragraph("<b>Skill Match Score</b>", bold_body_style)
        ]
        metric_values = [
            Paragraph(f"<font color='{secondary_color.hexval()}'><b>{score_val}%</b></font>", bold_body_style),
            Paragraph(f"{ats_score}%" if isinstance(ats_score, (int, float)) else str(ats_score), body_style),
            Paragraph(f"{exp_score}%" if isinstance(exp_score, (int, float)) else str(exp_score), body_style),
            Paragraph(f"{skills_match.get('score', 'N/A')}%", body_style)
        ]
        metric_table = Table([metric_headers, metric_values], colWidths=[1.62*inch]*4)
        metric_table.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('PADDING', (0,0), (-1,-1), 8),
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#EEF2F6")),
            ('BOX', (0,0), (-1,-1), 1, border_color),
            ('INNERGRID', (0,0), (-1,-1), 0.5, border_color),
        ]))
        candidate_header.append(metric_table)
        candidate_header.append(Spacer(1, 12))
        
        story.append(KeepTogether(candidate_header))
        
        # Skills Analysis Block
        skills_body = []
        skills_body.append(Paragraph("Skills Matching Analysis", h2_style))
        
        matched_str = ", ".join(skills_match.get("matched_skills", []))
        missing_str = ", ".join(skills_match.get("missing_skills", []))
        extra_str = ", ".join(skills_match.get("extra_skills", []))
        
        skills_body.append(Paragraph(f"<b>Matched Skills:</b> {xml_escape(matched_str or 'None')}", body_style))
        skills_body.append(Paragraph(f"<b>Missing Skills:</b> <font color='red'>{xml_escape(missing_str or 'None')}</font>", body_style))
        if extra_str:
            skills_body.append(Paragraph(f"<b>Extra Skills Found:</b> {xml_escape(extra_str)}", body_style))
            
        skills_body.append(Spacer(1, 10))
        story.append(KeepTogether(skills_body))
        
        # Hiring Recommendation, Strengths & Weaknesses
        rec_body = []
        rec_body.append(Paragraph(f"Hiring Recommendation: <b>{xml_escape(recommendation)}</b> (Confidence: {confidence})", h2_style))
        
        rec_body.append(Paragraph("<b>Key Strengths:</b>", bold_body_style))
        for s in strengths:
            rec_body.append(Paragraph(f"• {xml_escape(s)}", bullet_style))
            
        rec_body.append(Spacer(1, 4))
        rec_body.append(Paragraph("<b>Areas for Improvement / Weaknesses:</b>", bold_body_style))
        for w in weaknesses:
            rec_body.append(Paragraph(f"• {xml_escape(w)}", bullet_style))
            
        rec_body.append(Spacer(1, 10))
        story.append(KeepTogether(rec_body))
        
        # Interview Questions Block
        if questions:
            q_body = []
            q_body.append(Paragraph("Custom Interview Questions", h2_style))
            for i, q in enumerate(questions):
                cat = q.get("category", "General")
                q_text = q.get("question", "")
                q_body.append(Paragraph(f"<b>Q{i+1} [{cat}]:</b> {xml_escape(q_text)}", bullet_style))
            story.append(KeepTogether(q_body))
            
        story.append(PageBreak())
        
    # Remove the trailing pagebreak if any
    if story and isinstance(story[-1], PageBreak):
        story.pop()
        
    doc.build(story, canvasmaker=NumberedCanvas)
    return pdf_path

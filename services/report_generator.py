# services/report_generator.py
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader

def generate_pdf_report(
    filename: str,
    disease: str,
    severity: str,
    risk: str,
    heatmap_path: str,
    confidence: dict,
    keywords: list,
    summary: str,
    recommendations: str,
    progression: str
):
    """
    Generates a PDF report for a dental case.
    
    Args:
        filename (str): Path to save the PDF.
        disease (str): Predicted disease.
        severity (str): Severity level.
        risk (str): Risk level.
        heatmap_path (str): Path to the heatmap image.
        confidence (dict): Confidence scores for disease, severity, and risk.
        keywords (list): Extracted symptom keywords.
        summary (str): Explainable summary text.
        recommendations (str): Suggested next steps.
        progression (str): Likely disease progression.
    """
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter

    # Header
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "Dental Diagnosis Report")

    # Basic info
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 80, f"Disease: {disease}")
    c.drawString(50, height - 100, f"Severity: {severity}")
    c.drawString(50, height - 120, f"Risk: {risk}")
    c.drawString(50, height - 140, f"Suggested Steps: {recommendations}")
    c.drawString(50, height - 160, f"Likely Progression: {progression}")
    c.drawString(50, height - 180, "Symptom Keywords: " + ", ".join(keywords))
    c.drawString(50, height - 200, "Confidence Scores:")

    # Confidence details
    y = height - 220
    for key, val in confidence.get('disease', {}).items():
        c.drawString(60, y, f"Disease {key}: {val*100:.1f}%")
        y -= 15
    for key, val in confidence.get('severity', {}).items():
        c.drawString(60, y, f"Severity {key}: {val*100:.1f}%")
        y -= 15
    for key, val in confidence.get('risk', {}).items():
        c.drawString(60, y, f"Risk {key}: {val*100:.1f}%")
        y -= 15

    # Explainable summary
    c.drawString(50, y - 10, "Explainable Summary:")
    text_obj = c.beginText(50, y - 30)
    text_obj.setFont("Helvetica", 10)
    for line in summary.split('. '):
        if line.strip():
            text_obj.textLine(line.strip() + '.')
    c.drawText(text_obj)

    # Heatmap image
    if heatmap_path:
        try:
            c.drawImage(ImageReader(heatmap_path), 50, 50, width=500, height=200)
        except Exception as e:
            print(f"Error adding heatmap image: {e}")

    # Save PDF
    c.save()
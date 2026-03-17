"""
make_pdf.py — generates a fake "Insurance FAQ" PDF for testing the RAG bot.
Run: python make_pdf.py
Output: backend/data/knowledge.pdf
"""

import os
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def make_pdf(path: str = "backend/data/knowledge.pdf"):

    os.makedirs(os.path.dirname(path), exist_ok=True)

    c = canvas.Canvas(path, pagesize=letter)

    text = c.beginText(40, 750)

    lines = [
        "Insurance Agency Customer Care Knowledge Base",

        "Q: How do I file a claim?",
        "A: Call our claims line or submit through the portal. Keep photos and receipts.",

        "Q: What is a deductible?",
        "A: The amount you pay out of pocket before insurance starts paying.",

        "Q: How do I add a driver to my auto policy?",
        "A: Provide name, DOB, license number, and effective date.",

        "Q: What documents do you need for a new policy?",
        "A: ID proof, address proof, vehicle/home details, and prior insurance history.",
    ]

    for line in lines:
        text.textLine(line)

    c.drawText(text)

    c.save()

    print(f"PDF saved to: {path}")


if __name__ == "__main__":
    make_pdf()
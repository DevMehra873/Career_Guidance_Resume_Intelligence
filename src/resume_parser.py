from pathlib import Path
import fitz  # PyMuPDF
import re


def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF resume."""

    pdf_path = Path(pdf_path)

    # Validate file
    if not pdf_path.exists():
        raise FileNotFoundError(f"File not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The file must be a PDF.")

    text = ""

    # Extract text page by page
    with fitz.open(pdf_path) as document:
        for page in document:
            text += page.get_text() + "\n"

    if not text.strip():
        raise ValueError(
            "No text found. This PDF may be scanned."
        )

    return text


def parse_resume_sections(text):
    """Split resume text into common sections."""

    headings = {
        "education": [
            "education", "academic background"
        ],
        "skills": [
            "skills", "technical skills", "skill set"
        ],
        "certifications": [
            "certifications", "certificates"
        ],
        "projects": [
            "projects", "personal projects"
        ],
        "experience": [
            "experience", "work experience",
            "professional experience"
        ],
        "interests": [
            "interests", "achievements",
            "activities"
        ]
    }

    sections = {"other": ""}
    current_section = "other"

    for line in text.splitlines():
        cleaned_line = line.strip()
        normalized_line = cleaned_line.lower().strip(" :")

        matched_section = None

        for section, variations in headings.items():
            if normalized_line in variations:
                matched_section = section
                break

        if matched_section:
            current_section = matched_section

            # Create section if it doesn't exist
            if current_section not in sections:
                sections[current_section] = ""
        else:
            sections[current_section] += cleaned_line + "\n"

    return sections


def parse_resume(pdf_path):
    """Extract and organize a resume."""

    raw_text = extract_text_from_pdf(pdf_path)
    sections = parse_resume_sections(raw_text)

    return {
        "raw_text": raw_text,
        "sections": sections
    }

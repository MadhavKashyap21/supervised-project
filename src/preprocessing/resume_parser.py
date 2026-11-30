"""
Resume Parser: Extracts text, sections, education, and years of experience
from uploaded PDF, DOCX, and TXT files.
"""
import io
import re
from typing import Dict, Any, List


def parse_resume_file(uploaded_file) -> str:
    """
    Accepts a file object or file path (PDF, DOCX, or TXT) and extracts all text content.
    """
    if hasattr(uploaded_file, "name"):
        filename = uploaded_file.name.lower()
        file_bytes = uploaded_file.read()
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
    elif isinstance(uploaded_file, str):
        filename = uploaded_file.lower()
        with open(uploaded_file, "rb") as f:
            file_bytes = f.read()
    else:
        return ""

    if filename.endswith(".pdf"):
        return _extract_from_pdf(file_bytes)
    elif filename.endswith(".docx"):
        return _extract_from_docx(file_bytes)
    else:
        # Fallback to plain text
        try:
            return file_bytes.decode("utf-8", errors="ignore")
        except Exception:
            return str(file_bytes)


def _extract_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF bytes using pypdf with fallback."""
    text = ""
    try:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        if text.strip():
            return text
    except ImportError:
        pass
    except Exception:
        pass

    # Secondary fallback using pdfminer or regular text extraction
    try:
        text = file_bytes.decode("utf-8", errors="ignore")
    except Exception:
        text = ""
    return text


def _extract_from_docx(file_bytes: bytes) -> str:
    """Extract text from DOCX bytes using python-docx."""
    try:
        import docx
        doc = docx.Document(io.BytesIO(file_bytes))
        full_text = [para.text for para in doc.paragraphs if para.text]
        return "\n".join(full_text)
    except Exception:
        return file_bytes.decode("utf-8", errors="ignore")


def extract_candidate_sections(text: str) -> Dict[str, Any]:
    """
    Heuristically extracts key sections, estimated years of experience,
    and highest education degree from resume text.
    """
    data = {
        "full_text": text,
        "education_level": "Bachelor's",
        "years_experience": 1.0,
        "detected_sections": []
    }

    lower_text = text.lower()

    # Detect Education Level
    if re.search(r"\b(ph\.?d|doctorate|doctor of philosophy)\b", lower_text):
        data["education_level"] = "PhD"
    elif re.search(r"\b(master|m\.?s|m\.?tech|mba|mca|m\.?sc)\b", lower_text):
        data["education_level"] = "Master's"
    elif re.search(r"\b(bachelor|b\.?s|b\.?tech|b\.?e|bca|b\.?sc)\b", lower_text):
        data["education_level"] = "Bachelor's"
    elif re.search(r"\b(associate|diploma)\b", lower_text):
        data["education_level"] = "Associate"

    # Detect Years of Experience
    exp_matches = re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)", lower_text)
    if exp_matches:
        try:
            years = [float(x) for x in exp_matches if float(x) <= 40]
            if years:
                data["years_experience"] = max(years)
        except Exception:
            pass
    else:
        # Check date ranges (e.g., 2019 - 2024)
        date_ranges = re.findall(r"\b(20\d{2}|19\d{2})\s*[-–to]+\s*(20\d{2}|present|current)\b", lower_text)
        if date_ranges:
            total_years = 0
            for start, end in date_ranges:
                try:
                    s_yr = int(start)
                    e_yr = 2026 if end in ["present", "current"] else int(end)
                    if 0 <= (e_yr - s_yr) <= 20:
                        total_years += (e_yr - s_yr)
                except Exception:
                    continue
            if total_years > 0:
                data["years_experience"] = float(min(total_years, 30))

    # Detect Section Headers
    headers = ["skills", "experience", "education", "projects", "certifications", "summary"]
    for h in headers:
        if re.search(rf"\b{h}\b", lower_text):
            data["detected_sections"].append(h.capitalize())

    return data

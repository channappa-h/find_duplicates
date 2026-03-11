#!/usr/bin/env python3
"""
Medical Document Classifier & Duplicate Finder
Classifies medical reports by type, then detects duplicates within each type.
Runs 100% locally — no AI models used.

Report Types Detected:
  PET-CT, Discharge Summary, Immunochemistry, Histopathology,
  Haemogram / Urine, Ultrasound, RFT, LFT, CBC, and more.

Usage:
    python find_duplicates.py --dir /path/to/patient/folder
    python find_duplicates.py --dir /path/to/folder --move
    python find_duplicates.py --dir /path/to/folder --report report.csv
    python find_duplicates.py --dir /path/to/folder --debug
"""

import os
import sys
import hashlib
import shutil
import argparse
import csv
import re
from pathlib import Path
from collections import defaultdict
from datetime import datetime

# ── dependency check ──────────────────────────────────────────────────────────
MISSING = []
try:
    from pypdf import PdfReader
except ImportError:
    MISSING.append("pypdf")

try:
    from docx import Document
except ImportError:
    MISSING.append("python-docx")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

OCR_AVAILABLE = False
OCR_ERR = ""

try:
    import pytesseract
    from pdf2image import convert_from_path
    from PIL import ImageFilter, ImageEnhance, ImageOps
    
    # Try calling tesseract to ensure the executable is actually in PATH
    try:
        pytesseract.get_tesseract_version()
        OCR_AVAILABLE = True
    except pytesseract.TesseractNotFoundError:
        OCR_ERR = "Tesseract executable not found in PATH."
    except Exception as e:
        OCR_ERR = f"Tesseract error: {e}"
        
except ImportError as e:
    OCR_ERR = f"Missing Python package: {e}"

if MISSING:
    print(f"[!] Missing required packages. Install with:\n    pip install {' '.join(MISSING)}")
    sys.exit(1)

if not SKLEARN_AVAILABLE:
    print("[!] scikit-learn unavailable (falling back to basic similarity).")
    print("    To enable: pip install scikit-learn\n")

if not OCR_AVAILABLE:
    print("[!] OCR unavailable (scanned PDF text extraction disabled).")
    print(f"    Reason: {OCR_ERR}")
    print("    To enable: pip install pytesseract pdf2image Pillow")
    print("    AND install system binaries: tesseract-ocr and poppler-utils")
    print("    (Ensure they are added to your system PATH!)\n")


# ── text extraction ──────────────────────────────────────────────────────────

def file_hash(path: Path) -> str:
    """SHA-256 of raw file bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalise_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalise_text(text).encode("utf-8", errors="replace")).hexdigest()


# ── Common English + medical words for text quality scoring ──
_QUALITY_WORDS = {
    # common English
    'the', 'and', 'for', 'was', 'are', 'with', 'this', 'that', 'from',
    'patient', 'name', 'date', 'report', 'hospital', 'doctor', 'test',
    # medical
    'diagnosis', 'treatment', 'admission', 'discharge', 'blood', 'urine',
    'serum', 'liver', 'kidney', 'count', 'hemoglobin', 'haemoglobin',
    'platelet', 'bilirubin', 'creatinine', 'ultrasound', 'biopsy',
    'specimen', 'examination', 'result', 'normal', 'findings', 'history',
    'complaint', 'medicine', 'medication', 'follow', 'advised', 'clinical',
    'cell', 'cells', 'total', 'value', 'range', 'mg', 'ml', 'positive',
    'negative', 'impression', 'study', 'scan', 'cycle', 'dose',
    'chemotherapy', 'surgery', 'procedure', 'referred', 'consultant',
}


def _is_meaningful_text(text: str, min_word_ratio: float = 0.08) -> bool:
    """
    Check if extracted text is meaningful or just garbage/metadata.
    Many scanned PDFs have an invisible text layer with font-encoding
    artifacts that produces >50 chars but zero real words.
    Returns True only if the text contains enough recognisable words.
    """
    if not text or len(text.strip()) < 30:
        return False
    words = re.findall(r'[a-zA-Z]{3,}', text.lower())
    if len(words) < 5:
        return False
    # Check what fraction of words are recognisable English/medical words
    known = sum(1 for w in words if w in _QUALITY_WORDS)
    ratio = known / len(words) if words else 0
    return ratio >= min_word_ratio


def extract_text_pdf(path: Path) -> str:
    """Extract text from a digital (non-scanned) PDF."""
    try:
        reader = PdfReader(str(path))
        pages = [p.extract_text() or "" for p in reader.pages]
        return "\n".join(pages)
    except Exception:
        return ""


def extract_text_docx(path: Path) -> str:
    """Extract text from DOCX — paragraphs AND tables."""
    try:
        doc = Document(str(path))
        parts = []

        for element in doc.element.body:
            tag = element.tag.split('}')[-1] if '}' in element.tag else element.tag

            if tag == 'p':
                # Paragraph
                for para in doc.paragraphs:
                    if para._element is element:
                        if para.text.strip():
                            parts.append(para.text)
                        break

            elif tag == 'tbl':
                # Table — extract all cell text row by row
                for table in doc.tables:
                    if table._element is element:
                        for row in table.rows:
                            row_cells = []
                            for cell in row.cells:
                                cell_text = cell.text.strip()
                                if cell_text:
                                    row_cells.append(cell_text)
                            if row_cells:
                                parts.append(" | ".join(row_cells))
                        break

        return "\n".join(parts) if parts else " ".join(p.text for p in doc.paragraphs)
    except Exception:
        # Fallback: just paragraphs
        try:
            doc = Document(str(path))
            return " ".join(p.text for p in doc.paragraphs)
        except Exception:
            return ""


# ── OCR multi-strategy preprocessing ────────────────────────────────────────

def _ocr_preprocess_clean(img):
    """Strategy A: For clean scans — light enhancement."""
    img = img.convert('L')
    img = ImageOps.autocontrast(img, cutoff=1)
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(2.0)
    return img


def _ocr_preprocess_binarize(img):
    """Strategy B: Aggressive binarization — for low contrast / colored paper."""
    img = img.convert('L')
    # Boost contrast heavily
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(2.5)
    # Binarize: convert to pure black & white
    threshold = 140
    img = img.point(lambda x: 255 if x > threshold else 0, '1')
    img = img.convert('L')
    return img


def _ocr_preprocess_adaptive(img):
    """Strategy C: Adaptive processing — for variable backgrounds, stamps, watermarks."""
    img = img.convert('L')
    # Denoise first
    img = img.filter(ImageFilter.MedianFilter(size=3))
    # Autocontrast
    img = ImageOps.autocontrast(img, cutoff=2)
    # Sharpen
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(1.5)
    # Increase brightness slightly (for dark scans)
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(1.2)
    # Final contrast boost
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)
    return img


def _ocr_score_text(text: str) -> float:
    """Score OCR output quality: higher = more real words detected."""
    if not text:
        return 0.0
    words = re.findall(r'[a-zA-Z]{3,}', text.lower())
    if not words:
        return 0.0
    known = sum(1 for w in words if w in _QUALITY_WORDS)
    # Score: known word ratio * log of total words (reward longer text too)
    import math
    return (known / len(words)) * math.log(1 + len(words))


def extract_text_pdf_ocr(path: Path) -> str:
    """
    OCR a scanned PDF using tesseract with multi-strategy preprocessing.
    Tries multiple image processing pipelines and picks the best result,
    but fails fast to save time if a good result is found early.
    """
    try:
        # Reduced DPI from 300 to 200 for massive speedup. 200 is usually plenty for OCR.
        images = convert_from_path(str(path), dpi=200)
    except Exception as e:
        print(f"\n[!] Poppler/pdf2image error on {path.name}: {e}")
        print("    (You may need to install 'poppler' for Windows and add its bin folder to PATH)")
        return ""

    try:
        available_langs = pytesseract.get_languages()
        lang = '+'.join(l for l in ['eng', 'guj', 'hin'] if l in available_langs) or 'eng'

        # Ordered from fastest/most common to slowest/fallback
        configs = [
            '--oem 3 --psm 6',   # LSTM engine, block of uniform text
            '--oem 3 --psm 3',   # LSTM engine, fully automatic (slower but handles messy layout)
        ]
        preprocess_fns = [
            _ocr_preprocess_clean,      # Fast, basic enhancement
            _ocr_preprocess_adaptive,   # Slower, handles noise
            _ocr_preprocess_binarize,   # Extreme contrast
        ]

        best_text = ""

        # We need a lower threshold to accept "good enough" to save time
        ACCEPTABLE_SCORE = 0.5 

        for img in images:
            page_best_text = ""
            page_best_score = 0.0
            found_acceptable = False

            for preprocess_fn in preprocess_fns:
                if found_acceptable: break
                
                processed = preprocess_fn(img)
                for config in configs:
                    try:
                        t = pytesseract.image_to_string(processed, lang=lang, config=config)
                    except Exception as e:
                        continue
                        
                    if t and t.strip():
                        score = _ocr_score_text(t)
                        if score > page_best_score:
                            page_best_score = score
                            page_best_text = t
                        
                        # Bail out EARLY if text is reasonably good (>0.5 score means ~50% known medical/english words)
                        if score > ACCEPTABLE_SCORE:
                            found_acceptable = True
                            break
                            
            if page_best_text:
                best_text += page_best_text + "\n"

        return best_text.strip()
    except Exception as e:
        print(f"\n[!] OCR Engine Error on {path.name}: {e}")
        return ""


# ── date normalization ───────────────────────────────────────────────────────

_DATE_RE = re.compile(
    r'\b(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{2,4})\b'
    r'|\b(\d{4})[/\-\.](\d{1,2})[/\-\.](\d{1,2})\b'
    r'|\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,]+(\d{2,4})\b'
    r'|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{1,2})[\s,]+(\d{2,4})\b',
    re.IGNORECASE
)

_MONTH_MAP = {
    'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
    'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12,
}

# Simple date regex for raw string extraction (used in field extraction)
_DATE_RAW_RE = re.compile(
    r'\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b'
    r'|\b\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2}\b'
    r'|\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,]+\d{2,4}\b'
    r'|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}[\s,]+\d{2,4}\b',
    re.IGNORECASE
)

_ICD_RE = re.compile(r'\b[A-Z]\d{2}(?:\.\d{1,4})?\b')
_CYCLE_RE = re.compile(r'(?:cycle|chemo\s*cycle)\s*#?\s*(\d+)', re.IGNORECASE)


def _fix_year(y: int) -> int:
    if y < 100:
        return 2000 + y if y < 50 else 1900 + y
    return y


def parse_date(date_str: str):
    """Try to parse a date string into a (year, month, day) tuple. Returns None on failure."""
    date_str = date_str.strip()

    # Try dd/mm/yyyy or dd-mm-yyyy or dd.mm.yyyy
    m = re.match(r'^(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{2,4})$', date_str)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), _fix_year(int(m.group(3)))
        if 1 <= d <= 31 and 1 <= mo <= 12:
            return (y, mo, d)
        if 1 <= mo <= 31 and 1 <= d <= 12:
            return (y, d, mo)

    # Try yyyy-mm-dd or yyyy/mm/dd
    m = re.match(r'^(\d{4})[/\-\.](\d{1,2})[/\-\.](\d{1,2})$', date_str)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return (y, mo, d)

    # Try "dd Mon yyyy" or "dd Month yyyy"
    m = re.match(r'^(\d{1,2})\s+([A-Za-z]+)[\s,]+(\d{2,4})$', date_str)
    if m:
        d, mon_str, y = int(m.group(1)), m.group(2).lower()[:3], _fix_year(int(m.group(3)))
        mo = _MONTH_MAP.get(mon_str)
        if mo and 1 <= d <= 31:
            return (y, mo, d)

    # Try "Mon dd, yyyy" or "Month dd yyyy"
    m = re.match(r'^([A-Za-z]+)\s+(\d{1,2})[\s,]+(\d{2,4})$', date_str)
    if m:
        mon_str, d, y = m.group(1).lower()[:3], int(m.group(2)), _fix_year(int(m.group(3)))
        mo = _MONTH_MAP.get(mon_str)
        if mo and 1 <= d <= 31:
            return (y, mo, d)

    return None


def normalize_date_str(date_str: str) -> str:
    """Normalize a date string to YYYY-MM-DD for consistent comparison."""
    parsed = parse_date(date_str)
    if parsed:
        y, m, d = parsed
        return f"{y:04d}-{m:02d}-{d:02d}"
    return date_str.strip()


def extract_all_dates(text: str) -> list:
    """Extract all date strings from text."""
    return _DATE_RAW_RE.findall(text)


def extract_normalized_dates(text: str) -> list:
    """Extract dates from text and normalize them to YYYY-MM-DD."""
    raw_dates = extract_all_dates(text)
    normalized = set()
    for d in raw_dates:
        nd = normalize_date_str(d)
        if nd:
            normalized.add(nd)
    return sorted(normalized)


# ── report type classification ───────────────────────────────────────────────
# Each type has:
#   - anchor_keywords: highly specific terms (weighted 3x) — if ANY matches, strong signal
#   - supporting_keywords: general terms (weighted 1x) — need several to matter
#   - filename_keywords: match in filename (weighted 2x per match)
#   - anti_keywords: terms that REDUCE the score (prevent false classification)
#   - min_score: minimum score needed to classify as this type

REPORT_TYPES = {
    "PET-CT": {
        "anchor": ["pet-ct", "pet ct", "whole body pet", "pet/ct", "fdg pet",
                    "fdg-pet", "pet scan", "positron emission"],
        "support": ["suv max", "suv value", "metabolically active", "fluorodeoxyglucose",
                     "standardized uptake", "hypermetabolic", "fdg avid", "fdg uptake",
                     "radiotracer", "18f-fdg"],
        "filename": ["pet-ct", "pet ct", "petct", "pet_ct", "petscan"],
        "anti": [],
        "min_score": 3,
    },
    "Immunochemistry": {
        "anchor": ["immunochemistry", "immunohistochemistry", "ihc report",
                    "immunohistochemical", "ihc panel", "ihc stain"],
        "support": ["ki-67", "ki67", "cd20", "cd3", "cd10", "bcl-2", "bcl2", "bcl-6",
                     "mum1", "her2", "cd45", "cd30", "cd15", "alk", "pd-l1",
                     "antigen retrieval", "dab chromogen", "positive staining"],
        "filename": ["immunochemistry", "ihc", "immunohistochemistry"],
        "anti": [],
        "min_score": 3,
    },
    "Histopathology": {
        "anchor": ["histopathology", "histopathological", "histopath report",
                    "surgical pathology"],
        "support": ["biopsy", "microscopic examination", "gross examination", "specimen",
                     "paraffin", "h & e", "h&e stain", "tissue section", "excision",
                     "margins", "mitotic", "necrosis", "morphology"],
        "filename": ["histopathology", "histopath", "biopsy", "pathology"],
        "anti": [],
        "min_score": 3,
    },
    "Discharge Summary": {
        "anchor": ["discharge summary", "discharge card", "date of admission",
                    "date of discharge", "discharge diagnosis", "advised on discharge",
                    "discharge medication", "indoor case paper",
                    # OCR variants
                    "dis charge summary", "dis charge card"],
        "support": ["chief complaint", "treatment given", "preauthorization",
                     "pre-authorization", "admission date", "hospital stay",
                     "condition at discharge", "final diagnosis",
                     "follow up advice", "course in hospital",
                     "date of admission", "admitted on"],
        "filename": ["discharge"],
        "anti": [],
        "min_score": 3,
    },
    "Haemogram": {
        "anchor": ["haemogram", "hemogram", "urine chemical examination",
                    "urine routine examination", "urine analysis report"],
        "support": ["urine chemical", "urine exam", "urine routine",
                     "urine microscopy", "pus cells", "epithelial cells",
                     "rbc in urine", "albumin trace", "specific gravity"],
        "filename": ["haemogram", "hemogram", "urine"],
        "anti": [],
        "min_score": 3,
    },
    "Ultrasound": {
        "anchor": ["ultrasound", "ultrasonography", "sonography report",
                    "usg report", "ultrasound report"],
        "support": ["abdomen pelvis", "breast axilla", "neck ultrasound",
                     "probe used", "transducer", "echogenicity", "echotexture",
                     "no free fluid", "normal study", "impression:",
                     "bilateral kidneys", "gall bladder", "spleen", "liver parenchyma"],
        "filename": ["ultrasound", "usg", "sonography", "sono"],
        "anti": [],
        "min_score": 3,
    },
    "RFT": {
        "anchor": ["renal function test", "rft report", "kidney function test"],
        "support": ["serum creatinine", "blood urea nitrogen", "bun", "egfr",
                     "uric acid", "creatinine clearance", "blood urea",
                     "serum urea", "gfr"],
        "filename": ["rft", "renal", "kidney_function"],
        "anti": ["discharge summary", "date of admission"],
        "min_score": 3,
    },
    "LFT": {
        "anchor": ["liver function test", "lft report", "hepatic function"],
        "support": ["sgpt", "sgot", "bilirubin", "alkaline phosphatase",
                     "total protein", "albumin", "gamma gt", "ggt",
                     "direct bilirubin", "indirect bilirubin", "ast", "alt",
                     "globulin", "a/g ratio"],
        "filename": ["lft", "liver_function"],
        "anti": ["discharge summary", "date of admission"],
        "min_score": 3,
    },
    "CBC": {
        "anchor": ["complete blood count", "cbc report", "complete hemogram",
                    "complete haemogram"],
        "support": ["wbc count", "rbc count", "hemoglobin", "haemoglobin",
                     "differential count", "platelet count", "hematocrit",
                     "mcv", "mchc", "neutrophils", "lymphocytes", "eosinophils",
                     "monocytes", "basophils", "rdw", "mpv", "packed cell volume"],
        "filename": ["cbc", "blood_count", "complete_blood"],
        "anti": ["discharge summary", "date of admission"],
        "min_score": 3,
    },
}


def _fuzzy_keyword_in_text(keyword: str, text_lower: str) -> bool:
    """
    Check if a keyword appears in text, tolerating OCR noise.
    Handles: inserted spaces ("dis charge" for "discharge"),
    common char swaps (0/O, l/1, rn/m), missing spaces.
    """
    # Exact match first (fast path)
    if keyword in text_lower:
        return True

    # Build a regex that allows optional spaces between characters
    # for multi-word keywords, allow extra flexibility
    words = keyword.split()
    if len(words) >= 2:
        # For multi-word keywords like "discharge summary":
        # also try with extra/missing spaces within each word
        # e.g., "dis charge sum mary" or "dischargesummary"
        pattern_parts = []
        for w in words:
            # Allow optional space after each character within a word
            fuzzy_word = r'\s*'.join(re.escape(c) for c in w)
            pattern_parts.append(fuzzy_word)
        # Join words with flexible whitespace
        pattern = r'\s+'.join(pattern_parts)
        try:
            if re.search(pattern, text_lower):
                return True
        except re.error:
            pass

    return False


def classify_report_type(text: str, filename: str) -> str:
    """
    Classify a medical document using weighted scoring.
    Scores all types and picks the highest — no early return.
    Uses fuzzy keyword matching to handle OCR noise.
    """
    text_lower = text.lower()
    fname_lower = filename.lower()

    best_type = "Other"
    best_score = 0

    for type_name, config in REPORT_TYPES.items():
        score = 0

        # Anchor keywords (weight 3 each) — use fuzzy matching for OCR tolerance
        anchor_hits = sum(1 for kw in config["anchor"]
                          if _fuzzy_keyword_in_text(kw, text_lower))
        score += anchor_hits * 3

        # Supporting keywords (weight 1 each) — use fuzzy matching
        support_hits = sum(1 for kw in config["support"]
                           if _fuzzy_keyword_in_text(kw, text_lower))
        score += support_hits * 1

        # Filename keywords (weight 2 each) — exact match is fine for filenames
        fname_hits = sum(1 for kw in config["filename"] if kw in fname_lower)
        score += fname_hits * 2

        # Anti-keywords (subtract 2 each)
        anti_hits = sum(1 for kw in config["anti"]
                        if _fuzzy_keyword_in_text(kw, text_lower))
        score -= anti_hits * 2

        if score >= config["min_score"] and score > best_score:
            best_score = score
            best_type = type_name

    return best_type


# ── medical field extraction ─────────────────────────────────────────────────

# OCR-tolerant field patterns: use \s* liberally to handle OCR spacing noise,
# allow common OCR punctuation errors (: vs ; vs . etc)
_SEP = r'[\s.:;\-|]*'  # OCR-tolerant separator between label and value

FIELD_PATTERNS = {
    'patient_id': re.compile(
        r'(?:MRN|UHID|Patient\s*ID|Reg(?:istration)?\s*(?:No|Number|#)|'
        r'Hospital\s*(?:No|Number|#)|Ptn\s*No|'
        r'Lab\s*(?:No|Number)|Sample\s*(?:No|Number|ID)|'
        # OCR variants: "Pat ient ID", "Hospi tal No"
        r'Pat\s*ient\s*(?:ID|Id)|Hospi?\s*tal\s*(?:No|Number))'
        + _SEP + r'([A-Z0-9\-/]+)', re.IGNORECASE),
    'ip_number': re.compile(
        r'(?:IP\s*(?:No|Number|#)|I\.P\.\s*(?:No|Number|#)|'
        r'Inpatient\s*(?:No|Number|#)|I/P\s*(?:No|Number|#))'
        + _SEP + r'([A-Z0-9\-/]+)', re.IGNORECASE),
    'patient_name': re.compile(
        r'(?:Patient\s*Name|Name\s*of\s*(?:the\s*)?Patient|Pt\.?\s*Name|'
        r'Pat\s*ient\s*Name|Name)'
        + _SEP + r'([A-Za-z\s\.]+?)(?:\s{2,}|\n|$)', re.IGNORECASE),
    'diagnosis': re.compile(
        r'(?:Diag\s*nosis|Final\s*Diag\s*nosis|Primary\s*Diag\s*nosis|'
        r'Clinical\s*Diag\s*nosis|Discharge\s*Diag\s*nosis|'
        r'Impression|IMPRESSION)'
        + _SEP + r'(.+?)(?:\n\s*\n|\n[A-Z])',
        re.IGNORECASE | re.DOTALL),
    'medications': re.compile(
        r'(?:Medic\s*ations?|Treat\s*ment|Drugs?\s*(?:Given|Prescribed)?|'
        r'Presc\s*ription|Discharge\s*Medic\s*ations?|Medicines?|'
        r'Treatment\s*Given|Drugs\s*Advised)'
        + _SEP + r'(.+?)(?:\n\s*\n|\n[A-Z][a-z]+\s*[:\-])',
        re.IGNORECASE | re.DOTALL),
    'follow_up': re.compile(
        r'(?:Follow[\s\-]?up|Next\s*Visit|Review\s*(?:Date|On)|'
        r'Fol\s*low[\s\-]?up|Advice\s*on\s*Discharge|Advised\s*on\s*Discharge)'
        + _SEP + r'(.+?)(?:\n\s*\n|\n[A-Z])', re.IGNORECASE | re.DOTALL),
    'doctor': re.compile(
        r'(?:Doctor|Consultant|Physician|Attending|Treating\s*(?:Doctor|Physician)|'
        r'Surgeon|Oncologist|Reported\s*by|Verified\s*by|Pathologist|'
        r'Consult\s*ant|Refer\s*ring\s*Doctor)'
        + _SEP + r'(?:Dr\.?\s*)?([A-Za-z\s\.]+?)(?:\s{2,}|\n|$)',
        re.IGNORECASE),
    'admission_date': re.compile(
        r'(?:Date\s*of\s*Admi\s*ssion|Admi\s*ssion\s*Date|DOA|'
        r'Admit\s*ted\s*(?:On|Date)|Date\s*of\s*Admit)'
        + _SEP + r'(.+?)(?:\n|$)', re.IGNORECASE),
    'discharge_date': re.compile(
        r'(?:Date\s*of\s*Dis\s*charge|Dis\s*charge\s*Date|DOD|'
        r'Dis\s*charged\s*(?:On|Date))'
        + _SEP + r'(.+?)(?:\n|$)', re.IGNORECASE),
    'report_date': re.compile(
        r'(?:Report\s*Date|Date\s*of\s*Report|Reporting\s*Date|Date\s*Reported|'
        r'Collection\s*Date|Sample\s*Date|Test\s*Date|'
        r'Date\s*of\s*(?:Study|Exam|Examination|Test)|'
        r'Received\s*Date|Reg(?:istration)?\s*Date)'
        + _SEP + r'(.+?)(?:\n|$)', re.IGNORECASE),
}

# Fields to extract and display per report type
FIELDS_FOR_TYPE = {
    'Discharge Summary': ['ip_number', 'patient_id', 'patient_name', 'diagnosis', 'admission_date',
                          'discharge_date', 'medications', 'follow_up', 'doctor',
                          'dates', 'icd_codes', 'cycle_number'],
    'CBC':              ['patient_id', 'patient_name', 'report_date', 'dates'],
    'LFT':              ['patient_id', 'patient_name', 'report_date', 'dates'],
    'RFT':              ['patient_id', 'patient_name', 'report_date', 'dates'],
    'Haemogram':        ['patient_id', 'patient_name', 'report_date', 'dates'],
    'PET-CT':           ['patient_id', 'patient_name', 'diagnosis', 'report_date', 'dates'],
    'Ultrasound':       ['patient_id', 'patient_name', 'report_date', 'dates'],
    'Immunochemistry':  ['patient_id', 'patient_name', 'diagnosis', 'report_date', 'dates'],
    'Histopathology':   ['patient_id', 'patient_name', 'diagnosis', 'report_date', 'dates'],
    'Other':            ['patient_id', 'patient_name', 'dates'],
}


def extract_medical_fields(text: str) -> dict:
    """Extract key medical fields from text."""
    fields = {}

    for field_name, pattern in FIELD_PATTERNS.items():
        m = pattern.search(text)
        if m:
            val = re.sub(r'\s+', ' ', m.group(1).strip())
            if len(val) > 2:
                fields[field_name] = val

    all_dates = extract_all_dates(text)
    if all_dates:
        fields['dates_raw'] = sorted(set(d.strip() for d in all_dates))
        fields['dates'] = extract_normalized_dates(text)

    icd_codes = _ICD_RE.findall(text)
    if icd_codes:
        valid = [c for c in icd_codes if c[0] in 'CDEFGHIJKLMNOPQRST']
        if valid:
            fields['icd_codes'] = sorted(set(valid))

    cycles = _CYCLE_RE.findall(text)
    if cycles:
        fields['cycle_number'] = sorted(set(cycles))

    return fields


def extract_patient_id_from_filename(path: Path) -> str:
    m = re.match(r'(\d{5,})', path.stem)
    return m.group(1) if m else ""


# ── similarity ───────────────────────────────────────────────────────────────

def _build_char_ngrams(text: str, n: int = 4) -> set:
    """Build character n-grams from text. Robust to OCR typos."""
    norm = normalise_text(text)
    if len(norm) < n:
        return {norm}
    return {norm[i:i+n] for i in range(len(norm) - n + 1)}


def compute_text_similarity_tfidf(texts_a: str, texts_b: str) -> float:
    """
    Compute similarity using TF-IDF with character n-grams + cosine similarity.
    Much faster than SequenceMatcher and robust to OCR noise.
    """
    norm_a = normalise_text(texts_a)
    norm_b = normalise_text(texts_b)
    if not norm_a or not norm_b:
        return 0.0

    # Quick length ratio check
    max_len = max(len(norm_a), len(norm_b))
    min_len = min(len(norm_a), len(norm_b))
    if max_len == 0 or min_len / max_len < 0.1:
        return 0.0

    try:
        vectorizer = TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(3, 5),
            max_features=5000,
        )
        tfidf_matrix = vectorizer.fit_transform([norm_a, norm_b])
        sim = sklearn_cosine(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(sim)
    except Exception:
        return _compute_text_similarity_fallback(norm_a, norm_b)


def _compute_text_similarity_fallback(norm_a: str, norm_b: str) -> float:
    """Jaccard similarity on character n-grams — no external deps needed."""
    ngrams_a = _build_char_ngrams(norm_a, 4)
    ngrams_b = _build_char_ngrams(norm_b, 4)
    if not ngrams_a or not ngrams_b:
        return 0.0
    intersection = len(ngrams_a & ngrams_b)
    union = len(ngrams_a | ngrams_b)
    return intersection / union if union > 0 else 0.0


def compute_text_similarity(text_a: str, text_b: str) -> float:
    """Choose the best available similarity method."""
    if SKLEARN_AVAILABLE:
        return compute_text_similarity_tfidf(text_a, text_b)
    norm_a = normalise_text(text_a)
    norm_b = normalise_text(text_b)
    return _compute_text_similarity_fallback(norm_a, norm_b)


def compute_date_similarity(dates_a: list, dates_b: list) -> float:
    """Compare normalized date sets. Returns Jaccard overlap."""
    if not dates_a or not dates_b:
        return 0.0
    sa = set(dates_a)
    sb = set(dates_b)
    intersection = len(sa & sb)
    union = len(sa | sb)
    return intersection / union if union > 0 else 0.0


def compute_field_similarity(fields_a: dict, fields_b: dict) -> float:
    """Compare key fields between two documents using normalized dates."""
    weights = {
        'ip_number': 0.45, 'dates': 0.35, 'cycle_number': 0.15,
        'diagnosis': 0.05, 'report_date': 0.10,
    }
    total_w = 0.0
    score = 0.0

    for field, w in weights.items():
        a, b = fields_a.get(field), fields_b.get(field)
        if a is None and b is None:
            continue
        total_w += w
        if a is None or b is None:
            continue

        if field == 'dates':
            # Use normalized date comparison
            score += w * compute_date_similarity(a, b)
        elif field == 'ip_number':
            # Exact match is extremely strong
            na, nb = normalise_text(str(a)), normalise_text(str(b))
            if na and nb and na == nb:
                score += w
        elif isinstance(a, list) and isinstance(b, list):
            sa = set(str(x).lower() for x in a)
            sb = set(str(x).lower() for x in b)
            if sa and sb:
                score += w * len(sa & sb) / len(sa | sb)
        else:
            # String comparison — use n-gram Jaccard for OCR robustness
            na, nb = normalise_text(str(a)), normalise_text(str(b))
            if na and nb:
                if na == nb:
                    score += w
                else:
                    ngrams_a = _build_char_ngrams(na, 3)
                    ngrams_b = _build_char_ngrams(nb, 3)
                    if ngrams_a and ngrams_b:
                        jaccard = len(ngrams_a & ngrams_b) / len(ngrams_a | ngrams_b)
                        score += w * jaccard

    return score / total_w if total_w > 0 else 0.0


# ── main logic ────────────────────────────────────────────────────────────────

def find_files(directory: Path) -> list:
    exts = {".pdf", ".docx"}
    return sorted(f for f in directory.rglob("*") if f.is_file() and f.suffix.lower() in exts)


def analyse(files: list, similarity_threshold: float = 0.80, debug: bool = False) -> dict:
    """
    Analyse files: extract text, classify report type, find duplicates.
    Returns a dict of file_path -> file_info.
    """
    file_info = {}

    total = len(files)
    for i, path in enumerate(files, 1):
        print(f"  [{i}/{total}] Processing: {path.name}" + " " * 30, end="\r")

        info = {
            'path': path,
            'hash': file_hash(path),
            'text': '',
            'report_type': 'Other',
            'fields': {},
            'is_scanned': False,
            'text_hash': '',
            'primary_date': '',
        }

        # Extract text
        if path.suffix.lower() == ".pdf":
            text = extract_text_pdf(path)
        else:
            text = extract_text_docx(path)

        # Check if the extracted text is MEANINGFUL (not just garbage metadata).
        # Many scanned PDFs have an invisible text layer with font-encoding
        # artifacts that produce text but contain zero real words — we must
        # detect this and fall through to OCR.
        text_is_good = text and _is_meaningful_text(text)

        if text_is_good:
            info['text'] = text
            info['text_hash'] = text_hash(text)
        elif path.suffix.lower() == ".pdf" and OCR_AVAILABLE:
            print(f"  [{i}/{total}] OCR scanning: {path.name}" + " " * 30, end="\r")
            ocr_text = extract_text_pdf_ocr(path)
            if ocr_text and _is_meaningful_text(ocr_text):
                info['text'] = ocr_text
                info['text_hash'] = text_hash(ocr_text)
                info['is_scanned'] = True
            elif text and len(normalise_text(text)) > 30:
                # OCR also failed — fall back to whatever PDF text we had
                info['text'] = text
                info['text_hash'] = text_hash(text)
                info['is_scanned'] = True  # mark as scanned since it needed OCR attempt

        # Classify report type
        info['report_type'] = classify_report_type(info['text'], path.name)

        # Extract medical fields
        if info['text']:
            info['fields'] = extract_medical_fields(info['text'])

        # Inject patient ID from filename
        pid = extract_patient_id_from_filename(path)
        if pid and 'patient_id' not in info['fields']:
            info['fields']['patient_id'] = pid

        # Determine primary date (prefer report_date > admission_date > first date found)
        if info['fields'].get('report_date'):
            date_in_report = _DATE_RAW_RE.findall(info['fields']['report_date'])
            if date_in_report:
                info['primary_date'] = normalize_date_str(date_in_report[0])
        if not info['primary_date'] and info['fields'].get('admission_date'):
            date_in_adm = _DATE_RAW_RE.findall(info['fields']['admission_date'])
            if date_in_adm:
                info['primary_date'] = normalize_date_str(date_in_adm[0])
        if not info['primary_date'] and info['fields'].get('dates'):
            info['primary_date'] = info['fields']['dates'][0]

        file_info[path] = info

    print(" " * 80, end="\r")

    # ── Debug output ──
    if debug:
        print("\n" + "=" * 80)
        print("  DEBUG: Extracted info per file")
        print("=" * 80)
        for path, info in file_info.items():
            scanned_tag = " [SCANNED/OCR]" if info['is_scanned'] else ""
            print(f"\n  >> {path.name} -> {info['report_type']}{scanned_tag}")
            if info['text']:
                preview = info['text'][:150].replace('\n', ' ')
                print(f"     Text: {preview}...")
            else:
                print(f"     Text: (none extracted)")
            expected = FIELDS_FOR_TYPE.get(info['report_type'], FIELDS_FOR_TYPE['Other'])
            for field in expected:
                val = info['fields'].get(field)
                if val:
                    print(f"     [OK]  {field:20s}: {str(val)[:70]}")
                else:
                    print(f"     [--]  {field:20s}: (not found)")
        print("=" * 80 + "\n")

    # ── Phase 1: Find exact duplicates across ALL files (regardless of type) ──
    duplicate_of = {}
    match_reason = {}

    # Strategy 1: Raw file hash — identical bytes
    hash_groups = defaultdict(list)
    for p in file_info:
        hash_groups[file_info[p]['hash']].append(p)
    for h, group in hash_groups.items():
        if len(group) > 1:
            original = sorted(group)[0]
            for dupe in sorted(group)[1:]:
                duplicate_of[dupe] = original
                match_reason[dupe] = "Exact File Match (100% identical byte-for-byte)"

    # Strategy 2: Text content hash — identical extracted text
    thash_groups = defaultdict(list)
    for p in file_info:
        th = file_info[p]['text_hash']
        if th:
            thash_groups[th].append(p)
    for th, group in thash_groups.items():
        if len(group) > 1:
            original = sorted(group)[0]
            for dupe in sorted(group)[1:]:
                if dupe not in duplicate_of:
                    duplicate_of[dupe] = original
                    match_reason[dupe] = "Exact Content Match (100% identical extracted text)"

    # ── Phase 2: Fuzzy duplicates within same report type ──
    type_groups = defaultdict(list)
    for path, info in file_info.items():
        type_groups[info['report_type']].append(path)

    for rtype, paths in type_groups.items():
        remaining = [p for p in paths if p not in duplicate_of]
        if len(remaining) < 2:
            continue

        if debug:
            print(f"  Comparing {len(remaining)} files of type '{rtype}'...")

        for j, pa in enumerate(remaining):
            if pa in duplicate_of:
                continue
            for pb in remaining[j+1:]:
                if pb in duplicate_of:
                    continue

                info_a = file_info[pa]
                info_b = file_info[pb]

                # Compute similarities
                tsim = compute_text_similarity(info_a['text'], info_b['text'])
                fsim = compute_field_similarity(info_a['fields'], info_b['fields'])
                dsim = compute_date_similarity(
                    info_a['fields'].get('dates', []),
                    info_b['fields'].get('dates', [])
                )

                # Weighted combination:
                # - Text similarity is the primary signal
                # - Date match boosts confidence (same report on same date = likely dup)
                # - Field match provides additional context
                combined = (tsim * 0.55) + (fsim * 0.25) + (dsim * 0.20)

                # --- DISCHARGE SUMMARY SPECIFIC LOGIC ---
                # A Discharge Summary is uniquely identified by the IP Number (Inpatient Number).
                # The Registration Number (UHID/Patient ID) just identifies the patient, not the unique visit.
                if rtype == 'Discharge Summary':
                    ip_a = info_a['fields'].get('ip_number')
                    ip_b = info_b['fields'].get('ip_number')
                    
                    if ip_a and ip_b:
                        if normalise_text(ip_a) != normalise_text(ip_b):
                            # Different IP numbers = Definitely NOT duplicates
                            if debug: print(f"    {pa.name} vs {pb.name}: Different IP numbers ({ip_a} != {ip_b}). Skipping.")
                            continue
                        else:
                            # Exact same IP Number for a Discharge Summary! 
                            if tsim >= 0.10:
                                combined = max(combined, similarity_threshold)
                                match_reason[pb] = f"Same IP Number ({ip_a}) & Date for Discharge Summary"
                    
                    else:
                        # Fallback when IP number isn't found: require strong date match 
                        # and rely on Cycle Numbers to distinguish if they occurred on the same date.
                        cyc_a = info_a['fields'].get('cycle_number', [])
                        cyc_b = info_b['fields'].get('cycle_number', [])
                        
                        # If both have cycle numbers and they don't share any, they are distinct reports
                        if cyc_a and cyc_b and not set(cyc_a).intersection(set(cyc_b)):
                            if debug: print(f"    {pa.name} vs {pb.name}: Different Cycle Numbers ({cyc_a} vs {cyc_b}). Skipping.")
                            continue
                            
                        elif tsim >= 0.10 and dsim >= 0.8:
                            combined = max(combined, similarity_threshold)
                            cyc_str = f" Cycle {', '.join(set(cyc_a) & set(cyc_b))} &" if (cyc_a and cyc_b) else ""
                            match_reason[pb] = f"Same Date &{cyc_str} for Discharge Summary (IP No unseen)"

                # Cross-format heuristic: If an OCR PDF and DOCX have very different text
                # but the dates and medical fields perfectly match, it's very likely a duplicate.
                elif dsim >= 0.8 and fsim >= 0.5 and tsim >= 0.15:
                    combined = max(combined, similarity_threshold)

                if debug:
                    print(f"    {pa.name} vs {pb.name}: "
                          f"text={tsim:.0%}, field={fsim:.0%}, date={dsim:.0%}, "
                          f"combined={combined:.0%}")

                if combined >= similarity_threshold:
                    duplicate_of[pb] = pa
                    if pb not in match_reason:
                        match_reason[pb] = (
                            f"Confidence: {combined:.0%} "
                            f"(Text overlap: {tsim:.0%}, Key Fields: {fsim:.0%}, Dates: {dsim:.0%})"
                        )

    # ── Phase 3: Cross-type comparison for scanned / "Other" files ──
    # If a scanned PDF was misclassified (e.g., as "Other") because OCR text
    # was noisy, it would never be compared against the typed version in Phase 2.
    # Here we compare every remaining unmatched scanned/"Other" file against
    # ALL other unmatched files regardless of type.
    scanned_or_other = [
        p for p in file_info
        if p not in duplicate_of and (
            file_info[p]['is_scanned'] or file_info[p]['report_type'] == 'Other'
        )
    ]
    all_remaining = [p for p in file_info if p not in duplicate_of]

    if scanned_or_other and len(all_remaining) >= 2:
        if debug:
            print(f"\n  Cross-type check: {len(scanned_or_other)} scanned/Other files "
                  f"vs {len(all_remaining)} remaining files...")

        # Use a slightly lower threshold for cross-type (scanned vs typed is inherently noisier)
        cross_threshold = similarity_threshold * 0.85

        for pa in scanned_or_other:
            if pa in duplicate_of:
                continue
            for pb in all_remaining:
                if pb is pa or pb in duplicate_of:
                    continue
                # Skip if already compared in Phase 2 (same type)
                if file_info[pa]['report_type'] == file_info[pb]['report_type']:
                    continue

                info_a = file_info[pa]
                info_b = file_info[pb]

                # Both must have text
                if not info_a['text'] or not info_b['text']:
                    continue

                tsim = compute_text_similarity(info_a['text'], info_b['text'])
                fsim = compute_field_similarity(info_a['fields'], info_b['fields'])
                dsim = compute_date_similarity(
                    info_a['fields'].get('dates', []),
                    info_b['fields'].get('dates', [])
                )
                combined = (tsim * 0.55) + (fsim * 0.25) + (dsim * 0.20)

                # Cross-format heuristic for Phase 3 (Scanned vs Other formats)
                if dsim >= 0.8 and fsim >= 0.5 and tsim >= 0.15:
                    combined = max(combined, cross_threshold)

                if debug:
                    print(f"    [cross] {pa.name} ({info_a['report_type']}) vs "
                          f"{pb.name} ({info_b['report_type']}): "
                          f"text={tsim:.0%}, field={fsim:.0%}, date={dsim:.0%}, "
                          f"combined={combined:.0%}")

                if combined >= cross_threshold:
                    duplicate_of[pa] = pb
                    match_reason[pa] = (
                        f"Confidence: {combined:.0%} [Cross-Format Match] "
                        f"(Text overlap: {tsim:.0%}, Key Fields: {fsim:.0%}, Dates: {dsim:.0%})"
                    )
                    # Also fix the report type of the scanned file to match
                    if info_a['report_type'] == 'Other' and info_b['report_type'] != 'Other':
                        file_info[pa]['report_type'] = info_b['report_type']
                    break  # Found a match for this scanned file, move to next

    return {
        'file_info': file_info,
        'duplicate_of': duplicate_of,
        'match_reason': match_reason,
        'type_groups': dict(type_groups),
    }


# ── output ────────────────────────────────────────────────────────────────────

def print_report(results: dict) -> None:
    file_info = results['file_info']
    duplicate_of = results['duplicate_of']
    match_reason = results['match_reason']
    all_paths = sorted(file_info.keys())

    total = len(all_paths)
    dupes = len(duplicate_of)
    unique = total - dupes

    path_to_idx = {p: i+1 for i, p in enumerate(all_paths)}

    # Extract patient ID from first file
    first_pid = ""
    for p in all_paths:
        pid = extract_patient_id_from_filename(p)
        if pid:
            first_pid = pid
            break

    header = "  RESULTS"
    if first_pid:
        header += f" -- Patient: {first_pid}"

    print("\n" + "=" * 120)
    print(header)
    print("=" * 120)
    print(f"  Total: {total} files | Unique: {unique} | Duplicates: {dupes}")
    print("=" * 120)

    # Column widths
    w_idx = 4
    w_name = 38
    w_flag = 10
    w_similar = 30
    w_type = 22
    w_date = 14

    # Header row
    print(f"\n  {'#':<{w_idx}} {'File Name':<{w_name}} {'Flag':<{w_flag}} "
          f"{'Similar To':<{w_similar}} {'Report Type':<{w_type}} {'Date':<{w_date}}")
    print(f"  {'--':<{w_idx}} {'-' * w_name} {'-' * w_flag} "
          f"{'-' * w_similar} {'-' * w_type} {'-' * w_date}")

    # Data rows
    for path in all_paths:
        idx = path_to_idx[path]
        info = file_info[path]
        name = path.name
        if len(name) > w_name:
            name = name[:w_name - 3] + "..."
        rtype = info['report_type']
        if info['is_scanned']:
            rtype += " *"
        date = info['primary_date'] or "-"

        if path in duplicate_of:
            flag = "DUPLICATE"
            orig = duplicate_of[path]
            orig_idx = path_to_idx.get(orig, "?")
            orig_name = orig.name
            if len(orig_name) > 22:
                orig_name = orig_name[:19] + "..."
            similar_to = f"#{orig_idx} {orig_name}"
        else:
            flag = "UNIQUE"
            similar_to = "-"

        print(f"  {idx:<{w_idx}} {name:<{w_name}} {flag:<{w_flag}} "
              f"{similar_to:<{w_similar}} {rtype:<{w_type}} {date:<{w_date}}")

    # Match reasons for duplicates
    dup_paths = [p for p in all_paths if p in duplicate_of]
    if dup_paths:
        print(f"\n{'-' * 120}")
        print("  DUPLICATE EXPLANATIONS (Why were these flagged?):")
        print(f"{'-' * 120}")
        for path in dup_paths:
            idx = path_to_idx[path]
            reason = match_reason.get(path, "unknown")
            orig = duplicate_of[path]
            orig_idx = path_to_idx.get(orig, "?")
            print(f"  [{idx}] {path.name}")
            print(f"       => Duplicate of: [{orig_idx}] {orig.name}")
            print(f"       => Reason:       {reason}\n")

    # Field extraction summary
    print(f"\n{'-' * 120}")
    print("  FIELD EXTRACTION SUMMARY:")
    print(f"{'-' * 120}")
    for path in all_paths:
        info = file_info[path]
        idx = path_to_idx[path]
        expected = FIELDS_FOR_TYPE.get(info['report_type'], FIELDS_FOR_TYPE['Other'])
        extracted = [f for f in expected if f in info['fields']]
        missing = [f for f in expected if f not in info['fields']]

        tag = ""
        if info['is_scanned']:
            tag = " [OCR]"

        print(f"  #{idx:<3} {info['report_type']:<20} {path.name}{tag}")
        if extracted:
            print(f"       Extracted: {', '.join(extracted)}")
        if missing:
            print(f"       Missing:   {', '.join(missing)}")

    if any(info['is_scanned'] for info in file_info.values()):
        print(f"\n  * = scanned PDF (text extracted via OCR)")
    print()


def save_csv(results: dict, csv_path: Path) -> None:
    file_info = results['file_info']
    duplicate_of = results['duplicate_of']
    match_reason = results['match_reason']
    all_paths = sorted(file_info.keys())
    path_to_idx = {p: i+1 for i, p in enumerate(all_paths)}

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["#", "file_name", "file_path", "report_type", "is_scanned",
                          "flag", "similar_to", "match_reason",
                          "primary_date", "patient_id", "admission_date", "discharge_date",
                          "report_date", "diagnosis", "cycle_number",
                          "extracted_fields", "missing_fields"])

        for path in all_paths:
            idx = path_to_idx[path]
            info = file_info[path]
            fields = info['fields']
            expected = FIELDS_FOR_TYPE.get(info['report_type'], FIELDS_FOR_TYPE['Other'])
            extracted = [f for f in expected if f in fields]
            missing = [f for f in expected if f not in fields]

            if path in duplicate_of:
                orig = duplicate_of[path]
                flag = "DUPLICATE"
                similar_to = f"#{path_to_idx.get(orig, '?')} {orig.name}"
                reason = match_reason.get(path, "")
            else:
                flag = "UNIQUE"
                similar_to = ""
                reason = ""

            writer.writerow([
                idx, path.name, str(path), info['report_type'],
                "Yes" if info['is_scanned'] else "No",
                flag, similar_to, reason,
                info['primary_date'],
                fields.get('patient_id', ''),
                fields.get('admission_date', ''),
                fields.get('discharge_date', ''),
                fields.get('report_date', ''),
                fields.get('diagnosis', ''),
                '; '.join(fields.get('cycle_number', [])),
                ', '.join(extracted), ', '.join(missing),
            ])

    print(f"\n  Report saved to: {csv_path}")


def move_files(results: dict, base_dir: Path) -> None:
    duplicate_of = results['duplicate_of']
    dupes_dir = base_dir / "duplicates"
    dupes_dir.mkdir(exist_ok=True)

    moved = 0
    for path in sorted(duplicate_of.keys()):
        dest = dupes_dir / path.name
        if dest.exists():
            dest = dupes_dir / (path.stem + f"_{moved}" + path.suffix)
        shutil.move(str(path), str(dest))
        moved += 1

    print(f"\n  {moved} duplicate file(s) moved to: {dupes_dir}")
    print(f"  Unique files remain in their original location.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Medical document classifier & duplicate finder. Runs locally."
    )
    parser.add_argument("--dir", required=True, help="Directory to scan")
    parser.add_argument("--move", action="store_true",
                        help="Move duplicate files into a duplicates/ subfolder")
    parser.add_argument("--report", metavar="FILE.csv",
                        help="Save results to a CSV file")
    parser.add_argument("--threshold", type=float, default=0.80,
                        help="Similarity threshold (0.0-1.0, default: 0.80)")
    parser.add_argument("--debug", action="store_true",
                        help="Show detailed extraction & comparison info")
    args = parser.parse_args()

    directory = Path(args.dir).expanduser().resolve()
    if not directory.is_dir():
        print(f"[!] Not a directory: {directory}")
        sys.exit(1)

    if not 0.0 <= args.threshold <= 1.0:
        print(f"[!] Threshold must be 0.0-1.0, got {args.threshold}")
        sys.exit(1)

    print(f"\n  Scanning: {directory}")
    files = find_files(directory)
    if not files:
        print("  No PDF or DOCX files found.")
        sys.exit(0)

    print(f"  Found {len(files)} file(s). Analysing...\n")

    results = analyse(files, similarity_threshold=args.threshold, debug=args.debug)

    print_report(results)

    if args.report:
        save_csv(results, Path(args.report))

    if args.move:
        confirm = input("\n  Move files now? [y/N]: ").strip().lower()
        if confirm == "y":
            move_files(results, directory)
        else:
            print("  Skipped.")

    print()


if __name__ == "__main__":
    main()

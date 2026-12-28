"""Reads many file types and cleans rough text before summarizing."""
import io
import re
import unicodedata
from collections import Counter

from nltk.tokenize import sent_tokenize

IMAGES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
TYPES = ".txt .md .csv .html .htm .pdf .docx .pptx .xlsx " + " ".join(IMAGES)


def ocr(image):
    """Read printed text from a picture (bytes or numpy array). Works offline."""
    from rapidocr_onnxruntime import RapidOCR
    result, _ = RapidOCR()(image)
    return "\n".join(line[1] for line in result or [])


def read_pdf(data):
    import numpy as np
    import pypdfium2
    from pypdf import PdfReader
    pages, scanned = [], 0
    pictures = pypdfium2.PdfDocument(data)
    for i, page in enumerate(PdfReader(io.BytesIO(data)).pages):
        text = page.extract_text() or ""
        if len(text.split()) < 5 and scanned < 30:  # scanned page: use OCR
            scanned += 1
            text = ocr(np.array(pictures[i].render(scale=2).to_pil().convert("RGB")))
        pages.append(text)
    return "\n".join(pages)


def extract_text(file, filename):
    name, data = filename.lower(), file.read()
    if name.endswith((".txt", ".md", ".csv")):
        return data.decode("utf-8-sig", errors="ignore")
    if name.endswith((".html", ".htm")):
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(data, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        return soup.get_text("\n")
    if name.endswith(".pdf"):
        return read_pdf(data)
    if name.endswith(".docx"):
        from docx import Document
        doc = Document(io.BytesIO(data))
        rows = [", ".join(c.text for c in r.cells) for t in doc.tables for r in t.rows]
        return "\n".join([p.text for p in doc.paragraphs] + rows)
    if name.endswith(".pptx"):
        from pptx import Presentation
        slides = Presentation(io.BytesIO(data)).slides
        return "\n".join(s.text_frame.text for slide in slides for s in slide.shapes if s.has_text_frame)
    if name.endswith(".xlsx"):
        from openpyxl import load_workbook
        book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        return "\n".join(", ".join(str(v) for v in row if v is not None)
                         for sheet in book for row in sheet.iter_rows(values_only=True))
    if name.endswith(IMAGES):
        return ocr(data)
    raise ValueError("Unsupported file. Use one of: " + TYPES)


def clean(text):
    """Fix broken lines, remove page numbers, repeated headers, links and duplicates."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [line.strip() for line in text.splitlines()]
    counts = Counter(lines)
    blocks, current, last_words = [], "", 0
    for line in lines:
        if re.fullmatch(r"(?i)(page\s*)?\d+(\s*(of|/)\s*\d+)?", line):
            continue
        if counts[line] >= 3 and 0 < len(line.split()) < 12:  # header or footer
            continue
        bullet = re.match(r"^([•●▪*>-]|\d+[.)])\s+", line)
        if bullet:
            line = line[bullet.end():]
        wrapped = (current and line and not bullet and not current.endswith((".", "!", "?"))
                   and (line[0].islower() or last_words >= 8))
        if wrapped:
            current += " " + line
        else:
            blocks.append(current)
            current = line
        last_words = len(line.split())
    blocks.append(current)

    blocks = [" ".join(b.split()) for b in blocks if b]
    body = [b for b in blocks if len(b.split()) >= 4 or b.endswith((".", "!", "?"))] or blocks
    sentences, seen = [], set()
    for block in body:
        for sentence in sent_tokenize(block):
            words = sentence.split()
            step = 25 if len(words) > 60 else max(1, len(words))  # text with no full stops
            for i in range(0, len(words), step):
                part = " ".join(words[i:i + step])
                if part.lower() not in seen:
                    seen.add(part.lower())
                    sentences.append(part if part.endswith((".", "!", "?")) else part + ".")
    return " ".join(sentences)

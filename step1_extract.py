import os
from pathlib import Path
import docx
from striprtf.striprtf import rtf_to_text
import fitz
from PIL import Image
import pytesseract
import concurrent.futures

DOCS_DIR = "documents"
OUT_DIR = "extracted_texts"
os.makedirs(OUT_DIR, exist_ok=True)

pytesseract.pytesseract.tesseract_cmd = r"C:/Program Files/Tesseract-OCR/tesseract.exe"

def clean_text(t: str) -> str:
    t = t.replace("\x00", "")
    lines = [line.strip() for line in t.splitlines() if line.strip()]
    return "\n".join(lines)

def extract_docx(path):
    doc = docx.Document(path)
    parts = []
    for p in doc.paragraphs:
        if p.text.strip():
            parts.append(p.text.strip())
    for table in doc.tables:
        for r in table.rows:
            row = [c.text.strip() for c in r.cells if c.text.strip()]
            if row:
                parts.append(" | ".join(row))
    return clean_text("\n".join(parts))

def extract_rtf(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return clean_text(rtf_to_text(f.read()))

def simple_table_extract(ocr_text):
    # Простая эвристика: ищет линии с 3+ табами/вертикальных черт, много пробелов
    lines = ocr_text.splitlines()
    table_blocks = []
    curr_block = []
    for l in lines:
        if l.count('\t') >= 2 or l.count('|') >= 2 or len([c for c in l if c == " "]) > 6:
            curr_block.append(l)
        else:
            if curr_block:
                table_blocks.append("\n".join(curr_block))
                curr_block = []
    if curr_block:
        table_blocks.append("\n".join(curr_block))
    return table_blocks

def extract_pdf(path):
    doc = fitz.open(path)
    all_pages = []
    for page_num, page in enumerate(doc):
        # --- OCR весь bitmap страницы ---
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("RGB")
        page_text = pytesseract.image_to_string(pil_img, lang="rus+eng", config="--psm 3")
        table_blocks = simple_table_extract(page_text)
        full_page = f"[Страница {page_num+1} (OCR)]\n" + page_text.strip()
        if table_blocks:
            full_page += "\n[Таблицы на странице]:\n"
            for tbltext in table_blocks:
                full_page += tbltext + "\n---\n"
        all_pages.append(full_page)
    return clean_text("\n".join(all_pages))

def extract_txt(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return clean_text(f.read())

def extract_file(fname):
    path = os.path.join(DOCS_DIR, fname)
    lower = fname.lower()
    try:
        if lower.endswith(".docx"):
            text = extract_docx(path)
        elif lower.endswith(".rtf"):
            text = extract_rtf(path)
        elif lower.endswith(".pdf"):
            text = extract_pdf(path)
        elif lower.endswith(".txt"):
            text = extract_txt(path)
        else:
            print(f"[skip] {fname}")
            return None, fname

        if not text.strip():
            print(f"[warn] {fname}: no text")
            return None, fname

        out = os.path.join(OUT_DIR, f"{Path(fname).stem}.txt")
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[ok] {fname}")
        return text, fname
    except Exception as e:
        print(f"[error] {fname}: {e}")
        return None, fname

def main():
    files = []
    for _, _, fs in os.walk(DOCS_DIR):
        files.extend(fs)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(extract_file, files))

if __name__ == "__main__":
    main()
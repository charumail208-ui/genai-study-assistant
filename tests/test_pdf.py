
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pdf_processor import extract_text_from_pdf

pdf_path = Path("data/uploads/sample.pdf")

try:
    text = extract_text_from_pdf(pdf_path)

    print("\nPDF EXTRACTION SUCCESSFUL!")
    print("\n========== EXTRACTED TEXT ==========\n")
    print(text[:2000])
    print("\n====================================")

except Exception as e:
    print("PDF extraction failed!")
    print("Error:", e)

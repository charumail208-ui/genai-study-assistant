import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pdf_processor import extract_text_from_pdf
from src.text_splitter import split_text

# Extract text from the sample PDF
text = extract_text_from_pdf("data/uploads/sample.pdf")

# Divide the text into chunks
chunks = split_text(text)

print("CHUNKING SUCCESSFUL!")
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks[:3], start=1):
    print(f"\n--- CHUNK {i} ---")
    print(chunk)
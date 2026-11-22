
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pdf_processor import extract_text_from_pdf
from src.text_splitter import split_text
from src.embeddings import generate_embeddings

# Step 1: Extract PDF text
text = extract_text_from_pdf("data/uploads/sample.pdf")

# Step 2: Split text into chunks
chunks = split_text(text)

# Step 3: Generate embeddings
print("Generating embeddings...")

embeddings = generate_embeddings(chunks)

print("\nEMBEDDINGS GENERATED SUCCESSFULLY!")
print("Total chunks:", len(chunks))
print("Total embeddings:", len(embeddings))

if embeddings:
    print("Dimensions of first embedding:", len(embeddings[0]))

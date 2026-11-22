
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pdf_processor import extract_text_from_pdf
from src.text_splitter import split_text
from src.embeddings import generate_embeddings
from src.retriever import retrieve_relevant_chunks

# 1. Extract PDF text
text = extract_text_from_pdf("data/uploads/sample.pdf")

# 2. Split text into chunks
chunks = split_text(text)

# 3. Generate embeddings
print("Generating document embeddings...")
embeddings = generate_embeddings(chunks)

# 4. Ask a question
question = "What is Machine Learning?"

print("\nQuestion:", question)
print("\nSearching for relevant information...\n")

# 5. Retrieve relevant chunks
results = retrieve_relevant_chunks(
    question, chunks, embeddings, top_k=3
)

# 6. Display results
for i, result in enumerate(results, start=1):
    print(f"\n--- RESULT {i} ---")
    print("Similarity score:", round(result["score"], 4))
    print(result["chunk"])

print("\nRETRIEVAL TEST COMPLETED!")

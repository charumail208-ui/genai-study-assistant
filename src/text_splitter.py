
def split_text(text, chunk_size=500, overlap=100):
    """
    Divide extracted text into smaller chunks.

    chunk_size: Maximum number of characters per chunk.
    overlap: Number of characters repeated between chunks.
    """

    if not text or not text.strip():
        return []

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks
